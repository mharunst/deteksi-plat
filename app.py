import numpy as np
import streamlit as st
import easyocr
import cv2
from PIL import Image, ImageOps, ImageFilter
from ultralytics import YOLO

@st.cache_resource
def muat_model():
    return YOLO("best.pt"), easyocr.Reader(["en"], gpu=False)

KE_HURUF = {"0": "O", "1": "I", "2": "Z", "4": "A", "5": "S", "6": "G", "8": "B"}
KE_ANGKA = {"O": "0", "D": "0", "Q": "0", "I": "1", "Z": "2",
            "A": "4", "S": "5", "G": "6", "B": "8"}

def koreksi_plat(teks):
    s = teks.replace(" ", "")
    pilihan = []
    for p in (1, 2):                 # huruf depan
        for n in (4, 3, 2, 1):       # angka
            depan, angka, akhir = s[:p], s[p:p+n], s[p+n:]
            if len(depan) < p or len(angka) < n or len(akhir) > 3:
                continue
            d = "".join(KE_HURUF.get(c, c) for c in depan)
            a = "".join(KE_ANGKA.get(c, c) for c in angka)
            b = "".join(KE_HURUF.get(c, c) for c in akhir)
            if d.isalpha() and a.isdigit() and (b == "" or b.isalpha()):
                ubah = sum(x != y for x, y in zip(d + a + b, s))
                pilihan.append((ubah, p, f"{d} {a} {b}".strip()))
    return min(pilihan, key=lambda x: x[:2])[2] if pilihan else teks

def bersihkan(crop):
    lebar = int(crop.width * 200 / crop.height)
    g = np.array(crop.convert("L").resize((lebar, 200), Image.LANCZOS))
    H, W = g.shape
    mode = cv2.THRESH_BINARY_INV if np.median(g) > 127 else cv2.THRESH_BINARY
    bw = cv2.threshold(g, 0, 255, mode + cv2.THRESH_OTSU)[1]
    n, label, st, _ = cv2.connectedComponentsWithStats(bw)
    c = [i for i in range(1, n)
         if 0.25 * H < st[i, 3] < 0.8 * H and st[i, 2] < 0.2 * W
         and st[i, 0] > 2 and st[i, 0] + st[i, 2] < W - 2 and st[i, 1] > 2]
    if c:  # ambil kelompok dengan tinggi seragam (karakter utama)
        grup = [[j for j in c
                 if abs(int(st[j, 3]) - int(st[i, 3])) <= 0.2 * st[i, 3]]
                for i in c]
        c = max(grup, key=lambda x: (len(x), sum(st[j, 3] for j in x)))
    if len(c) < 4:
        return g  # gagal dipisah, pakai gambar asli

    out = np.where(np.isin(label, c), 0, 255).astype(np.uint8)
    x = [st[i, 0] + st[i, 2] / 2 for i in c]
    y = [st[i, 1] + st[i, 3] / 2 for i in c]
    sudut = np.degrees(np.arctan(np.polyfit(x, y, 1)[0]))
    out = cv2.copyMakeBorder(out, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=255)
    h, w = out.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), sudut, 1)
    out = cv2.warpAffine(out, M, (w, h), borderValue=255)
    bx, by, bl, bt = cv2.boundingRect(255 - out)
    out = cv2.copyMakeBorder(out[by:by+bt, bx:bx+bl], 30, 30, 30, 30,
                             cv2.BORDER_CONSTANT, value=255)
    return cv2.resize(out, (int(out.shape[1] * 64 / out.shape[0]), 64),
                      interpolation=cv2.INTER_AREA)

def baca_plat(reader, crop):
    hasil = reader.readtext(
        bersihkan(crop), decoder="beamsearch",
        allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
    if not hasil:
        return "-"
    tinggi = lambda h: h[0][2][1] - h[0][0][1]
    maks = max(map(tinggi, hasil))
    utama = [h for h in hasil if tinggi(h) >= 0.6 * maks]
    utama.sort(key=lambda h: h[0][0][0])
    return koreksi_plat(" ".join(h[1] for h in utama))

model, reader = muat_model()

st.title("Deteksi dan Baca Plat Nomor")
conf = st.slider("Batas keyakinan", 0.1, 0.9, 0.4)
buram = st.checkbox("Buramkan plat (mode privasi)")
file = st.file_uploader("Unggah foto", type=["jpg", "jpeg", "png"])

if file:
    img = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    r = model.predict(img, conf=conf)[0]
    kotak = [tuple(map(int, b)) for b in r.boxes.xyxy.tolist()]

    if not kotak:
        st.warning("Plat tidak terdeteksi.")
        st.image(img)
    elif buram:
        hasil = img.copy()
        for k in kotak:
            hasil.paste(img.crop(k).filter(ImageFilter.GaussianBlur(12)), k)
        st.image(hasil)
    else:
        st.image(r.plot()[:, :, ::-1])
        for i, k in enumerate(kotak, 1):
            crop = img.crop(k)
            st.image(crop, width=250)
            st.write(f"Plat {i}: **{baca_plat(reader, crop)}**")