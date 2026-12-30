# Deteksi dan Pembacaan Plat Nomor Kendaraan

![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-blue)
![YOLO26](https://img.shields.io/badge/Detector-YOLO26n-purple)
![EasyOCR](https://img.shields.io/badge/OCR-EasyOCR-green)
![Streamlit](https://img.shields.io/badge/App-Streamlit-red)
![License](https://img.shields.io/badge/License-AGPL--3.0-lightgrey)

Proyek computer vision untuk mendeteksi plat nomor dengan YOLO26 dan membaca karakternya dengan EasyOCR, dilengkapi mode privasi serta deteksi real-time pada video dan webcam.

**Demo online:** https://deteksi-plat-2zfpleslb6hjnjgfbspipp.streamlit.app/

![Tampilan aplikasi](assets/demo.png)

## Fitur

| Fitur                | Foto (`app.py`) | Video/Webcam (`video.py`) |
| -------------------- | :-------------: | :-----------------------: |
| Deteksi plat         |       ✅        |            ✅             |
| Pembacaan teks (OCR) |       ✅        |            ❌             |
| Buram plat           |    Opsional     |       Selalu aktif        |

## Alur Sistem

```mermaid
flowchart LR
    A[Foto] --> B[Deteksi plat: YOLO26n]
    B --> C[Pembersihan dan pelurusan gambar]
    C --> D[OCR: EasyOCR]
    D --> E[Koreksi dan cek format plat Indonesia]
```

## Instalasi

Prasyarat: Python 3.11 atau 3.12, dan Git.

```bash
git clone https://github.com/mharunst/deteksi-plat.git
cd deteksi-plat
python -m venv .venv
.venv\Scripts\activate        # Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
```

## Penggunaan

Aplikasi web:

```bash
streamlit run app.py
```

Video atau webcam (tekan `q` untuk keluar):

```bash
python video.py nama_video.mp4
python video.py
```

Jika jendela video gagal muncul (error `cv2.imshow`), pasang ulang OpenCV:

```bash
pip uninstall -y opencv-python opencv-python-headless
pip install opencv-python
```

## Dataset dan Training

- **Dataset:** [License Plate Detector (Roboflow Universe)](https://universe.roboflow.com/alejandro-soto-gonzalez-dtamk/license-plate-detector-rxxw5/dataset/2), 998 gambar (400 train, 398 validasi, 200 test)
- **Lisensi dataset:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), oleh Alejandro Soto Gonzalez
- **Model awal:** `yolo26n.pt` (pretrained)
- **Konfigurasi:** maksimal 80 epoch, image size 640, batch 16, patience 20
- **Lingkungan:** Google Colab (GPU)

## Hasil Evaluasi

### Deteksi (data test)

| Precision          | Recall             | mAP50              | mAP50-95           |
| ------------------ | ------------------ | ------------------ | ------------------ |
| 0.9538828544652538 | 0.9125287024302816 | 0.9420444689471184 | 0.5016524815201943 |

![Grafik training](assets/results.svg)
![Confusion matrix](assets/confusion_matrix.svg)

### Temuan uji coba

- Deteksi berhasil dijalankan pada foto, video, dan webcam.
- Plat dasar putih yang jernih paling mudah dikenali.
- Plat dasar hitam dan warna lain lebih sulit dikenali.
- Pada gambar buram, karakter yang mirip sering tertukar (misalnya `B` dan `8`).

## Keterbatasan

- Pada batas keyakinan rendah, teks atau angka yang bukan plat bisa ikut terdeteksi.
- EasyOCR tidak dilatih khusus untuk plat Indonesia.
- Pemeriksaan format tidak menjamin setiap karakter terbaca benar.
- OCR belum tersedia pada video dan webcam.
- Mode buram hanya bekerja pada plat yang terdeteksi.

## Rencana Pengembangan

- [ ] Menambah data plat hitam, warna lain, dan gambar buram
- [ ] Melatih model pengenal karakter khusus plat Indonesia
- [ ] Menambahkan OCR pada video
- [ ] Mengirim hasil ke dashboard melalui MQTT

## Struktur Proyek

```
deteksi-plat/
├── app.py
├── video.py
├── training.ipynb
├── best.pt
├── requirements.txt
├── packages.txt
├── assets/
├── LICENSE
└── README.md
```

## Privasi dan Etika

Proyek ini dibuat untuk pembelajaran, bukan untuk memantau atau melacak orang. Plat dan wajah pada gambar atau video yang dipublikasikan perlu diburamkan.

## Lisensi

Kode menggunakan lisensi [AGPL-3.0](LICENSE), mengikuti lisensi open source Ultralytics YOLO. Dataset mengikuti lisensinya masing-masing.
