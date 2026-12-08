# Pengujian Sistem Robot dan Kualitas Video

Folder ini berisi aplikasi pendukung pengujian komunikasi robot, pengolahan data hasil pengujian, serta evaluasi kualitas video dan performa jaringan.

## Isi proyek

| File/folder | Fungsi |
| --- | --- |
| `Robot.py` | Aplikasi antarmuka untuk sisi robot. |
| `RobotSimulator.py` | Simulator robot untuk menjalankan pengujian tanpa perangkat robot fisik. |
| `guimain.py` | Antarmuka Base Station untuk menerima dan menampilkan data pengujian. |
| `Performance_Evaluation.py` | Mengolah CSV, merangkum metrik, dan membuat grafik evaluasi. Dapat menghitung PSNR/SSIM dari pasangan frame referensi dan frame yang diterima. |
| `gabungkan_hasil_pengujian.py` | Menggabungkan data CSV pengujian dan menghitung rata-rata parameter per titik. |
| `visualisasi_peta_performa.py` | Membuat overlay performa jaringan pada gambar peta. |
| `frame_quality.py`, `video_metrics.py` | Fungsi pendukung evaluasi kualitas frame dan metrik video. |
| `Hasil pengujian/` | CSV mentah dan CSV hasil pengolahan untuk tujuh pengujian. |
| `visualisasi_pengujian/` | Grafik, peta performa, dan ringkasan statistik. |
| `peta_lokasi.png` | Gambar peta yang digunakan pada visualisasi performa. |
| `FRAME_QUALITY.md` | Petunjuk menyiapkan file frame untuk perhitungan PSNR/SSIM setelah pengujian. |

## Persiapan

Gunakan Python yang kompatibel dengan paket di `requirements.txt`. Dari folder `Pengujian`, buat dan aktifkan virtual environment, lalu pasang dependensi:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Untuk menjalankan pengujian otomatis, pasang `pytest` lalu jalankan:

```powershell
python -m pip install pytest
python -m pytest -q
```

## Menjalankan aplikasi

Jalankan setiap aplikasi dari folder ini:

```powershell
python guimain.py
python RobotSimulator.py
python Robot.py
```

`guimain.py` digunakan di sisi Base Station, sedangkan `Robot.py` atau `RobotSimulator.py` dijalankan di sisi robot sesuai kebutuhan pengujian.

## Mengolah hasil pengujian

### Menghitung rata-rata per titik

Secara default, skrip membaca CSV `Pengujian_*.csv` dari `Hasil pengujian/` dan menyimpan hasilnya ke `Hasil pengujian/rata_rata_per_titik.csv`:

```powershell
python gabungkan_hasil_pengujian.py
```

### Membuat evaluasi dan grafik

Proses satu CSV:

```powershell
python Performance_Evaluation.py --input "Hasil pengujian/Pengujian_1.csv"
```

Proses beberapa CSV sekaligus:

```powershell
python Performance_Evaluation.py --input "Hasil pengujian/Pengujian_*.csv"
```

Skrip membuat file CSV berakhiran `_filled.csv` dan menyimpan grafik serta ringkasan di `visualisasi_pengujian/`.

### Membuat peta performa

Pastikan CSV rata-rata sudah tersedia, kemudian jalankan:

```powershell
python visualisasi_peta_performa.py
```

Hasil default disimpan sebagai `visualisasi_pengujian/peta_performa_jaringan.png`. Lokasi peta, folder input, file ringkasan, dan file output dapat diubah dengan opsi `--map`, `--input-dir`, `--summary`, dan `--output`.

## Evaluasi PSNR/SSIM

Perhitungan kualitas frame memerlukan pasangan database SQLite frame referensi dari simulator dan frame yang berhasil diterima Base Station. Setelah pengujian, salin database referensi ke folder `frame_quality_sessions` di komputer Base Station dan pasangkan dengan database frame diterima yang sesuai. Selanjutnya, jalankan `Performance_Evaluation.py` pada CSV terkait. Rincian penamaan dan penyiapan file tersedia di [FRAME_QUALITY.md](FRAME_QUALITY.md).

Secara default, skrip mencari database dengan nama sesi dan hash robot yang tercatat pada CSV. Untuk satu CSV, lokasi database juga dapat ditentukan langsung dengan opsi `--ref` dan `--recv`.

Database frame tidak disertakan dalam repositori ini; file di `frame_quality_sessions/` perlu disiapkan sesuai sesi pengujian.
