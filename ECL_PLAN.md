# Rencana Proyek: Expected Credit Loss (ECL) PSAK 109

## Konteks untuk Claude

- Saya mengerjakan proyek ini **sendiri**. Peran Claude adalah asisten: beri petunjuk, jelaskan, review, dan bantu debug. Jangan menulis kode proyek kecuali saya minta bagian tertentu.
- Proyek ini melanjutkan repo `credit-risk-model` (model PD XGBoost terkalibrasi, grade A sampai E, dashboard Streamlit, dan halaman Model monitoring).
- **Tujuan:** halaman dashboard yang menunjukkan berapa cadangan kerugian kredit yang perlu disiapkan, per stage dan per skenario ekonomi.
- Rumus dasar: **ECL = PD × LGD × EAD** (peluang gagal bayar × porsi yang hilang × jumlah utang).

## Dataset

**Give Me Some Credit** (Kaggle), dataset yang sama dengan model PD. Tidak perlu unduh data baru.

File yang dipakai: `reports/scored_test.csv`, 22.500 peminjam dari test set, sudah berisi PD dan grade.

| Kolom | Dipakai untuk |
|---|---|
| `PD` | Peluang default 2 tahun |
| `grade`, `late_code_flag` | Menentukan stage |
| `NumberOfTime30-59DaysPastDueNotWorse` | Menentukan stage |
| `NumberOfTime60-89DaysPastDueNotWorse` | Menentukan stage |
| `NumberOfTimes90DaysLate` | Menentukan stage |
| `MonthlyIncome` | Membuat EAD asumsi |
| `actual_default` | Hanya untuk pengecekan, **bukan** untuk stage |

Dataset tidak punya jumlah pinjaman, LGD, dan tanggal, jadi nilai berikut adalah **asumsi** dan harus diberi label jelas:

| Asumsi | Nilai |
|---|---|
| EAD | 3 × `MonthlyIncome`, minimum 1.000 (mata uang dataset, bukan rupiah) |
| LGD | 45% |
| Jangka waktu | 3 tahun, saldo turun 100%, 67%, 33% |
| Tingkat diskonto | 12% per tahun |

## Langkah kerja

Perkiraan: 5 sesi, masing-masing 1 sampai 2 jam.

### 1. Persiapan
- [x] `git switch -c ecl`
- [ ] Buat `src/ecl.py` dan `tests/test_ecl.py`
- [ ] `.venv\Scripts\python.exe -m pip install pytest`

### 2. Tentukan stage
- **Stage 3:** `NumberOfTimes90DaysLate` > 0
- **Stage 2:** pernah telat 30-59 atau 60-89 hari, atau grade D/E, atau `late_code_flag` = 1
- **Stage 1:** sisanya
- Jangan pakai `actual_default`. Itu hasil di masa depan, jadi memakainya adalah data leakage.
- [ ] **Selesai jika:** jumlah peminjam 17.298 / 4.027 / 1.175 (stage 1 / 2 / 3)

### 3. Ubah PD 2 tahun menjadi PD tahunan
- Batasi PD ke 0,001 sampai 0,99, lalu hitung:

```python
h = 1 - (1 - PD) ** 0.5
```

- [ ] **Selesai jika:** PD 10% menghasilkan 5,13%

### 4. Hitung ECL
Kerugian pada tahun ke-t:

```python
(1 - h) ** (t - 1) * h * LGD * EAD_t / 1.12 ** t
```

- Stage 1: tahun 1 saja
- Stage 2: jumlah tahun 1 sampai 3
- Stage 3: `LGD * EAD`
- [ ] **Selesai jika:** EAD 10.000 dan PD 10% menghasilkan sekitar 206 / 372 / 4.500. Jadikan ini unit test.

### 5. Tambahkan skenario

| Skenario | Pengali `h` (maksimum `h` = 1) | Bobot |
|---|---|---|
| Dasar | 1,0 | 50% |
| Baik | 0,8 | 20% |
| Buruk | 1,5 | 30% |

- Beri bobot pada **hasil ECL**, bukan pada PD.
- [ ] **Selesai jika:** ECL baik < dasar < buruk

### 6. Simpan dan tampilkan
- [ ] `src/build_ecl.py` menulis ringkasan CSV ke `reports/ecl/`
- [ ] Halaman Streamlit baru: total ECL, coverage (ECL ÷ EAD) per stage, grafik skenario
- [ ] **Selesai jika:** coverage naik dari stage 1 ke stage 3

### 7. Dokumentasi dan publikasi
- [ ] Tulis asumsi dan batasan di `README.md`
- [ ] Cek halaman di layar, lalu merge dan push

## Batasan yang wajib ditulis

- Stage memakai riwayat keterlambatan, karena data tidak punya PD saat kredit diberikan maupun status tunggakan saat ini.
- ECL stage 3 terlalu tinggi: hanya 40% kelompok itu yang benar-benar default.
- PD tahunan dan PD tahun ke-3 adalah pendekatan dari PD 2 tahun.
- Hasilnya menunjukkan metode, bukan cadangan kerugian bank yang sebenarnya.

## Contoh permintaan ke Claude

- "Beri petunjuk untuk langkah 4, jangan kodenya."
- "Review `src/ecl.py` saya."
- "Uji saya soal staging seperti wawancara kerja."
