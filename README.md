# SupplyChainIQ

**AI-Powered Supply Chain Intelligence & Logistics Analytics**

![Python](https://img.shields.io/badge/Python-3.15.3-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-3.1.2-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-2.5.5-013243?style=for-the-badge&logo=numpy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-GBDT-02569B?style=for-the-badge)
![Jupyter](https://img.shields.io/badge/Jupyter-ipykernel_7.4.0-F37626?style=for-the-badge&logo=jupyter&logoColor=white)
![Google Colab](https://img.shields.io/badge/Google_Colab-Training-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)
![pytest](https://img.shields.io/badge/pytest-9.2.0-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white)
![Joblib](https://img.shields.io/badge/joblib-Artifacts-4B8BBE?style=for-the-badge)
![Antigravity](https://img.shields.io/badge/Antigravity-AI_Coding_Agent-4285F4?style=for-the-badge&logo=google&logoColor=white)

> **Status Proyek:** Tahap pemodelan ML tabular, eksperimen terkendali (notebook 01–11), dan **evaluasi akhir satu kali pada data test** (notebook 12) telah selesai dilaksanakan oleh pengguna di Google Colab. Tahap lanjutan (interpretasi SHAP, AI Agent, Knowledge Graph, API/frontend, dan deployment) **belum** dimulai.
>
> **Catatan verifikasi silang:** Folder `models/final_v1/`, `models/closing_v1/`, dan `models/diagnostics_v2/` tidak ada di repositori lokal saat dokumentasi ini diperbarui. Angka hasil notebook 10–12 diambil dari output eksekusi Colab pengguna.

---

## 1. Ringkasan Proyek dan Tujuan

**SupplyChainIQ** adalah proyek analitik logistik dan machine learning untuk memprediksi kinerja pengiriman e-commerce **pada saat order dibuat (checkout, `order_purchase_timestamp`)**.

Dua tugas prediksi utama yang dikerjakan:

1. **Task A (Regresi):** Memprediksi durasi pengiriman dalam hari (`delivery_duration_days`).
2. **Task B (Klasifikasi / Peringkat Risiko):** Memeringkat order berdasarkan risiko keterlambatan pengiriman (`is_late`) untuk membantu peninjauan prioritas (bukan probabilitas terkalibrasi).

Proyek ini berfokus pada dataset historis dan **tidak** mengklaim prediksi ETA berbasis GPS real-time. Untuk riwayat kronologis eksperimen, lihat [docs/experiment_log.md](docs/experiment_log.md); untuk panduan teknis dan aturan proyek, lihat [AGENTS.MD](AGENTS.MD).

---

## 2. Data dan Definisi Target

**Dataset:** [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) (9 file CSV di `data/raw/`, tidak didistribusikan ulang oleh repositori ini).

Populasi pemodelan terdiri dari **96,470** order berstatus `delivered` yang memiliki tanggal pengiriman valid (8 order tanpa `order_delivered_customer_date` dikecualikan dari `targets_eligible.csv`). Seluruh `1,373` order dengan anomali kronologi timestamp **tetap dipertahankan** dan flag anomalinya **tidak** dipakai sebagai fitur.

- **Task A — `delivery_duration_days`:** `(order_delivered_customer_date - order_purchase_timestamp)` dalam hari.
- **Task B — `is_late` (utama, berbasis tanggal kalender):** `actual_delivery.dt.normalize() > estimated_delivery.dt.normalize()`, karena seluruh `order_estimated_delivery_date` bernilai pukul `00:00:00` (`6,534` terlambat dari `96,470` order). Definisi berbasis timestamp (`is_late_timestamp`) disimpan sebagai alternatif untuk sensitivitas.

---

## 3. Pendekatan

- **Split temporal deterministik (`70 / 15 / 15`):** Data diurutkan menurut `order_purchase_timestamp` dan `order_id` (`src/data/split.py`). Rentang: `train` (`67,529`), `val` (`14,470`), `test` (`14,471`; mulai `2018-06-21 08:41:07` sampai `2018-08-29 15:00:37`).
- **Pencegahan kebocoran (leakage prevention):**
  - Hanya fitur yang tersedia saat checkout yang diizinkan pada model final.
  - Timestamp pasca-checkout (`order_approved_at`, `order_delivered_carrier_date`, `order_delivered_customer_date`), data ulasan, fitur pembayaran (tanpa timestamp capture), serta flag anomali timestamp dikecualikan.
  - Seluruh transformasi prapemrosesan (imputasi, clipping kuantiles, scaling, encoding) hanya di-fit pada data latih.
  - Fitur histori yang dieksperimenkan di notebook 09 menggunakan aturan waktu ketat `delivered < purchase_t` dan diaudit (`500` sampel acak lulus tanpa pelanggaran), meskipun pada akhirnya **tidak** dipakai di model final.
- **Validasi bertahap dengan gap waktu:** Pemilihan konfigurasi dilakukan memakai expanding-window CV 4 fold dengan `gap 30 hari` antara cutoff data latih dan evaluasi untuk menghindari tumpang tindih informasi jangka pendek.
- **Isolasi test & evaluasi satu kali:** Data `test` tidak pernah dipakai selama eksplorasi, pemilihan fitur, maupun penyetelan model. Evaluasi `test` dilaksanakan **satu kali** di notebook 12 setelah model dan konfigurasi dibekukan dengan hash SHA-256, dilindungi file kunci `TEST_EVALUATED.lock`.

---

## 4. Model Final dan Fitur (`H0`, 25 Fitur)

Konfigurasi berikut dikunci di notebook 11 sebelum label `test` dimuat:

- **Fitur (`H0`, sama dengan `V4`, 25 fitur):** Fitur dasar `V0` (27 fitur) dikurangi `purchase_year`, `purchase_month`, dan `purchase_day`, lalu ditambah `estimated_delivery_days` (selisih tanggal estimasi terhadap waktu pembelian). Fitur histori (`hist_*`) dan flag anomali timestamp **tidak** dipakai.
- **Task A:** `LightGBM` (`LGBMRegressor`, `objective="regression_l1"`, preset `P_DEFAULT`: `n_estimators=300`, `learning_rate=0.05`, `num_leaves=31`, `bagging_fraction=0.8`, `feature_fraction=0.8`, `bagging_freq=1`), dilatih dengan 3 seed (`42`, `7`, `123`).
- **Task B:** `LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)` dengan imputasi median, clipping kuantiles `p1/p99` (`QuantileClipper`), dan `StandardScaler` pada fitur numerik serta imputasi konstan `"unknown"` dan `OneHotEncoder` pada fitur kategorikal (`src/models/baselines.py`, `src/models/preprocessing.py`). Dipakai sebagai **peringkat risiko** tanpa threshold probabilitas.
- **Data latih final:** `76,576` order dari `train + val` (`81,999` total, `5,423` dibuang karena `gap 30 hari`), cutoff `2018-05-22 08:41:07` (rentang `2016-09-15` sampai `2018-05-22`).

---

## 5. Hasil Evaluasi

Seluruh angka hasil di bawah ini ditulis dalam desimal/rasio (**tanpa tanda persen**) dan berasal dari eksekusi pengguna di Google Colab. Hasil `test` merupakan evaluasi tunggal dan tidak dipakai untuk menyetel ulang model.

### Task A — Prediksi Durasi Pengiriman (`delivery_duration_days`)

| Evaluasi | Model | MAE | RMSE | R² | Skill vs Dummy |
|---|---|---:|---:|---:|---:|
| Test (`14,471` order) | LightGBM L1 (`H0`, rata-rata 3 seed) | 3.784 (min 3.770, maks 3.792) | 5.291 | 0.062 | 0.228 |
| Test (`14,471` order) | LightGBM L1 (`H0`, rata-rata prediksi 3 seed) | 3.780 | — | — | — |
| Test (`14,471` order) | Dummy median (`11.1743` dari latih final) | 4.904 | 6.140 | -0.264 | 0.000 |
| CV `gap 30` (4 fold) | LightGBM L1 (`H0`, `P_DEFAULT`) | 5.335 | — | — | 0.203 |
| CV `gap 30` (4 fold) | Dummy median | 6.660 | — | — | 0.000 |

> **Catatan perbandingan:** `MAE` mentah pada `test` dan CV tidak setara karena periode `test` lebih cepat dan lebih seragam (`MAE` dummy `4.904` di `test` berbanding `6.660` di CV). Pembanding lintas periode yang tepat adalah **skill** (`1 - MAE_model / MAE_dummy`): `0.228` di `test` berbanding `0.203` di CV.

**Ringkasan bulanan Task A pada `test` (deskriptif):**

| Bulan | Jumlah Order | Aktual Rata-rata (hari) | Prediksi Rata-rata (hari) | MAE (hari) |
|---|---:|---:|---:|---:|
| `2018-06` | 1,964 | 8.571 | 11.599 | 4.488 |
| `2018-07` | 6,156 | 8.959 | 10.703 | 4.059 |
| `2018-08` | 6,351 | 7.733 | 9.021 | 3.290 |

Model memprediksi lebih lama daripada aktual di ketiga bulan; bias tertimbang sekitar **`+1.7` hari** (dihitung dari tabel bulanan).

### Task B — Peringkat Risiko Keterlambatan (`is_late`)

Prevalensi positif: latih final `0.076342`, `test 0.042844` (`620` positif dari `14,471` order), CV `gap 30` per fold `0.038`, `0.093`, `0.150`, `0.043` (rata-rata sekitar `0.081`).

| Metrik | Test (`H0`, logistic ber-clip) | CV `gap 30` (`H0`, logistic ber-clip) | Pembanding Acak |
|---|---:|---:|---:|
| ROC-AUC | 0.601 | 0.679 (rentang fold 0.625 sampai 0.756) | 0.500 |
| PR-AUC | 0.0723 | — | 0.042844 (prevalensi test) |
| Lift PR-AUC | 1.687 | 2.05 | 1.00 |
| Top 0.05 precision (test: 724 ditandai, 79 positif) | 0.109 | 0.229 | — |
| Top 0.05 recall | 0.127 | 0.152 | — |
| Top 0.05 lift vs prevalensi | 2.55 | ~2.8 (`0.229 / 0.081`) | 1.00 |
| Top 0.10 precision (test: 1,448 ditandai, 114 positif) | 0.0787 | 0.199 | — |
| Top 0.10 recall | 0.184 | — | — |
| Top 0.10 lift vs prevalensi | 1.84 | — | 1.00 |

**Ringkasan bulanan Task B pada `test` (deskriptif):**

| Bulan | Jumlah Order | Prevalensi | Rata-rata Skor |
|---|---:|---:|---:|
| `2018-06` | 1,964 | 0.0097 | 0.405 |
| `2018-07` | 6,156 | 0.0338 | 0.518 |
| `2018-08` | 6,351 | 0.0619 | 0.557 |

Rata-rata skor jauh di atas prevalensi; skor ini **bukan probabilitas terkalibrasi** (dugaan penyebab: `class_weight="balanced"` yang terkonfigurasi di `src/models/baselines.py`, namun **belum diuji** lewat eksperimen kalibrasi/unweighted).

---

## 6. BATASAN

1. **Performa Task A moderat dengan bias:** Skill terhadap dummy adalah `0.228`, dan pada periode `test` model rata-rata memprediksi lebih lama sekitar `+1.7` hari dibanding durasi aktual.
2. **Performa Task B di `test` lebih lemah dari CV:** `ROC-AUC` pada `test` (`0.601`) lebih rendah dari rata-rata CV (`0.679`) dan berada di bawah fold terburuk CV (`0.625`).
3. **Skor bukan probabilitas:** Skor Task B jauh melampaui prevalensi aktual dan hanya layak dipakai sebagai peringkat risiko relatif (tanpa threshold probabilitas tetap).
4. **Pergeseran distribusi antar bulan:** Prevalensi keterlambatan dan rata-rata durasi berubah cukup tajam antar bulan (termasuk lonjakan pada `2017-11`, `2018-02`, `2018-03` dan penurunan pada `2018-04` sampai `2018-06`).
5. **Asumsi ketersediaan fitur estimasi:** Asumsi bahwa `order_estimated_delivery_date` diketahui saat checkout didukung dokumentasi dataset dari **sumber sekunder**, bukan dibuktikan langsung dari data. Asumsi `order_delivered_customer_date` tercatat real-time tidak lagi relevan untuk model final karena fitur histori tidak dipakai.
6. **Data tidak dibersihkan dari ekstrem/anomali:** Order dengan durasi ekstrem dan `1,373` order dengan anomali kronologi timestamp tetap disertakan.
7. **Belum ada retraining atau pemantauan:** Belum tersedia mekanisme pelatihan ulang berkala maupun pemantauan pergeseran prevalensi/drift.
8. **Bukan GPS real-time / bukan prediksi gagal kirim:** Jarak merupakan jarak garis lurus Haversine antar sentroid kode pos, dan populasi latih hanya mencakup order berstatus `delivered`.

---

## 7. Cara Mereproduksi

### Kebutuhan Lingkungan
- **Notebook 01–05:** Dapat dijalankan secara lokal menggunakan `.venv` dengan `requirements.txt` (`pandas`, `numpy`, `ipykernel`).
- **Notebook 06–12:** Dijalankan di **Google Colab** (direkomendasikan karena keterbatasan perangkat keras PC lokal) dengan akses ke **Google Drive** untuk menyimpan artefak dan membaca file input.
- **File input wajib di `data/raw/`:** 9 CSV dataset Olist dari Kaggle.
- **File olahan di `data/processed/`:** `features_eligible.csv`, `features_extra_estimated_days.csv`, `targets_eligible.csv`, `payment_features_alternative.csv`, `split_assignment.csv`, serta `features_history_v1.csv` dan `features_history_v1_config.json` (dihasilkan notebook 09).

### Urutan Notebook
1. `01_data_exploration.ipynb` — Eksplorasi awal skema dan nilai hilang.
2. `02_relationship_analysis.ipynb` — Validasi primary key dan foreign key.
3. `03_data_preprocessing.ipynb` — Pembentukan master dataset, audit kronologi timestamp, target awal.
4. `04_feature_engineering.ipynb` — Rekayasa 27 fitur checkout dan finalisasi `targets_eligible.csv`.
5. `05_baseline_modeling.ipynb` — Split temporal `70/15/15` (`split_assignment.csv`).
6. `06_baseline_training_colab.ipynb` — Baseline ML & diagnostik drift.
7. `07_drift_and_feature_ablation_colab.ipynb` — Analisis drift bulanan dan ablasi `V0`–`V4`.
8. `08_estimate_diagnosis_and_target_formulation_colab.ipynb` — Diagnostik estimasi, `L1` vs `L2`, dan target selisih.
9. `09_history_features_colab.ipynb` — Fitur histori beraturan waktu ketat dan audit kebocoran.
10. `10_diagnostics_colab.ipynb` — Diagnostik volume, clipping `p1/p99`, dan bias bulanan.
11. `11_gap_regularization_threshold_colab.ipynb` — Eksperimen penutup (`gap 30`, regularisasi, threshold vs top-k).
12. `12_final_training_and_test_evaluation_colab.ipynb` — **Pelatihan final dan evaluasi `test` satu kali.**

> **Peringatan file kunci (`TEST_EVALUATED.lock`):** Jangan menjalankan ulang `notebooks/12_final_training_and_test_evaluation_colab.ipynb`. Notebook ini dijaga oleh file kunci `TEST_EVALUATED.lock` agar evaluasi `test` hanya terjadi satu kali. Menghapus kunci untuk menjalankan ulang membatalkan sifat evaluasi tunggal dan berisiko bias pemilihan setelah melihat hasil `test`.

---

## 8. Ringkasan Non-Teknis

Sistem ini mencoba menjawab dua pertanyaan saat pembeli baru saja membuat pesanan: **(1) kira-kira berapa hari paket akan sampai**, dan **(2) pesanan mana yang paling berisiko datang terlambat dibanding tanggal perkiraan**.

Untuk tebakan lama pengiriman, model lebih baik daripada tebakan rata-rata/nilai tengah sederhana (kesalahan rata-rata berkurang sekitar seperlima dibanding tebakan sederhana), tetapi tebakannya cenderung **sedikit terlalu lama** sekitar 1,7 hari pada periode uji. Untuk daftar prioritas pesanan berisiko terlambat, model mampu menyaring lebih banyak pesanan terlambat pada kelompok kecil teratas dibanding memilih secara acak, namun ketepatan keseluruhannya **terbatas** dan angkanya **tidak bisa dibaca sebagai peluang pasti**. Hal ini terjadi karena kondisi pengiriman di dunia nyata berubah cukup drastis dari bulan ke bulan, sementara model hanya melihat informasi sederhana yang tersedia tepat saat pesanan dibuat.

---

## 9. Struktur Repositori

```text
supply-chain-iq/
├── data/
│   ├── raw/                  # 9 CSV Olist (git-ignored)
│   ├── processed/            # Fitur, target, split, fitur histori (git-ignored)
│   └── external/             # Cadangan data eksternal (git-ignored)
├── docs/
│   └── experiment_log.md     # Log kronologis eksperimen notebook 05–12
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_relationship_analysis.ipynb
│   ├── 03_data_preprocessing.ipynb
│   ├── 04_feature_engineering.ipynb
│   ├── 05_baseline_modeling.ipynb
│   ├── 06_baseline_training_colab.ipynb
│   ├── 07_drift_and_feature_ablation_colab.ipynb
│   ├── 08_estimate_diagnosis_and_target_formulation_colab.ipynb
│   ├── 09_history_features_colab.ipynb
│   ├── 10_diagnostics_colab.ipynb
│   ├── 11_gap_regularization_threshold_colab.ipynb
│   └── 12_final_training_and_test_evaluation_colab.ipynb
├── src/
│   ├── data/                 # split.py, temporal_cv.py
│   ├── features/             # estimated_delivery.py, history.py, volume_normalization.py
│   ├── models/               # preprocessing.py, baselines.py, lgbm_presets.py, final.py
│   └── evaluation/           # metrics.py, ablation.py, diagnostics.py, diagnostics_v2.py, closing.py, final_eval.py
├── models/                   # Artefak model (di lokal: baseline_v1, ablation_v1, diagnostics_v1, history_v1)
├── tests/                    # Unit test untuk modul src/
├── app/                      # Cadangan API/aplikasi (belum dimulai)
├── AGENTS.MD                 # Handover teknis & aturan pengembangan
├── GEMINI.MD                 # Mendelegasikan ke AGENTS.MD
├── requirements.txt          # Dependensi lingkungan lokal dasar
├── README.md                 # Dokumentasi proyek
└── .gitignore
```

---

## Lisensi dan Atribusi

Belum ada lisensi proyek yang ditetapkan. Dataset **Brazilian E-Commerce Public Dataset by Olist** dimiliki oleh penerbit aslinya di Kaggle: https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce.
