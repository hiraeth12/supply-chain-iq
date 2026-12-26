# Log Eksperimen SupplyChainIQ (Notebook 05–12)

Dokumen ini mencatat secara kronologis rangkaian eksperimen pemodelan, ablasi fitur, diagnostik, dan evaluasi akhir pada proyek **SupplyChainIQ**. Seluruh angka berasal dari hasil eksekusi nyata pengguna di Google Colab (lihat juga [AGENTS.MD](../AGENTS.MD) dan [README.md](../README.md)). Seluruh nilai hasil ditulis dalam bentuk desimal atau rasio (tanpa tanda persen).

> **Catatan verifikasi silang:** Folder artefak `models/final_v1/`, `models/closing_v1/`, dan `models/diagnostics_v2/` tidak tersedia di repositori lokal saat dokumen ini ditulis. Angka untuk notebook 10, 11, dan 12 diambil langsung dari ringkasan eksekusi Colab pengguna dan belum diverifikasi silang terhadap file artefak lokal tersebut.

> **Aturan isolasi test:** Evaluasi pada data `test` dilakukan **satu kali** di notebook 12 dengan konfigurasi yang dibekukan sebelum label `test` dimuat (`TEST_EVALUATED.lock`). Hasil `test` tidak dipakai untuk menyetel parameter, memilih fitur, atau mengubah keputusan model.

---

## Notebook 05 — `05_baseline_modeling.ipynb` (Split Temporal)

- **(a) Pertanyaan yang ingin dijawab:** Bagaimana membagi data secara kronologis tanpa kebocoran waktu, dan bagaimana distribusi target berubah antar split?
- **(b) Apa yang dilakukan:** Split temporal deterministik dengan rasio `0.70 / 0.15 / 0.15` berdasarkan `order_purchase_timestamp` (`src/data/split.py::temporal_split`). Tidak ada pelatihan model.
- **(c) Bukti kunci:**
  - Prevalensi `is_late` (berbasis tanggal kalender): `train 0.0783` berbanding `val 0.0431`.
  - Rata-rata `delivery_duration_days`: `train 13.82` hari berbanding `val 10.84` hari.
- **(d) Keputusan atau temuan:** Split temporal disimpan di `data/processed/split_assignment.csv`. Terjadi pergeseran distribusi (drift) yang nyata antar periode baik pada prevalensi keterlambatan maupun durasi pengiriman. Data `test` diisolasi sejak tahap ini.
- **(e) Status hipotesis:** Tidak ada hipotesis model yang diuji (tahap pembagian data dan audit awal).

---

## Notebook 06 — `06_baseline_training_colab.ipynb` (Baseline ML)

- **(a) Pertanyaan yang ingin dijawab:** Seberapa baik performa baseline sederhana (`dummy`, `Ridge`, `LogisticRegression`, `LightGBM`) dengan 27 fitur awal pada split temporal?
- **(b) Apa yang dilakukan:** Pelatihan baseline untuk Task A (regresi durasi) dan Task B (klasifikasi keterlambatan) pada 27 fitur checkout (`V0`), ditambah satu split acak terstratifikasi hanya sebagai diagnostik drift.
- **(c) Bukti kunci:**
  - Task A `val` `MAE`: `dummy 5.694`, `Ridge 6.469`, `LightGBM 4.594`.
  - Task B `val` `ROC-AUC`: `LightGBM 0.639`, `logistic 0.642`; prevalensi `val 0.0431`.
  - Task B `train` `ROC-AUC` `LightGBM`: `0.899` (jarak besar terhadap `val`, menandakan overfitting dan drift).
  - Split acak terstratifikasi (diagnostik): `LightGBM` `ROC-AUC 0.789`.
- **(d) Keputusan atau temuan:** `Ridge` kalah dari `dummy` pada `val` temporal. `LightGBM` mengungguli `dummy` pada Task A tetapi mengalami celah `train–val` lebar pada Task B. Hasil split acak yang jauh lebih tinggi memperkuat indikasi pergeseran temporal (bukan sekadar sinyal lemah).
- **(e) Status hipotesis:** Hipotesis bahwa fitur kalender tertentu seperti `purchase_year` memicu ekstrapolasi buruk pada split temporal mulai muncul dan diuji pada notebook 07 (**konsisten tetapi belum terbukti** di tahap ini).

---

## Notebook 07 — `07_drift_and_feature_ablation_colab.ipynb` (Drift & Ablasi Fitur)

- **(a) Pertanyaan yang ingin dijawab:** Bagaimana profil drift bulanan pada `train + val`, serta bagaimana dampak penghapusan fitur waktu absolut dan penambahan `estimated_delivery_days`?
- **(b) Apa yang dilakukan:** Analisis `late_rate` bulanan dan ablasi varian fitur `V0`–`V4`:
  - `V0`: 27 fitur awal.
  - `V1`: `V0` tanpa `purchase_year`.
  - `V2`: `V0` tanpa `purchase_year`, `purchase_month`, `purchase_day`.
  - `V3`: `V0` + `estimated_delivery_days`.
  - `V4`: `V2` + `estimated_delivery_days` (25 fitur).
- **(c) Bukti kunci:**
  - `estimated_delivery_days` menaikkan Task B (`val` `LightGBM`: `V0 0.639` ke `V3 0.762`; `PR-AUC 0.082` ke `0.141`).
  - Menghapus `purchase_year` memperbaiki `Ridge` Task A (`MAE 6.47` ke `5.29`).
  - `late_rate` bulanan: lonjakan `2017-11 (0.124)`, `2018-02 (0.141)`, `2018-03 (0.190)`; rendah pada `2018-04` sampai `2018-06` (`0.045`, `0.066`, `0.013`).
- **(d) Keputusan atau temuan:** Fitur `estimated_delivery_days` memberi kenaikan kuat pada peringkat risiko Task B, namun tidak serta-merta memperbaiki `MAE` Task A. Fitur waktu absolut perlu dievaluasi lebih hati-hati dengan CV temporal.
- **(e) Status hipotesis:**
  - `purchase_year` memperburuk ekstrapolasi linear (`Ridge`): **didukung sebagian** (terbukti membaik di `Ridge`, namun efek lintas model dievaluasi lanjut di CV).
  - Penyebab lonjakan keterlambatan pada `2017-11`, `2018-02`, `2018-03`: **belum terbukti** (tidak diklaim sebagai fakta).

---

## Notebook 08 — `08_estimate_diagnosis_and_target_formulation_colab.ipynb` (Diagnostik Estimasi & Formulasi Target)

- **(a) Pertanyaan yang ingin dijawab:** Bagaimana perilaku `estimated_delivery_days` selama periode lambat, apakah objective `L1` membantu `MAE`, dan apakah formulasi target selisih (residual) memperbaiki Task A?
- **(b) Apa yang dilakukan:** Diagnostik bulanan estimasi terhadap durasi aktual, perbandingan objective `L2` vs `L1` dan target residual (`F2`) untuk Task A, serta expanding-window CV 4 fold untuk Task B.
- **(c) Bukti kunci:**
  - Estimasi tidak mengantisipasi periode lambat (durasi aktual memanjang sementara estimasi hampir tetap).
  - Objective `L1` menurunkan `MAE` Task A pada `val` (`V0: 4.598` ke `4.163`), tetapi tidak merata antar fold CV.
  - Formulasi target selisih tidak membantu Task A.
  - Task B CV: `logistic V4` `ROC-AUC 0.689`.
- **(d) Keputusan atau temuan:** Formulasi target selisih ditinggalkan. Objective `L1` diprioritaskan untuk `MAE` Task A (kemudian ditetapkan oleh pengguna sebagai objective utama Task A).
- **(e) Status hipotesis:**
  - Target residual memperbaiki Task A: **tidak terbukti** (performa lebih buruk dari target langsung).
  - Estimasi dari dataset mencerminkan kondisi periode lambat secara dinamis: **tidak terbukti** (estimasi hampir tidak berubah saat durasi aktual memanjang).

---

## Notebook 09 — `09_history_features_colab.ipynb` (Fitur Histori Beraturan Waktu Ketat)

- **(a) Pertanyaan yang ingin dijawab:** Apakah fitur histori operasional (tingkat sistem, seller, dan rute) yang mematuhi aturan waktu ketat dapat meningkatkan performa Task A dan Task B?
- **(b) Apa yang dilakukan:** Rekayasa fitur histori (`H1`–`H4`, dengan `H0 = V4` sebagai pembanding tanpa histori) memakai aturan ketat `delivered < purchase_t`, hanya dari pool `train + val` (data `test` dikecualikan), diikuti audit kebocoran.
- **(c) Bukti kunci:**
  - Audit kebocoran lulus.
  - Gain Task B `LightGBM` kecil (`H3` `ROC-AUC` CV `0.689` berbanding `H0 0.673`).
  - Tidak ada gain berarti pada `MAE` Task A dibandingkan `H0`.
- **(d) Keputusan atau temuan:** Fitur histori belum terbukti memberi peningkatan yang konsisten di kedua task; perilaku model linear dan sensitivitas terhadap gap waktu perlu didiagnosis.
- **(e) Status hipotesis:**
  - Fitur histori meningkatkan prediksi secara signifikan lintas model: **tidak terbukti** pada tahap ini (gain kecil pada `LightGBM` Task B saja, tidak ada gain `MAE` Task A).
  - Dugaan baru (volume sebagai proxy periode, lag indikator histori saat pemulihan, ekor berat merusak `logistic`): **konsisten tetapi belum terbukti**, diuji di notebook 10.

---

## Notebook 10 — `10_diagnostics_colab.ipynb` (Diagnostik Lanjutan)

- **(a) Pertanyaan yang ingin dijawab:** Mengapa model linear (`logistic`) tidak stabil dengan fitur histori, bagaimana pengaruh fitur volume, dan bagaimana bias bulanan saat kondisi pengiriman pulih?
- **(b) Apa yang dilakukan:** Evaluasi penghapusan/normalisasi volume, numeric quantile clipping `p1/p99` pada `logistic`, serta analisis bias bulanan.
- **(c) Bukti kunci:**
  - Fitur volume merugikan `logistic`.
  - Clipping `p1/p99` memulihkan fold 2 `logistic H3` (`ROC-AUC 0.510` ke `0.647`).
  - Bias bulanan konsisten dengan indikator histori yang bereaksi terlambat saat kondisi pulih.
  - Keputusan pengguna: metrik utama Task A adalah `MAE` (dengan objective `L1`).
- **(d) Keputusan atau temuan:** Clipping `p1/p99` dipertahankan untuk pipeline `LogisticRegression`. Evaluasi utama beralih ke protokol expanding-window CV dengan `gap 30 hari`.
- **(e) Status hipotesis:**
  - Clipping `p1/p99` memperbaiki stabilitas `logistic`: **terbukti** (fold 2 `H3` `ROC-AUC 0.510 -> 0.647`).
  - Fitur volume merugikan model linear (sebagai proxy periode): **didukung sebagian** (merugikan `logistic`, tidak merugikan `LightGBM`).
  - Indikator histori bereaksi terlambat saat pemulihan: **konsisten tetapi belum terbukti**.

---

## Notebook 11 — `11_gap_regularization_threshold_colab.ipynb` (Gap 30 Hari, Regularisasi & Threshold)

- **(a) Pertanyaan yang ingin dijawab:** Di bawah evaluasi realistis dengan `gap 30 hari`, varian fitur, model, preset regularisasi, dan aturan pengambilan keputusan apa yang paling stabil untuk dikunci sebelum evaluasi `test`?
- **(b) Apa yang dilakukan:** Perbandingan `V0`, `V1`, `H0`, dan varian histori di bawah CV `gap 30`; uji tiga preset regularisasi `LightGBM` pada `H0`; serta evaluasi threshold out-of-fold (OOF) dibandingkan aturan peringkat top-k.
- **(c) Bukti kunci:**
  - Task A CV `gap 30` (`LightGBM L1`, `MAE`): `V0 6.148` dan `V1 5.951` kalah dari `H0 5.335`; `V0` kalah di 4 dari 4 fold.
  - Regularisasi tambahan tidak membantu Task A pada `H0` (`5.335`, `5.338`, `5.359` untuk tiga preset).
  - Task B CV `gap 30`: `logistic` ber-clip `H0` `ROC-AUC 0.679`, setara atau lebih baik dari semua pembanding; fitur histori tidak menambah nilai di bawah gap.
  - Threshold dari prediksi OOF tidak stabil (`LightGBM` menandai `0.375` order di fold 4 dengan `precision 0.081`); aturan top-k stabil.
- **(d) Keputusan atau temuan:** Konfigurasi final dikunci sebelum menyentuh data `test` (lihat tabel ringkasan di bawah).
- **(e) Status hipotesis:**
  - Regularisasi lebih kuat memperbaiki `MAE` `LightGBM` pada `H0`: **tidak terbukti**.
  - Fitur histori menambah nilai di bawah `gap 30 hari`: **tidak terbukti**.
  - Threshold probabilitas OOF stabil saat prevalensi turun: **tidak terbukti** (tidak stabil).

---

## Notebook 12 — `12_final_training_and_test_evaluation_colab.ipynb` (Pelatihan Final & Evaluasi Test Satu Kali)

- **(a) Pertanyaan yang ingin dijawab:** Bagaimana performa model yang sudah dikunci ketika dilatih pada `train + val` dengan `gap 30 hari` dan dievaluasi **satu kali** pada data `test` yang terisolasi?
- **(b) Apa yang dilakukan:** Pelatihan final pada `76,576` baris (cutoff `2018-05-22 08:41:07`, `5,423` baris dibuang karena `gap 30 hari`, dari total `81,999` baris `train + val`, rentang `2016-09-15` sampai `2018-05-22`), audit runtime, pembekuan model dengan hash SHA-256 sebelum label `test` dimuat, lalu evaluasi tunggal pada `14,471` order `test` (`2018-06-21 08:41:07` sampai `2018-08-29 15:00:37`) dan penulisan `TEST_EVALUATED.lock`.
- **(c) Bukti kunci:**
  - Task A (`LightGBM L1`, `H0`, `P_DEFAULT`, tiga seed `42`, `7`, `123`): `MAE` rata-rata seed `3.784` (min `3.770`, maks `3.792`), `RMSE 5.291`, `R² 0.062`. `MAE` dari rata-rata prediksi tiga seed `3.780`. `Dummy median` (`11.1743` dari latih final): `MAE 4.904`, `RMSE 6.140`, `R² -0.264`. Skill terhadap dummy `0.228` (berbanding CV `gap 30`: `MAE 5.335`, dummy `6.660`, skill `0.203`).
  - Task A bulanan (deskriptif): `2018-06` (`n 1,964`, aktual `8.571`, prediksi `11.599`, `MAE 4.488`); `2018-07` (`n 6,156`, aktual `8.959`, prediksi `10.703`, `MAE 4.059`); `2018-08` (`n 6,351`, aktual `7.733`, prediksi `9.021`, `MAE 3.290`). Bias tertimbang sekitar `+1.7` hari (dihitung dari tabel bulanan).
  - Task B (`logistic` ber-clip `p1/p99`, `H0`): positif `test 620`, prevalensi `test 0.042844`, prevalensi latih final `0.076342`. `ROC-AUC 0.601`, `PR-AUC 0.0723`, lift `PR-AUC 1.687` (pembanding: `ROC-AUC 0.5`, lift `1.0`). Top `0.05`: ditandai `724`, positif `79`, `precision 0.109`, `recall 0.127`, lift `2.55`. Top `0.10`: ditandai `1,448`, positif `114`, `precision 0.0787`, `recall 0.184`, lift `1.84`.
  - Pembanding Task B CV `gap 30`: `ROC-AUC 0.679` (rentang per fold `0.625` sampai `0.756`), lift `PR-AUC 2.05`, `precision@5 0.229`, `recall@5 0.152`, `precision@10 0.199`; prevalensi per fold CV `0.038`, `0.093`, `0.150`, `0.043` (rata-rata sekitar `0.081`). `ROC-AUC test` berada di bawah fold terburuk CV. Lift top `0.05` terhadap prevalensi: sekitar `2.55` di `test` berbanding sekitar `2.8` di CV (`0.229 / 0.081`).
  - Task B bulanan (deskriptif): `2018-06` (`n 1,964`, prevalensi `0.0097`, rata-rata skor `0.405`); `2018-07` (`n 6,156`, prevalensi `0.0338`, skor `0.518`); `2018-08` (`n 6,351`, prevalensi `0.0619`, skor `0.557`).
- **(d) Keputusan atau temuan:** Hasil `test` dilaporkan apa adanya dan dikunci melalui `TEST_EVALUATED.lock`. Tidak ada perubahan konfigurasi atau penyetelan ulang setelah evaluasi.
- **(e) Status hipotesis:**
  - Penyebab rata-rata skor Task B jauh di atas prevalensi (dugaan: efek pembobotan kelas `class_weight="balanced"` yang terverifikasi ada di `src/models/baselines.py`): **dugaan, belum diuji**.

---

## Ringkasan Keputusan Terkunci

| Aspek | Task A (`delivery_duration_days`) | Task B (`is_late`, tanggal kalender) |
|---|---|---|
| Varian fitur | `H0` (`= V4`, 25 fitur; tanpa histori dan tanpa flag anomali) | `H0` (`= V4`, 25 fitur; tanpa histori dan tanpa flag anomali) |
| Model | `LightGBM` (`LGBMRegressor`), preset `P_DEFAULT`, tiga seed (`42`, `7`, `123`) | `LogisticRegression` (`class_weight="balanced"`, `max_iter=1000`) dengan clipping `p1/p99` |
| Objective / Fungsi | `regression_l1` (metrik utama: `MAE`; pembanding lintas periode: `skill`) | Peringkat risiko (`ROC-AUC`, `PR-AUC` lift, top `0.05`/`0.10`); tanpa threshold probabilitas |
| Protokol latih final | `train + val` dengan `order_purchase_timestamp <= TEST_START - 30 hari` (`76,576` baris) | `train + val` dengan `order_purchase_timestamp <= TEST_START - 30 hari` (`76,576` baris) |
| Alasan berbasis bukti | Mengalahkan `V0` di 4 dari 4 fold dan `V1` pada `gap 30`; regularisasi tambahan tidak membantu | Setara atau lebih baik dari semua pembanding pada `gap 30` (`ROC-AUC 0.679`); clipping menstabilkan fold 2; top-k lebih stabil daripada threshold OOF |

## Hal yang Dicoba Tetapi Tidak Dipakai

1. **`V0` (27 fitur awal) dan `V1` (tanpa `purchase_year`)** — Kalah dari `H0` pada CV `gap 30` (`V0 MAE 6.148` dan `V1 5.951` berbanding `H0 5.335`; `V0` kalah di 4 dari 4 fold).
2. **Fitur histori (`hist_*`)** — Tidak menambah nilai di bawah `gap 30 hari` baik pada Task A maupun Task B, serta menambah kompleksitas asumsi ketersediaan data real-time.
3. **Formulasi target selisih (residual target)** — Tidak membantu menurunkan `MAE` Task A pada eksperimen notebook 08.
4. **Regularisasi tambahan (`P_MODERATE`, `P_STRONG`)** — Tidak memperbaiki `MAE` Task A pada `H0` di CV `gap 30` (`5.335`, `5.338`, `5.359`).
5. **Threshold probabilitas dari prediksi OOF** — Tidak stabil lintas perubahan prevalensi (`LightGBM` menandai `0.375` order di fold 4 dengan `precision 0.081`); diganti aturan peringkat top-k.
