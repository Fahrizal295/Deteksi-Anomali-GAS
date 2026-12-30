# Laporan kesiapan Phase 7A

9 Desember 2026 · Windows AMD64 · repository pada HEAD `680e7559d8679d4b9d4e1caa1a9bfd1452682b19` beserta perubahan lokal Phase 0–6.

**Windows lulus 189 tes dengan 0 skip.** Ekspor Phase 6 menghasilkan 31 PNG dan 31 SVG dari fixture yang sudah ada. Pengumpulan data penelitian SENSOR dengan Isolation Forest **BLOCKED** karena kedua model lokal ditolak loader dan hasil audit provenance mengarah ke baseline DUMMY. Panduan persiapan rilis dan workflow penelitian tersedia di [PHASE_7A_WORKFLOW.md](PHASE_7A_WORKFLOW.md).

## 1. Audit repository Phase 0–6

| Prioritas | Temuan dan dampak | Penanganan untuk Phase 7A |
| --- | --- | --- |
| P0 · BLOCKED | `IsolationForestDetector.load()` menolak kedua Joblib karena `schema_version`, `feature_names`, dan `preprocessing_config` hilang. Model default juga mempunyai enam fitur dan interval 5 detik, sedangkan pipeline aktif memakai dua fitur dan interval 1 detik. Estimator terserialisasi dengan scikit-learn 1.8.0, environment proyek memakai 1.9.1. | Pertahankan artefak. Jadikan hash, provenance, dan hasil loader `READY` syarat sebelum trial IF SENSOR. |
| P0 · BLOCKED | Akuisisi sengaja melanjutkan saat model tidak kompatibel. Trial dapat berstatus `COMPLETED` dengan `model_status=MODEL_UNAVAILABLE`, seluruh prediksi IF kosong, serta beberapa metrik operasional tetap terisi. | Periksa status model saat pra-deployment dan pada manifest. Pisahkan kanal IF dan OPERATIONAL dalam BAB 6. |
| P1 · HIGH | Jalur Stage 2 lama memakai seed 42 untuk training dan skenario normal testing. Sebanyak 60 dari 60 nilai CO normal pada CSV Stage 2 lokal cocok dengan prefix resep training historis. Tidak ada pasangan CO/CO₂ lengkap yang identik pada perbandingan tersebut. | Catat reuse pada kanal CO sebagai kontaminasi evaluasi Stage 2. Data SENSOR aktual perlu baseline dan sesi uji terpisah yang dapat ditelusuri. |
| P1 · HIGH | `src/main.py` menjalankan training DUMMY dan menyimpan ke `data/models/isolation_forest.joblib` serta `data/results/stage2_results.csv`. CLI offline dengan `--approve` juga menulis ke path tujuan tanpa proteksi file yang sudah ada. Review baseline menerima CSV dengan kolom inti dan tidak mewajibkan bukti `source=SENSOR`, flag validitas, atau hash sumber. | Workflow Phase 7A memakai loader read-only untuk pemeriksaan. Pisahkan proses persetujuan model dari deployment. |
| P1 · HIGH | Klasifikasi membaca `labeled_samples.csv` dan memeriksa ledger bila ada. Evaluator performa juga memeriksa kesesuaian data mentah dengan label. Report memvalidasi identitas, konfigurasi, dan beberapa hasil ledger tetapi ringkasan antarfase belum membawa hash isi sampel. Perubahan file dengan identitas dan jumlah baris yang sama berisiko membuat tabel dan grafik berasal dari snapshot berbeda. | Arsipkan hash mentah dan ledger, bekukan salinan kerja, dan jalankan evaluator serta report terhadap daftar trial yang sama. |
| P1 · HIGH | Telegram mengecek baris terbaru setelah `getUpdates` yang dapat menunggu 25 detik, sementara freshness default 3 detik. Transisi singkat atau peringatan yang selesai di antara dua polling dapat terlewat. Trial menulis ke folder eksperimen, sehingga dashboard dan Telegram pada konfigurasi live akan menampilkan feed lama. | Gunakan keduanya sebagai monitoring live terpisah. Ambil keputusan dan latensi penelitian dari log lokal. Verifikasi jalur Telegram aktual setelah diotorisasi. |
| P2 · MEDIUM | Pipeline menyimpan riwayat dan menghitung ulang preprocessing serta inference batch setiap siklus. Waktu dan memori bertambah seiring panjang trial. Waktu sensor, sleep, flush CSV, tampilan, dan Telegram berada di luar `processing_total_ms`. | Gunakan rencana jumlah sampel sebelum trial. Catat `history_size` dan `inference_ready_rows`, lalu ukur timing perangkat target. |
| P2 · MEDIUM | Akuisisi menggunakan waktu monotonic untuk cadence dan UTC untuk timestamp pengukuran. Pipeline dan labeler mengharuskan timestamp pengukuran naik ketat. Koreksi wall clock yang mundur dapat menghentikan atau membuat trial ditolak. Nilai `--duration` dipakai oleh `collect-baseline`; trial mengambil batas `--max-samples`. | Sinkronkan jam sebelum trial dan simpan log sinkronisasi. Pakai opsi sesuai mode. |
| P2 · MEDIUM | Saat backend visual gagal di tengah ekspor, generator mempertahankan HTML dan dapat melaporkan exit sukses dengan ekspor parsial. Output dipublikasikan ke folder baru, tetapi file yang sudah tercipta pada kegagalan masih dapat tersisa. | Periksa pesan keterbatasan serta pasangan PNG/SVG. Ulangi ke direktori baru bila ekspor tidak lengkap. |

### Integrasi dan kontrak yang diperiksa

| Jalur | Hasil |
| --- | --- |
| Akuisisi dan adapter | Mode SENSOR dan baseline dibatasi dari Windows. Jalur uji memakai pembaca tiruan. Adapter UART dan I2C diinisialisasi saat dibutuhkan. Lock bekerja bila proses berbagi path yang sama. Live dan baseline menolak append ke header yang berbeda. |
| Pipeline dan eksperimen | `SensorReading` → validasi → SMA kausal → ekstraksi fitur → model opsional → status. Sampel invalid tidak memasuki riwayat valid. Mode trial mengaktifkan instrumentasi, memakai `LIVE_FIELDS` ditambah identitas trial dan field waktu, lalu menulis `samples.csv` serta manifest skema 1.0. `Ctrl+C` menghasilkan `INTERRUPTED`. |
| Label dan klasifikasi | Header dan identitas trial divalidasi. SENSOR memakai interval independen UTC dengan offset eksplisit, format setengah terbuka dan larangan overlap. Labeler menjaga file asli dan menolak penimpaan label. Evaluator melaporkan cakupan IF dan OPERATIONAL secara terpisah, mengeluarkan trial non-`COMPLETED`, serta mengelompokkan hasil berdasarkan sumber, hash model, dan konfigurasi. |
| Performa | Menggunakan waktu keputusan lokal untuk latensi SENSOR, crossing referensi untuk lead time dengan fallback operasional eksplisit, dan clock monotonic per siklus untuk sampling. Ringkasan komputasi mempertimbangkan kategori dan ukuran batch. Pertahankan nilai N/A saat prasyarat bukti tidak terpenuhi. |
| Report | Menggunakan daftar trial yang sama dengan hasil evaluasi, membuat HTML offline, grafik SENSOR/DUMMY, dan tujuh tabel CSV/Markdown. Statistik performa ditampilkan menurut platform. |
| Dashboard dan Telegram | Keduanya memakai `GAS_DATA_FILE` pada feed live. Dashboard menampilkan freshness, kualitas, IF, dan safety status. Kontrol Start/Pause/Reset dikirim lewat file terpisah. Telegram mengotorisasi chat, menguji perintah/refresh dan jalur notifikasi lewat mock, serta menyajikan waktu WIB. |
| CLI | `--help` diperiksa untuk acquisition, offline training, ground truth, kedua evaluator, report, Telegram, dan Streamlit. Untuk output help Streamlit yang dipipe pada PowerShell Windows, `PYTHONIOENCODING=utf-8` mengatasi kegagalan encoding CP1252 yang teramati. |

## 2. Ekspor statis dan laporan offline

- Plotly **7.1.0**, Kaleido **1.5.2**, Choreographer **1.4.0**, Chrome **158.0.8127.108** dari instalasi Windows. Kaleido dan transitif yang belum ada dipasang pada `.venv` di dalam repository. Interpreter pada direktori induk tidak dipakai untuk tes.
- Tes aktual `test_kaleido_renders_real_png_and_svg` telah berjalan tanpa skip. Report juga dibangun dari fixture `report_inputs` yang sudah ada melalui `generate_report(..., static_formats=("png", "svg"))`. Tidak ada trial tambahan di repository.
- Semua **31 PNG** didekode penuh dengan Pillow, memiliki piksel bervariasi, dan lebarnya **2.800 px**. Tingginya 940, 1.700, 1.720, 1.760, atau 2.300 px sesuai layout. Semua **31 SVG** berhasil diparse sebagai SVG, berisi jalur vektor, dan lebarnya 1.400 px. Stem PNG dan SVG berpasangan tanpa pesan penghentian ekspor.
- Chrome headless membuka PNG dan SVG dari file lokal dan mengonfirmasi dimensi intrinsik. Laporan HTML dari fixture yang sama dirender sampai selesai melalui `file://` dengan jaringan Chrome dimatikan. Semua **19 grafik interaktif** dan **14 tabel HTML** tampil dengan Plotly.js lokal.

## 3. Regression testing

| Eksekusi | Hasil |
| --- | --- |
| `tests/test_offline_training.py tests/test_model_compatibility.py` | **7 lulus** dalam 2,39 detik. Empat tes baseline mencakup persetujuan, skenario abnormal, frame reuse/expired, dan kebijakan STCC4. Tiga tes model mencakup penyimpanan/pemuatan, metadata hilang, dan fitur salah. |
| Jalur `approved=True` memakai `baseline_frame` dari unit test | **Lulus**. Artefak sementara dipasang dan dimuat kembali dengan dua fitur dan tujuh baris siap dari 12 baris input. |
| `python -m pytest -q -p no:cacheprovider -rs --basetemp <temp-regression>` | **189 lulus, 0 gagal, 0 skip** dalam 23,10 detik. Seluruh 20 modul tes, termasuk tes training in-memory di modul lain serta ekspor aktual, ikut berjalan. |
| Streamlit AppTest | **Lulus**. Dataset live DUMMY yang sudah ada dibaca sebagai input read-only. Dashboard merender 10 metrik dan dua grafik tanpa exception. |

Daftar node ID dari lima tes yang dikecualikan pada run historis tidak tersedia dalam repository yang diaudit. Tidak ada pengecualian pada run penuh Phase 7A. Uji terisolasi dijalankan dari salinan `src/` dan `tests/` dengan direktori sistem sementara terpisah untuk training dan regresi, tanpa menyalin `data/`, model penelitian, atau file `.env`. Script diagnostik hardware berdiri sendiri di luar suite pytest Windows. Tes adapter, diagnostik, dan Telegram memakai fake atau mock.

## 4. Provenance model Isolation Forest

| Atribut | Model default | Artefak smoke |
| --- | --- | --- |
| Path | `data/models/isolation_forest.joblib` | `data/models/smoke.joblib` |
| SHA-256 | `2bed10398bd56400a7bf857d2b2466abd063fdaa28287a6f8509b68b9eb3dda7` | `183c3b68e30b24a1a01bbf8504d0df8f9d5acee93b8b1ca3d2e96f1b2987ef48` |
| Estimator tersimpan | `sklearn.ensemble.IsolationForest`, wrapper `src.anomaly_detector.IsolationForestDetector`, fitted | Sama |
| Nama fitur | Metadata nama fitur tidak tersedia. Urutan yang cocok dengan statistik scaler dan kode historis `35a827e` ialah `co_ma`, `co2_ma`, `delta_co`, `delta_co2`, `rate_co`, `rate_co2`. | Metadata nama fitur tidak tersedia. Urutan yang cocok dengan statistik scaler dan implementasi sejak `c203433` ialah `co_ma`, `co2_ma`. |
| Scaler | `sklearn.preprocessing.StandardScaler(copy=True, with_mean=True, with_std=True)`, enam dimensi | Scaler dan parameter sama, dua dimensi |
| Parameter IF | `n_estimators=100`, `contamination=0.03`, `max_samples='auto'`, `max_features=1.0`, `bootstrap=False`, `n_jobs=None`, `random_state=42`, `verbose=0`, `warm_start=False` | Sama |
| SMA dan interval tersimpan | 5 sampel, 5 detik | 5 sampel, 1 detik |
| Sampel yang masuk fit | 115, konsisten antara `scaler.n_samples_seen_`, jumlah internal forest, dan `max_samples_` | 115 dengan bukti yang sama |
| Sumber training | **DUMMY berdasarkan kecocokan statistik** terhadap resep `generate_training_data()`, 120 sampel mentah normal dan seed 42. Path sumber asli, ID sesi, dan log training tidak tersedia. | **DUMMY berdasarkan kecocokan statistik** terhadap resep yang sama dengan interval 1 detik. Path sumber asli, ID sesi, dan log training tidak tersedia. |
| Periode data saat training | Tidak tersedia pada artefak atau catatan lokal. Timestamp yang dibuat ulang oleh resep bergantung pada saat generator dipanggil. | Sama |
| Python saat training | Tidak tercatat | Tidak tercatat |
| scikit-learn saat serialisasi | **1.8.0** dari `_sklearn_version` dan peringatan saat dibaca pada 1.9.1. Riwayat fit yang independen tidak tersedia. | Sama |
| Loader aktif | **Ditolak** karena metadata skema hilang, dengan tambahan mismatch enam fitur dan interval historis | **Ditolak** karena metadata skema hilang |

Pemeriksaan provenance menghitung ulang statistik baseline resep historis di memori tanpa fitting, menghasilkan selisih absolut maksimum **0** untuk mean, variance, dan scale kedua scaler. Ini adalah inferensi asal berbasis isi artefak. Perbandingan dengan `data/results/stage2_results.csv` menemukan reuse CO yang dijelaskan pada audit P1. Tidak ada baseline SENSOR atau log training yang menautkan kedua hash ini ke pengumpulan aktual. Kebocoran untuk evaluasi SENSOR belum dapat diuji karena data penelitian SENSOR dan model SENSOR berprovenance belum tersedia.

## 5. Dependency readiness

Environment yang digunakan adalah `.venv\Scripts\python.exe` di akar repository, **Python 3.13.3** AMD64 dan pip **25.0.1**. `pip check` melaporkan **No broken requirements found** setelah pemasangan visual. `requirements.txt` awal tetap merupakan daftar tanpa pin lintas peran, sehingga snapshot berikut direkam sebagai kandidat reproduksi Windows.

| Peran | Paket dan versi teramati |
| --- | --- |
| Runtime Pi 4 | Akuisisi/inference memakai NumPy **2.5.4**, pandas **3.1.0**, SciPy **1.18.1**, scikit-learn **1.9.1**, Joblib **1.6.0**, threadpoolctl **3.7.0**, python-dateutil **3.0.0**, pyserial **3.5**, dan smbus2 dengan pin kandidat **0.6.1** untuk I2C. Paket smbus2 tersedia di environment induk dan absen pada `.venv` proyek yang lulus tes Windows. Dashboard menambah Streamlit **1.66.1** dan Plotly **7.1.0**. Telegram memakai Bot API melalui pustaka standar Python, pandas, serta basis data zona waktu OS atau tzdata **2026.5**. Versi ML deployment mengikuti artefak yang disetujui. |
| Evaluasi offline laptop | NumPy, pandas, SciPy, scikit-learn, Joblib dan transitif ML. Entry point evaluasi tidak memuat Joblib penelitian, tetapi mengimpor modul bersama yang memerlukan dependency ML. |
| Visualisasi laptop | Plotly **7.1.0** untuk report HTML. PNG/SVG menambah Kaleido **1.5.2**, Choreographer **1.4.0**, Logistro **2.0.1**, platformdirs **4.14.10**, simplejson **4.3.0**, dan Chrome **158.0.8127.108**. |
| Development dan testing | pytest **9.1.1**, Pillow **13.0.0** untuk verifikasi PNG Phase 7A, serta paket runtime dan visual sesuai cakupan tes. |

Gunakan [snapshot versi paket Windows](requirements-windows-phase7a.txt) pada virtual environment baru dengan Python yang sama. Snapshot adalah pin versi paket tanpa hash wheel. Untuk reproduksi jangka panjang, arsipkan wheel sesuai OS/arsitektur dan catat SHA-256 serta versi Chrome. Verifikasi kembali ketersediaan wheel ARM64, versi OS, dan Python minor target sebelum instalasi Pi. Kecocokan dependensi menurut pip tidak menjamin artefak Joblib kompatibel. Menyamakan scikit-learn ke 1.8.0 masih menyisakan metadata yang hilang dan mismatch kontrak model default. [Dokumentasi persistensi scikit-learn](https://scikit-learn.org/stable/model_persistence.html) · [Dokumentasi ekspor Plotly](https://plotly.com/python/static-image-export/)

```powershell
$Repro = Join-Path $env:TEMP ("gas-repro-" + [guid]::NewGuid())
py -3.13 -m venv $Repro
$ReproPy = Join-Path $Repro 'Scripts/python.exe'
& $ReproPy -m pip install -r requirements-windows-phase7a.txt
& $ReproPy -m pip check
```

## 6. File dan ringkasan Git

- Phase 7A menambahkan `PHASE_7A_READINESS.md`, `PHASE_7A_WORKFLOW.md`, dan `requirements-windows-phase7a.txt` sebagai file untracked. Pemasangan Kaleido dan transitif tercatat di virtual environment yang diabaikan Git.
- Diff tracked yang sudah ada saat audit dimulai mencakup tujuh file, **489 penambahan dan 36 penghapusan**. Lokasinya `README.md`, `src/acquisition_service.py`, `src/dummy_generator.py`, `src/evaluation.py`, `src/models.py`, `src/sensor_pipeline.py`, dan `tests/test_dummy_generator.py`. Ada 15 file untracked bawaan, termasuk modul evaluator/report, Telegram, template environment, dan tes Phase 0–6. Tidak ada staged change saat audit dimulai.
- Phase 7A memakai perubahan dokumentasi dan snapshot paket saja. Model, data lama, implementasi algoritma, threshold, konfigurasi SMA, dan ground truth dipertahankan. Tidak ada commit, push, atau akses ke Raspberry Pi.
- Pemeriksaan akhir `git diff --check` lulus. SHA-256 kedua model dan seluruh delapan file yang teramati di `data/` cocok dengan audit baca awal.

## 7. Checklist akhir

| Status | Hasil atau pekerjaan yang tersisa |
| --- | --- |
| **VERIFIED ON WINDOWS** | CLI, kontrak schema antarfase pada fixture, regresi 189 tes, training sementara yang terisolasi, dashboard AppTest, Telegram dengan mock, ekspor 31 PNG dan 31 SVG, HTML offline, audit model, dan `pip check`. |
| **READY FOR DEPLOYMENT** | Dokumentasi backup dan snapshot transfer, kandidat dependency, pemeriksaan model, perintah experiment mode serta transfer data, workflow labeling/evaluasi/report, dan instruksi monitoring. |
| **PENDING HARDWARE VERIFICATION** | OS/arsitektur/Python Pi dan instalasi wheel, UART, I2C, izin perangkat, warm-up, CRC, pembacaan aktual, frame freshness/reuse, cadence, sinkronisasi jam, serta timing perangkat target. |
| **BLOCKED** | Trial penelitian SENSOR yang membutuhkan IF dan metrik IF aktual menunggu artefak SENSOR kompatibel dengan provenance jelas. Latensi dan performa penelitian aktual menunggu trial SENSOR yang sah. |
| **REQUIRES USER APPROVAL** | Mulai Phase 7B, gunakan perangkat target dan kredensial Telegram nyata, serta pilih tindakan terkait model penelitian setelah menilai bukti provenance. |
