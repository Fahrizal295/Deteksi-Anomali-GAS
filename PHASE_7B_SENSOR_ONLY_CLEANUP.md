# Phase 7B — Audit cleanup SENSOR-only

9 Desember 2026 · Pemeriksaan software Windows. Akuisisi fisik dan training model penelitian belum dilakukan.

## Inventaris dan penghapusan

| Area | Komponen sebelum cleanup | Hasil |
| --- | --- | --- |
| Generator dan CLI lama | src/dummy_generator.py berisi GasSample, SCENARIOS, generate_scenario, generate_training_data, generate_testing_data, samples_to_records, dan TelegramTestDetector. src/main.py melatih dari generator dan dapat menimpa model default. | Kedua file dihapus. Preprocessing menerima SensorReading. |
| Akuisisi | Mode dummy, --scenario, EXPERIMENT_DUMMY_SCENARIOS, generator sample, pergantian skenario melalui file kontrol, fallback detector Telegram, train_normal_detector, dummy_reading, dan helper error_reading yang tidak dipakai. | Hanya mode sensor dan collect-baseline. --scenario-id menyimpan identitas fisik S1–S3. Kontrol live Start/Pause/Reset tetap tersedia. Sensor gagal menulis atau mengembalikan SENSOR ERROR sesuai jalur kegagalan. Model yang ditolak dilaporkan sebagai MODEL_UNAVAILABLE. |
| Konfigurasi | SimulationConfig, random_seed generator dan daftar pembanding SMA dari alur lama. | PipelineConfig menyimpan konfigurasi aktif. Interval, SMA, threshold dan parameter Isolation Forest tetap sama. |
| Dashboard dan Telegram | src/dashboard_state.py, pilihan mode, dropdown skenario, label simulasi dan detector khusus Telegram. | State machine dan kontrol simulasi dihapus. Dashboard dan Telegram berbagi parser feed source=SENSOR. Notifikasi threshold, error, recovery, dan perintah status tetap tersedia. |
| Eksperimen dan ground truth | dummy_protocol, label generator, koordinat indeks, serta pengecualian TELEGRAM_TEST_MODEL. | Manifest dan sampel memerlukan SENSOR. Ledger memakai UTC independen dengan offset eksplisit. Kolom indeks yang lama dipertahankan kosong pada header ledger untuk kompatibilitas trial SENSOR. |
| Evaluasi dan report | Evaluator Stage 2 dengan label dari skenario, cabang waktu sintetis, tabel/grafik simulasi, dan agregasi multi-source. | Pertahankan binary_confusion_counts serta definisi metrik Phase 4–6. Time basis SENSOR tetap UTC dan sampling monotonic. Trial/row non-SENSOR ditolak. Pertahankan pengelompokan trial, skenario, model dan konfigurasi, serta pemisahan OS/hardware pada performa. |
| Dependency dan dokumentasi | NumPy generator, inferensi model, pandas, scikit-learn, Joblib, pustaka sensor, Plotly/Streamlit, dan pytest. Instruksi lama ada di README dan panduan Phase 7A. | Semua paket yang tercantum masih mempunyai pemakai aktif berdasarkan peran. Tidak ada paket khusus generator yang perlu dihapus. README dan jalur dokumentasi aktif diperbarui. Laporan audit Phase 7A dipertahankan. |

## Arsip historis terverifikasi

Tujuh artefak dipindahkan dari data aktif ke **archive/phase7a-historical/originals/** setelah setiap entri ZIP dibaca ulang dan cocok dengan SHA-256 Phase 7A. Verifikasi SHA-256 diulang setelah pemindahan. ZIP dan salinan asli berada pada workspace lokal. Folder arsip diabaikan Git dan perlu dikecualikan dari paket rilis. Loader aktif menolak model tanpa manifest provenance SENSOR, termasuk kedua model historis.

| Path asal | Isi |
| --- | --- |
| data/live_readings.csv | 5 baris DUMMY |
| data/smoke.csv | 8 baris DUMMY |
| data/telegram_test.csv | 2.811 baris DUMMY |
| data/telegram_test_run.csv | 120 baris DUMMY |
| data/results/stage2_results.csv | 300 baris keluaran generator/evaluator Stage 2 |
| data/models/isolation_forest.joblib | Model historis, 6 fitur dan 115 baris fit |
| data/models/smoke.joblib | Model historis, 2 fitur dan 115 baris fit |

[Manifest arsip dan SHA-256 per file](archive/phase7a-historical/manifest.json) · [SHA-256 backup.zip](archive/phase7a-historical/backup.zip.sha256)

Tidak ada CSV SENSOR aktual dalam inventaris data aktif yang diperiksa saat pemindahan. Marker lock tetap ada. Audit histori model dan reuse kanal CO pada Stage 2 tetap tersedia. [Laporan Phase 7A](PHASE_7A_READINESS.md)

## Kesiapan training dan model

- Kolektor baseline menghasilkan CSV eksklusif per session_id dan sidecar dengan status, catatan akuisisi serta hash. Training mereview hash dari byte yang diparse, provenance, timestamp, sumber, ID per sampel, validitas kedua sensor, frame segar, status STCC4, fitur finite dan feature readiness.
- Rencana training mewajibkan reservasi ID sesi evaluasi, menolak overlap ID/hash yang terdaftar, dan mereset SMA per sesi. Scaler hanya di-fit pada baris siap dari sesi training. Validasi label/evaluasi menolak overlap ID atau waktu pengukuran dengan sesi training bila metadata model tersedia. Trial SENSOR skema 1.0 yang lebih lama masih dapat dibaca bila kolomnya cocok.
- Artefak schema **3.0** menyimpan model ID, waktu training, sumber SENSOR, dataset ID/hash dan periode, jumlah sampel fit, urutan fitur, konfigurasi SMA/scaler/IF, versi dependensi, Git dan SHA-256 model. Loader memeriksa sidecar dan hash sebelum deserialisasi, lalu mencocokkan metadata tertanam. Output model dibuat secara eksklusif.
- CLI training sekarang memakai **review PLAN**, **train PLAN --model PATH --model-id ID --approve**, dan **verify PATH**. Kolektor baseline menggunakan **--mode collect-baseline --duration --session-id --baseline-notes --output**. Akuisisi live/trial mempertahankan **--mode sensor**, **--trial-id** dan **--scenario-id**. CLI labeling, kedua evaluator, report, dan Telegram mempertahankan sintaks penelitian SENSOR.
- Persyaratan sebelum trial aktual adalah baseline SENSOR yang lolos review, model yang disetujui lalu dibekukan, serta uji perangkat. [Training](PHASE_7B_TRAINING_PROTOCOL.md) · [Eksperimen](PHASE_7B_EXPERIMENT_PROTOCOL.md) · [Pengujian fungsional](PHASE_7B_FUNCTIONAL_TESTING.md)

## Regresi dan alasan penghapusan tes

**Sebelum cleanup 189 lulus. Sesudah cleanup 190 lulus, 0 gagal, 0 skip dalam 21,21 detik.** Suite dijalankan dari salinan src dan tests di direktori sementara tanpa data atau model penelitian. Perubahan jumlah adalah 21 kasus lama yang dihapus, dan 22 kasus tambahan dari perluasan validasi training/model serta coverage SENSOR-only. Tes yang diperbarui untuk menguji pengganti perilaku lama tetap dihitung satu kasus.

| Kasus lama yang dikeluarkan | Alasan |
| --- | --- |
| 5 di test_dummy_generator.py | Reproduksibilitas generator, paket latihan/uji sintetis, generator crossing, fase detector Telegram dan penolakan nama generator hilang bersama generator. |
| 2 di test_dashboard_state.py | Jalur state streaming internal dan pause/reset simulasi dihapus. Suite tetap menguji lock dan dashboard live. |
| 2 di test_telegram_dummy_integration.py | Acquisition mode telegram_test dan detector khusus dihapus. Ambang serta recovery kini juga diuji dari feed SENSOR fixture sampai API mock. |
| 3 parameter skenario dari test_dummy_trials_label_generator_phases di test_ground_truth.py | Ground truth tidak diturunkan dari fase generator. Uji ledger SENSOR dan penolakan source tetap ada. |
| 1 parameter TELEGRAM_TEST di test_ground_truth.py dan 1 di test_offline_evaluation.py | Detector khusus dihapus. Eksklusi model absen/tidak siap tetap diuji. |
| 1 di test_pipeline_instrumentation.py | Instrumentasi pengganti detector Telegram dihapus. Warm-up, batch IF, model unavailable, invalid sample, dan timing tetap diuji. |
| 6 di test_stage2.py | Empat kasus helper lama, yaitu test_evaluation_marks_threshold_and_early_warning_statuses, test_anomaly_metrics_use_isolation_forest_only_not_threshold_status, test_early_warning_report_includes_non_crossing_and_null_lead_time, dan test_lead_time_is_threshold_time_minus_first_prior_warning, digantikan cakupannya oleh pipeline dan evaluator penelitian yang aktif. test_detector_rejects_non_normal_training_data_to_prevent_leakage serta test_feature_extraction_resets_delta_at_event_boundary berpindah cakupan ke validasi provenance dan SMA per sesi. |

Tes mencakup adapter dan diagnostik dengan fake, model dan training sementara, instrumentasi, label, perhitungan klasifikasi/performa, dashboard Streamlit AppTest, Telegram mock, dan report. Tes negatif penolakan input non-SENSOR memakai fixture unit test. Tidak ada trial sintetis yang dijalankan di aplikasi.

## Verifikasi ekspor dan dependensi

- Plotly **7.1.0**, Kaleido **1.5.2**, Chrome **158.0.8127.108**. Pipeline report aktual mengekspor **20 PNG** pada lebar **2.800 piksel** dan **20 SVG** pada lebar **1.400 piksel** dari fixture SENSOR yang sudah ada. Semua PNG terdekode dan semua SVG terparse. Chrome membuka kedua format dan merender **12 grafik interaktif** serta **7 tabel** dari report lokal dengan jaringan dimatikan.
- Python **3.13.3** pada venv proyek. pip check bersih, dan freeze sesuai **52 pin** snapshot Windows. Tidak ada instalasi atau upgrade dependency pada Phase 7B. Paket runtime Pi/ARM64 dan kompatibilitas artefak final tetap diverifikasi pada deployment.
- Help untuk acquisition, offline_training, ground_truth, offline_evaluation, performance_evaluation, evaluation_report, dan telegram_service diperiksa di Windows. Pemindaian sumber runtime tidak menemukan referensi mode simulasi lama.

## File dan status Git

- **Dihapus**. src/dummy_generator.py, src/dashboard_state.py, src/main.py, tests/test_dummy_generator.py, tests/test_dashboard_state.py, tests/test_telegram_dummy_integration.py.
- **Konfigurasi dan dokumentasi aktif diubah**. .gitignore, README.md, PHASE_7A_WORKFLOW.md.
- **Sumber diubah**. src/acquisition_service.py, src/anomaly_detector.py, src/config.py, src/dashboard.py, src/evaluation.py, src/evaluation_report.py, src/experiment_logging.py, src/feature_extraction.py, src/ground_truth.py, src/offline_evaluation.py, src/offline_training.py, src/performance_evaluation.py, src/preprocessing.py, src/sensor_pipeline.py, src/sensors/ze07_co.py, src/telegram_service.py, src/warning_manager.py. Sumber baru adalah src/live_feed.py dan src/provenance.py.
- **Tes diubah**. test_baseline_collection.py, test_evaluation_report.py, test_experiment_logging.py, test_ground_truth.py, test_live_monitoring.py, test_model_compatibility.py, test_offline_evaluation.py, test_offline_training.py, test_performance_evaluation.py, test_pipeline_instrumentation.py, test_preprocessing.py, test_sensor_pipeline.py, test_stage2.py, test_telegram_service.py. Fixture baru ada di tests/sensor_fixtures.py.
- **Dokumen baru**. Laporan ini, protokol training, protokol eksperimen, dan prosedur pengujian fungsional. Status Git turut memuat file Phase 0–7A yang sudah untracked ketika cleanup dimulai. Tidak ada commit atau push.
- **Git**. Diff tracked terhadap HEAD mencakup 26 file, +978/−1.266 baris, termasuk perubahan bawaan. Perubahan `src/models.py` sudah ada sebelum Phase 7B. `git diff --check` lulus dan staging area kosong. CLI aktual menolak `--mode dummy` dan menolak kedua model di path arsip.

## Blocker yang tersisa

| Status | Kebutuhan |
| --- | --- |
| VERIFIED ON WINDOWS | Regresi, parser input SENSOR-only, verifikasi model sementara, ekspor dan laporan offline, dashboard dan Telegram mock, serta arsip historis |
| PENDING HARDWARE VERIFICATION | Akuisisi ZE07-CO/STCC4, warm-up fisik, kontrol live, penyimpanan pada Pi, konfigurasi dan penerima Telegram, timing dan sinkronisasi jam |
| BLOCKED | Fit artefak penelitian dan eksperimen IF menunggu baseline SENSOR aktual dan verifikasi artefak yang dibekukan |
| REQUIRES USER APPROVAL | Tahap berikutnya, durasi baseline, jumlah pengulangan, rencana trial, akses Pi dan Telegram nyata |
