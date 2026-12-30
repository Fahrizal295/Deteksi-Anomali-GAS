# Deteksi Anomali Gas CO dan CO₂

Sistem penelitian memakai pengukuran SENSOR aktual dari Winsen ZE07-CO melalui UART dan DFRobot Gravity STCC4 SEN0678 melalui I2C. Akuisisi berjalan di Raspberry Pi. Windows dapat meninjau baseline, memeriksa atau menyiapkan artefak model, menjalankan evaluasi offline, dan merender laporan.

| Panduan | Isi |
| --- | --- |
| [Protokol training](PHASE_7B_TRAINING_PROTOCOL.md) | Akuisisi baseline SENSOR, review dataset, pemisahan sesi, model dan pembekuan artefak |
| [Protokol operator Phase 11](data/reports/phase_11_readiness/operator_protocol.md) | S1/S2 aktif, S3/S4 ditangguhkan, marker operator, audit Telegram dan evaluasi SENSOR |
| [Protokol eksperimen historis Phase 7B](PHASE_7B_EXPERIMENT_PROTOCOL.md) | Riwayat metodologi ledger, labeling, evaluasi, grafik dan tabel BAB 6 |
| [Pengujian fungsional](PHASE_7B_FUNCTIONAL_TESTING.md) | Persiapan Pi, sensor, penyimpanan, dashboard, Telegram, dan pemeriksaan Windows |
| [Audit Phase 7B](PHASE_7B_SENSOR_ONLY_CLEANUP.md) | Inventaris penghapusan, verifikasi arsip, regresi, dan pekerjaan tersisa |
| [Audit historis Phase 7A](PHASE_7A_READINESS.md) | Provenance dan temuan sebelum perubahan metodologi |

## Arsitektur

- **Akuisisi** membaca ZE07-CO dan STCC4 dengan jadwal nominal 1 detik. Kanal CO menyimpan metadata frame fresh/reused/expired. STCC4 memeriksa CRC dan menerima raw status 0x0000 serta 0x0100 sesuai kebijakan konfigurasi.
- **Pipeline** memvalidasi sampel, menghitung SMA kausal 5 observasi valid, dan mengirim fitur berurutan **co_ma, co2_ma** ke StandardScaler dan Isolation Forest jika model valid tersedia. Nilai mentah valid dibandingkan dengan threshold operasional 35 ppm CO dan 1.000 ppm CO₂ sesuai konfigurasi penelitian.
- **Trial SENSOR** menulis **samples.csv**, **manifest.json**, dan **trial_events.csv** per sesi. S1 adalah Normal, S2 Gradual Increase, dan S3 Sudden Increase. Akuisisi mencatat identitas skenario fisik dari CLI.
- **Dashboard dan Telegram** membaca feed SENSOR live. Model yang absen atau ditolak menghasilkan **MODEL UNAVAILABLE** pada tampilan dan **MODEL_UNAVAILABLE** pada field CSV. Pembacaan invalid memberi **SENSOR ERROR**. Saat model belum tersedia, threshold dan kualitas sensor tetap dievaluasi.
- **Analisis offline** memakai label independen serta keputusan tersimpan. Evaluator membedakan kanal IF dan OPERATIONAL. Laporan dapat dibuka secara offline bersama aset lokalnya.

## Entry point

Jalankan dari akar repository dalam virtual environment. Instalasi dan perintah lengkap ada di masing-masing protokol.

| Kebutuhan | Entry point |
| --- | --- |
| Live, baseline, dan trial | python -m src.acquisition_service --help |
| Review/training/verifikasi model | python -m src.offline_training --help |
| Label independen | python -m src.ground_truth label TRIAL_DIR |
| Klasifikasi | python -m src.offline_evaluation TRIAL_DIR --output-dir CLASSIFICATION_DIR |
| Performa | python -m src.performance_evaluation TRIAL_DIR --output-dir PERFORMANCE_DIR |
| Report | python -m src.evaluation_report TRIAL_DIR --classification-dir CLASSIFICATION_DIR --performance-dir PERFORMANCE_DIR --output-dir REPORT_DIR --static png --static svg |
| Dashboard | python -m streamlit run src/dashboard.py |
| Telegram | python -m src.telegram_service --csv data/live_sensor_readings.csv |

**Status penelitian**. Baseline SENSOR, model SENSOR terverifikasi, uji fungsional perangkat, dan trial aktual menunggu langkah berikutnya. Model dan CSV lama disimpan di arsip historis di luar data aktif.
