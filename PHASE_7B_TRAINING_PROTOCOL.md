# Phase 7B — Protokol baseline dan training SENSOR

**Status**. Baseline resmi 001–003 telah dikumpulkan. Baseline 004–005 dan model penelitian menunggu tahap yang disetujui. Training di Windows memakai salinan baseline yang telah diverifikasi.

## 1. Kumpulkan baseline kondisi normal

Beri setiap sesi fisik ID unik. Catat operator, identitas perangkat, lingkungan, kondisi normal yang disetujui, konfigurasi software, dan sinkronisasi waktu. Selesaikan warm-up sebelum merekam. Gunakan lock yang sama dengan acquisition lain dan path output baru.

```bash
: "${BASELINE_SESSION:?isi ID sesi fisik}"
: "${BASELINE_SECONDS:?isi durasi yang disetujui}"
: "${BASELINE_NOTES:?isi catatan kondisi normal dan identitas perangkat}"
python -m src.acquisition_service --mode collect-baseline \
  --session-id "$BASELINE_SESSION" --duration "$BASELINE_SECONDS" \
  --baseline-notes "$BASELINE_NOTES" --output "data/baselines/$BASELINE_SESSION.csv" \
  --lock "$HOME/.gas-acquisition.lock"
```

Simpan CSV dan sidecar **nama.csv.manifest.json** bersama catatan asli. Sidecar mencatat periode akuisisi, peran baseline training, SHA-256, jumlah baris, platform, dan Git bila tersedia. Pindahkan kedua file utuh dan cocokkan SHA-256 CSV terhadap sidecar. Status **INTERRUPTED** dan **FAILED** dipertahankan untuk audit. Training mensyaratkan **COMPLETED**.

## 2. Bekukan rencana pembagian sesi

Gunakan `training-plan.phase9b.json` dengan schema **1.1**. Baseline 001–004 masuk training dan baseline 005 disimpan untuk validasi normal independen. Daftarkan ID pilot pada **pilot_session_ids** dan ID trial final pada **testing_session_ids**. Ketiga peran holdout harus terpisah. Jika file holdout sudah ada, daftarkan **session_id** dan **sha256** asli pada **testing_datasets**. Path baseline relatif terhadap plan atau absolut. Simpan bukti pemisahan fisik serta hash dan tetapkan aturan sebelum melihat metrik.

```powershell
$Py = '.\\.venv\\Scripts\\python.exe'
& $Py -m src.offline_training review training-plan.phase9b.json
```

Review membaca byte CSV yang sama dengan perhitungan hash. Kebijakan `sensor-co-fresh-reused-v1` menerima pasangan sensor valid dengan frame CO FRESH atau REUSED berusia maksimal 1,5 detik. Frame kedaluwarsa, usia hilang atau melewati batas, error checksum/CRC, dan pembacaan invalid dikeluarkan. Frame REUSED mewakili siklus akuisisi lain dengan ID frame CO yang sama. MA5 dan warm-up fitur dihitung per sesi sebelum fitur yang siap digabung. Review menolak benturan ID/hash holdout dan data dengan provenance rusak.

Jalankan `python -m src.dataset_registry dataset-registry.phase9b.json` untuk mencocokkan CSV, manifest asli, dan berkas checksum. Registry juga memverifikasi sumber per baris, urutan identitas, jumlah kolom, serta overlap periode dan duplikasi hash. Baseline 001–003 terverifikasi sebagai `TRAINING`. Baseline 004 berstatus `PENDING` sebagai `TRAINING`, baseline 005 `PENDING` sebagai `VALIDATION`, dan kelompok `PILOT` serta `TESTING` masih menunggu ID trial. Catat ID yang dibekukan sebelum pengambilan, lalu daftarkan hash dan status `VERIFIED` setelah arsip selesai diverifikasi. Rencana resmi mengikat SHA-256 registry dan hanya mengizinkan dataset training yang sudah terverifikasi masuk ke matriks fit. Simpan riwayat perubahan registry sebagai bukti metodologi BAB 5.

Untuk membandingkan kebijakan lama dan baru atau memeriksa paritas tanpa fitting, jalankan `python -m src.baseline_policy_review` diikuti path CSV baseline asli. Simpan manifest `.csv.manifest.json` di samping masing-masing CSV. Review melaporkan hash sebelum dan sesudah, statistik gas/MA, interval model, dan paritas per baris.

## 3. Training, verifikasi, dan pembekuan model

Setelah baseline dan plan disetujui, gunakan working tree Git yang dapat ditelusuri dan tujuan file baru. Simpan snapshot kode yang dipakai jika status Git dirty. StandardScaler dan Isolation Forest hanya di-fit pada fitur siap dari sesi training. ID dan hash dataset uji digunakan sebagai pemeriksaan provenance, dan data uji tidak dibaca sebagai matriks fit.

```powershell
$Py = '.\\.venv\\Scripts\\python.exe'
$ModelId = Read-Host 'ID model SENSOR yang disetujui'
$Model = Join-Path 'data/models' "$ModelId.joblib"
& $Py -m src.offline_training train training-plan.phase9b.json --model $Model --model-id $ModelId --approve
if ($LASTEXITCODE) { throw 'Training gagal' }
& $Py -m src.offline_training verify $Model
if ($LASTEXITCODE) { throw 'Verifikasi model gagal' }
Get-FileHash -Algorithm SHA256 $Model, "$Model.manifest.json", 'training-plan.phase9b.json'
```

Bekukan kedua file **.joblib** dan **.joblib.manifest.json** untuk seluruh sesi evaluasi yang dibandingkan. Loader memeriksa provenance SENSOR, hash sebelum deserialisasi, versi dependensi, schema **4.0**, ID kebijakan frame CO, batas usia, urutan fitur, MA5, scaler/IF, dan metadata tertanam. Pakai artefak Joblib dari sumber tepercaya dan ulangi verifikasi pada environment target setelah deployment disetujui.
