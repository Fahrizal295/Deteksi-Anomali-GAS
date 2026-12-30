# Phase 7B — Pengujian fungsional dan persiapan Pi

## Verifikasi Windows

Gunakan Python 3.13.3 dan [snapshot paket Windows](requirements-windows-phase7a.txt) untuk mereproduksi environment uji. Kaleido dan Chrome diperlukan untuk PNG/SVG. Set **BROWSER_PATH** ke executable Chrome/Chromium yang sesuai bila tidak ditemukan otomatis.

```powershell
$Py = (Resolve-Path '.\\.venv\\Scripts\\python.exe').Path
& $Py -m pip check
$Run = Join-Path $env:TEMP ('gas-tests-' + [guid]::NewGuid())
New-Item -ItemType Directory -Path $Run | Out-Null
Copy-Item -Recurse -Path src,tests -Destination $Run
Push-Location $Run
try {
    $env:PYTHONDONTWRITEBYTECODE = '1'
    & $Py -m pytest -q -p no:cacheprovider -rs --basetemp (Join-Path $Run 'pytest')
    if ($LASTEXITCODE) { throw 'Regresi gagal' }
} finally {
    Pop-Location
}
```

## Persiapan deployment

**PENDING HARDWARE VERIFICATION**. Setelah akses Pi disetujui, hentikan acquisition lama dan cadangkan direktori data, model, log dan .env ke lokasi privat. Buat serta verifikasi daftar SHA-256 sebelum mengekstrak rilis baru. Dari Windows, arsipkan **src/**, **tests/**, **requirements.txt**, **.env.example**, dan dokumentasi dari working tree agar modul yang masih untracked ikut terbawa. Transfer arsip melalui SCP, bandingkan SHA-256, dan ekstrak ke direktori rilis baru. Simpan hasil git rev-parse HEAD, status dirty, dan hash arsip pada catatan sesi. Transfer dataset dan model SENSOR melalui paket terpisah yang terverifikasi.

Di Pi pilih OS, arsitektur, dan interpreter yang mendukung wheel target. Untuk pengumpulan baseline sebelum model tersedia, kandidat berikut memakai versi numerik/ML dari pemeriksaan Windows. Verifikasi ketersediaan wheel ARM64 dan kompatibilitas OS. Setelah model beku tersedia, samakan versi numerik/ML dengan manifest model dalam venv target dan jalankan verify sebelum pilot IF. Pakai Plotly dan Streamlit pada Pi bila dashboard dijalankan di sana. Jalankan ekspor statis dan pytest dari environment terisolasi di laptop.

```bash
uname -m
python3 -VV
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --only-binary=:all: numpy==2.5.4 pandas==3.1.0 scipy==1.18.1 \
  scikit-learn==1.9.1 joblib==1.6.0 threadpoolctl==3.7.0 python-dateutil==3.0.0 \
  pyserial==3.5 smbus2==0.6.1 tzdata==2026.5
# Opsional untuk dashboard pada Pi, dengan pin numerik/ML yang sama.
python -m pip install streamlit==1.66.1 plotly==7.1.0
python -m pip check
python -m pip freeze
```

Set **SENSOR_MODEL** ke path model yang sudah dibekukan setelah transfer model dan sidecar. Cocokkan SHA-256 keduanya terhadap catatan training, lalu jalankan **python -m src.offline_training verify "$SENSOR_MODEL"** pada Pi.

## Matriks penerimaan pada perangkat

| Pemeriksaan | Langkah dan bukti yang diharapkan | Status |
| --- | --- | --- |
| ZE07-CO | Periksa UART hardware, serial console, izin user, resolusi **/dev/serial0**, 9600 baud dan mode active upload. Catat nomor frame, umur, serta fresh/reused/expired setelah warm-up. | PENDING HARDWARE VERIFICATION |
| STCC4 | Periksa **/dev/i2c-1**, bus 1, alamat **0x64**, CRC, dan status raw; gunakan diagnostik saat akuisisi utama berhenti. | PENDING HARDWARE VERIFICATION |
| Recovery sensor | Uji transisi unavailable dan pemulihan melalui prosedur perangkat yang disetujui. Verifikasi keputusan **SENSOR ERROR**, nilai yang gagal kosong atau ditandai invalid, pemulihan status akuisisi, serta absennya prediksi IF pada baris invalid. | PENDING HARDWARE VERIFICATION |
| Feed dan penyimpanan | Cek schema, newline, pertambahan baris, kualitas frame, timestamp UTC, serta satu pemegang lock. Verifikasi baseline menulis sidecar dan trial menulis tiga file. Cocokkan hash setelah transfer. | PENDING HARDWARE VERIFICATION |
| Dashboard | Cek feed SENSOR, LIVE/STALE/OFFLINE, **SENSOR ERROR**, label **MODEL UNAVAILABLE**, chart, ekspor CSV, dan kontrol Start/Pause/Reset untuk sesi live. | PENDING HARDWARE VERIFICATION |
| Telegram | Setelah penerima dan koneksi disetujui, cek /status, /co, /co2, /anomaly, /history, inline refresh, allowlist, warning, threshold alert, sensor error setelah grace period, dan recovery. Catat latency Bot API terpisah dari latency keputusan lokal. | PENDING HARDWARE VERIFICATION |
| Penjadwalan dan waktu | Periksa clock sync sebelum/sesudah sesi, sampling interval, jitter, observed overrun, dan waktu komputasi pada Pi. | PENDING HARDWARE VERIFICATION |

```bash
ls -l /dev/serial0 /dev/i2c-1
id -nG
timedatectl status
i2cdetect -y 1
python tests/hardware/diagnose_stcc4.py --help
```

## Monitoring live

Gunakan terminal terpisah dari akar rilis dengan venv aktif. Sesi live dan trial berbagi lock perangkat. Saat baseline atau trial aktif, hentikan acquisition live dan perlakukan feed lama sebagai stale.

```bash
python -m src.acquisition_service --mode sensor --model "$SENSOR_MODEL" \
  --output data/live_sensor_readings.csv --lock "$HOME/.gas-acquisition.lock"
```

```bash
GAS_DATA_FILE=data/live_sensor_readings.csv python -m streamlit run src/dashboard.py \
  --server.address 127.0.0.1 --server.port 8501
```

Untuk Telegram, isi token dan chat ID di **.env** privat dari **.env.example**, setelah pengguna mengotorisasi uji nyata. Simpan izin 600. Pantau status sensor, model dan freshness secara terpisah. Notifier mengambil baris terbaru di antara polling, sehingga transisi pendek perlu diamati secara khusus pada uji alat.

```bash
umask 077
[ -e .env ] || cp .env.example .env
chmod 600 .env
# Isi kredensial sebelum langkah berikut.
set -a
. ./.env
set +a
python -m src.telegram_service --csv data/live_sensor_readings.csv
```
