# Phase 7B — Protokol eksperimen SENSOR

## 1. Rencana dan pilot

Pastikan prosedur fungsional lulus dan model SENSOR beku lulus pemeriksaan loader sebelum pilot yang membutuhkan IF. Gunakan sesi berbeda untuk baseline training, pilot, dan trial final. Tetapkan jumlah pengulangan, durasi, kriteria penghentian, aturan kontrol kondisi, metode referensi dan sinkronisasi jam sebelum trial final. Durasi dan jumlah pengulangan belum ditetapkan pada Phase 7B.

| Skenario fisik | Catatan yang dibutuhkan |
| --- | --- |
| S1 · Normal | Periode normal yang dikonfirmasi secara independen dan kondisi lingkungan |
| S2 · Gradual Increase | Bukti independen onset, periode gradual, gas yang terdampak, dan crossing referensi bila terukur |
| S3 · Sudden Increase | Bukti independen onset, periode peningkatan mendadak, gas yang terdampak, dan crossing referensi bila terukur |

Pada pilot, periksa warm-up pipeline, kesesuaian timestamp serta interval, kualitas frame sensor, dan keterbacaan ledger. Catat penyimpangan dan putuskan kesiapan trial final dengan kriteria yang sudah didokumentasikan. Bekukan konfigurasi dan model sebelum trial final.

## 2. Jalankan trial pada Pi

Pakai jumlah sampel yang telah disetujui, ID trial baru, dan lock yang sama dengan mode live dan baseline. Stop acquisition mode lain sebelum trial. **PENDING HARDWARE VERIFICATION**.

```bash
: "${SENSOR_MODEL:?isi path model SENSOR beku}"
: "${TRIAL_ID:?isi ID trial fisik yang unik}"
: "${SCENARIO_ID:?isi S1, S2, atau S3}"
: "${SAMPLE_COUNT:?isi jumlah sampel yang disetujui}"
python -m src.offline_training verify "$SENSOR_MODEL" || exit 1
python -m src.acquisition_service --mode sensor --model "$SENSOR_MODEL" \
  --trial-id "$TRIAL_ID" --scenario-id "$SCENARIO_ID" --max-samples "$SAMPLE_COUNT" \
  --experiments-dir data/experiments --lock "$HOME/.gas-acquisition.lock" || exit 1
python -m json.tool "data/experiments/$TRIAL_ID/manifest.json"
(cd "data/experiments/$TRIAL_ID" && sha256sum samples.csv manifest.json trial_events.csv > acquisition.sha256)
```

Periksa **source=SENSOR**, **trial_status=COMPLETED**, model/hash yang direncanakan, hitungan sampel, dan prediksi IF sesudah warm-up. Jika manifest menunjukkan **MODEL_UNAVAILABLE**, hasil kanal IF tidak layak digunakan. Arsipkan trial yang gagal bersama alasan dan gunakan ID baru untuk pengulangan. Experiment mode menulis folder trial. Feed monitoring live terpisah.

## 3. Transfer dan isi ledger independen

Pindahkan seluruh folder trial ke tujuan baru dengan SCP, cocokkan daftar hash, lalu buat salinan kerja. Simpan log referensi asli, offset dan ketidakpastian sinkronisasi, serta identitas operator/alat. Gunakan **trial_events.csv** dari akuisisi. Untuk trial lama yang belum mempunyai template, jalankan **python -m src.ground_truth init-events TRIAL_DIR**.

- Isi **trial_id**, **event_id** unik, **event_start_utc**, **event_end_utc**, **affected_gas**, **label_source** dan **notes**. Gunakan ISO 8601 ber-offset dan interval inklusif awal, eksklusif akhir yang tidak saling tumpang tindih.
- Gunakan **MANUAL_NORMAL**, **MANUAL_EVENT**, **MANUAL_AMBIGUOUS**, **REFERENCE_NORMAL**, **REFERENCE_EVENT**, atau **REFERENCE_AMBIGUOUS** sesuai bukti. Gunakan **CO**, **CO2**, **BOTH**, atau **NONE** pada affected_gas. Event anomali harus menunjuk gas tertentu atau keduanya.
- Sisakan kolom indeks event kosong. Isi **reference_crossing_utc** hanya saat alat atau catatan referensi independen mendukung waktu crossing di dalam interval anomali. Bukti ambigu diberi label ambigu; periode tanpa bukti dapat tetap tidak terlabel.
- Tentukan label dari catatan independen sebelum melihat prediksi IF dan status peringatan. Simpan revisi ledger dan alasan setiap koreksi berbukti. Gunakan snapshot ledger yang sama untuk seluruh hasil turunan.

## 4. Evaluasi dan laporan BAB 6

Jalankan di Windows dengan satu daftar salinan kerja SENSOR. Pakai folder output baru. Untuk trial schema 1.1, salinan kerja wajib mempunyai **samples.csv**, **manifest.json**, **trial.integrity.json**, dan ledger yang sudah ditinjau.

```powershell
$Py = '.\\.venv\\Scripts\\python.exe'
$Trials = @((Read-Host 'Path folder trial SENSOR pada salinan kerja'))
foreach ($Trial in $Trials) {
    & $Py -m src.ground_truth label $Trial
    if ($LASTEXITCODE) { throw "Labeling gagal untuk $Trial" }
}
$Output = Join-Path 'data/evaluations' ([guid]::NewGuid().ToString())
$Cls = Join-Path $Output 'classification'
$Perf = Join-Path $Output 'performance'
$Report = Join-Path $Output 'report'
New-Item -ItemType Directory -Path $Output | Out-Null
& $Py -m src.offline_evaluation @Trials --output-dir $Cls
if ($LASTEXITCODE) { throw 'Evaluasi klasifikasi gagal' }
& $Py -m src.performance_evaluation @Trials --output-dir $Perf
if ($LASTEXITCODE) { throw 'Evaluasi performa gagal' }
& $Py -m src.evaluation_report @Trials --classification-dir $Cls --performance-dir $Perf --output-dir $Report --static png --static svg
if ($LASTEXITCODE) { throw 'Pembuatan laporan gagal' }
Invoke-Item (Join-Path $Report 'report.html')
```

Daftar $Trials dapat diperluas dengan path trial aktual yang telah dipilih. Simpan report.html bersama plotly.min.js, figures/ dan tables/. Periksa pesan keterbatasan dan pasangan PNG/SVG sebelum menyalin gambar BAB 6. Folder **tables/** menyediakan tabel CSV dan Markdown untuk klasifikasi/matriks, deteksi dan lead time, komputasi, sampling, dan kualitas data. Catat coverage, denominator, nilai N/A dan identitas model, platform, trial, serta skenario. Kanal IF dan OPERATIONAL mempunyai aturan kelayakan terpisah. Default lead time menggunakan crossing referensi. **--operational-crossing** tersedia untuk analisis operasional terpisah bila protokol mengizinkan.

## 5. Integritas dan provenance Phase 9.B.2

```text
data/
  baselines/     baseline_sensor_00N.csv, .csv.manifest.json, .sha256
  experiments/
    <trial-id>/  samples.csv, manifest.json, trial.integrity.json
                trial_events.csv, labeled_samples.csv, labeled_samples.csv.provenance.json
                trial_events.rev002.csv, labeled_samples.rev002.csv, labeled_samples.rev002.csv.provenance.json
  evaluations/
    <run>/       classification/, performance/, report/
                setiap subfolder memiliki evaluation.provenance.json
```

Berikan `--dataset-role PILOT` atau `--dataset-role TESTING` saat memulai trial yang sudah ditetapkan. Logger menulis manifest 1.1 berstatus `RUNNING`. Setelah CSV ditutup, logger menghitung SHA-256, memperbarui manifest dengan status, timestamp, jumlah sampel dan hash, lalu membuat `trial.integrity.json` yang mengikat CSV dan manifest. `INTERRUPTED` dan `FAILED` menyimpan data untuk audit. Pemadaman paksa dapat menyisakan status `RUNNING` atau tahap finalisasi yang belum memiliki seal. Hanya `COMPLETED` dengan seal yang sesuai dapat dipakai untuk evaluasi terverifikasi. Manifest schema 1.0 tetap dapat dibaca dengan status `LEGACY_UNVERIFIED` dan metrik eksploratif.

Isi ledger revisi pertama dari observasi atau instrumen referensi independen. Setelah `label` membuat provenance, pertahankan byte ledger, label, sampel, dan manifest. Untuk koreksi, salin ledger sebelumnya ke `trial_events.rev002.csv`, edit salinan itu, lalu jalankan `python -m src.ground_truth label <trial-dir> --revision 2 --revision-note "Bukti dan alasan koreksi"`. Sidecar mengikat hash revisi sebelumnya dan file input. Gunakan nomor berikutnya untuk setiap koreksi. Sampel tanpa label independen tetap dikecualikan dari denominator.

Untuk reproduksi, jalankan kedua evaluator dengan daftar trial dan `--label-revision` yang sama. Segel output masing-masing menyimpan hash input, konfigurasi, versi, waktu UTC, dan SHA-256 setiap file hasil. Pembuatan laporan memeriksa kedua segel, mencocokkan revisi dan hash input, lalu merekam hash kedua segel upstream. Untuk memeriksa hasil arsip, jalankan `python -m src.provenance classification <classification-dir>`, `python -m src.provenance performance <performance-dir>` dan `python -m src.provenance report <report-dir>`. Pertahankan salinan segel dalam arsip tepercaya. SHA-256 mendeteksi perubahan terhadap checksum tepercaya dan tidak menyediakan tanda tangan digital.

BAB 5 mencatat pemisahan dataset, versi policy, prosedur finalisasi, dan sumber ground truth. BAB 6 mencantumkan ID trial, revisi ledger, hash manifest evaluasi, konfigurasi kelompok, denominator, dan coverage. Gunakan hanya metrik berstatus `classification_valid=True` untuk kesimpulan validasi.

## 6. Latensi deteksi dan cakupan event Phase 9.B.3

Latensi deteksi dalam detik adalah `decision_timestamp` pertama yang memenuhi syarat dikurangi waktu onset independen dari ledger. Timestamp pengukuran dan keputusan harus berada dalam interval `[onset, end)`. Timestamp keputusan harus memuat offset UTC eksplisit dan berada pada atau sesudah waktu pengukuran. Keputusan dengan timestamp hilang, invalid, atau di luar interval dicatat terpisah. Sinkronisasi jam referensi dan akuisisi tetap perlu dibuktikan melalui catatan eksperimen. `decision_timestamp` saat ini dicatat pipeline ketika evaluasi status siklus selesai.

Untuk IF, sampel layak jika sensor valid, fitur siap, model tersedia, kelas IF asli tersedia, dan sampel memenuhi proses pelabelan. Kanal operasional menggunakan sampel sensor valid dengan status keselamatan yang dikenali. Deteksi operasional dihitung dari `EARLY WARNING` atau `THRESHOLD ALERT`. Kanal tersebut tetap dapat dinilai saat IF tidak tersedia.

Mulai dari onset, bagi durasi event menjadi slot sebesar sampling interval pada manifest. Slot terakhir dihitung walaupun parsial. Sebuah slot terisi jika memiliki setidaknya satu keputusan layak dengan timestamp valid dalam interval. Gunakan timestamp pengukuran untuk menentukan slot. Cakupan ialah jumlah slot terisi dibagi jumlah slot yang diharapkan. Keputusan berkelompok dalam satu slot hanya mengisi satu slot. Untuk menyatakan `MISSED`, gunakan cakupan minimal **80%** dan minimal **dua slot terisi**. Aturan ini ditetapkan sebelum final testing. Bukti positif yang valid sudah cukup untuk `DETECTED`, dan cakupannya tetap dilaporkan.

| Status | Interpretasi |
|---|---|
| `DETECTED` | Ada keputusan positif yang sah dalam interval event independen. |
| `MISSED` | Cakupan memenuhi kedua batas dan seluruh keputusan layak dalam event tidak mendeteksi. |
| `MODEL_UNAVAILABLE` | Kanal IF tidak memiliki model tersedia pada siklus teramati, atau manifest menunjukkan model tidak siap dan event tidak memiliki sampel. |
| `INSUFFICIENT_DATA` | Bukti keputusan yang layak terlalu sedikit untuk menyatakan event terlewat. Warm-up, sensor invalid, prediksi hilang, dan waktu keputusan invalid dapat mengurangi cakupan. |
| `INVALID_GROUND_TRUTH` | Interval independen ditandai ambigu. Ledger hilang atau rusak dicatat di tingkat trial karena event tidak dapat ditetapkan secara andal. |

Baris per event mencatat cakupan dan jumlah siklus dengan dan tanpa model. `MIXED` menunjukkan kedua kondisi muncul dalam satu event. Ringkasan per trial, skenario, dan kelompok menghitung `DETECTED + MISSED` sebagai denominator untuk tingkat deteksi dan tingkat event terlewat. Denominator nol menghasilkan N/A. Statistik latensi hanya menggunakan event `DETECTED`. Cakupan gabungan membagi total slot terisi dengan total slot yang diharapkan dari interval anomali independen.

Lead time peringatan dini dihitung sebagai waktu crossing dikurangi waktu `EARLY WARNING` pertama yang valid dan benar-benar mendahuluinya. Crossing independen dan crossing nilai mentah sistem dilaporkan dengan basis berbeda. Referensi crossing yang hilang, crossing operasional yang tidak teramati, peringatan yang tidak muncul, dan data waktu yang kurang mempunyai status tersendiri. Peringatan pada atau setelah crossing tidak menghasilkan lead time sukses.

Gunakan performance schema **1.1** dengan evaluator performa dan laporan **1.2**. Segel output mencatat aturan cakupan serta mempertahankan hash input Phase 9.B.2. Arsip evaluasi lama tetap disimpan. Untuk memakai aturan terkoreksi, jalankan evaluator dari input terverifikasi ke folder output baru. Pada BAB 5, catat aturan slot, cakupan, sinkronisasi dan kriteria penilaian. Pada BAB 6, laporkan denominator, cakupan, status event, dan statistik IF dan operasional pada kanal masing-masing.

## 7. Visualisasi offline Phase 9.B.4

Laporan eksperimen versi **1.3** membaca keluaran evaluator klasifikasi **1.1** dan performa **1.2** (schema **1.1**). Jalankan perintah bagian 4 dengan `--gap-seconds 3 --static png --static svg` untuk memakai pengaturan BAB 6. Variasi ambang visual dicatat pada provenance laporan. Untuk baseline asli, jalankan perintah berikut dengan folder tujuan baru.

```powershell
python -m src.baseline_visualization --registry dataset-registry.phase9b.json --output-dir data/reports/baseline-bab6 --static png --static svg
python -m src.provenance baseline-report data/reports/baseline-bab6
```

| Figur | Interpretasi untuk BAB 6 |
|---|---|
| Konsentrasi CO dan CO₂ | Figur terpisah dengan sumbu ppm masing-masing, nilai mentah, dan MA5. Baseline menghitung ulang MA5 Policy B secara terpisah per sesi. |
| Linimasa percobaan | Skor `decision_function`, ground truth, prediksi IF, status keselamatan, kualitas sensor, model, kesiapan fitur, serta penanda waktu event. Pita jingga menunjukkan interval anomali independen. Penanda membedakan onset, keputusan IF, keputusan operasional, peringatan dini, dan basis crossing. |
| Matriks konfusi dan metrik klasifikasi | Tinjau cakupan dan denominator bersama akurasi, presisi, recall, F1, dan false alarm rate. Matriks HTML dapat dipilih per grup dan scope. Ekspor statis memisahkan setiap matriks. |
| Performa temporal | Lihat latensi `DETECTED`, lead time per basis crossing, denominator layak dan status event lain, termasuk `MISSED`, `MODEL_UNAVAILABLE`, `INSUFFICIENT_DATA`, dan `INVALID_GROUND_TRUTH`. |
| Waktu komputasi | Distribusi per tahap dan hubungan durasi dengan panjang riwayat atau jumlah fitur siap untuk tiap kelompok kompatibel. |
| Sampling dan kualitas data | Interval, jitter, durasi akuisisi, serta cakupan sensor, fitur, dan keputusan. Baseline juga menampilkan jumlah siklus menurut status frame CO. |

Sumbu waktu memakai timestamp UTC tercatat. Garis terputus saat selisih dua pengukuran berturut-turut melebihi 3 detik secara default. Audit menyimpan jumlah, durasi total, durasi maksimum, dan batas UTC setiap jeda. Celah visual tidak menginterpolasi data dan tidak mengubah kelayakan event. Data yang valid pada satu kanal gas tetap terlihat jika kanal lainnya invalid. MA5, prediksi, dan skor mengikuti validitas fiturnya. Siklus CO `REUSED` yang valid tetap dapat tampil. Setiap trial dan sesi mempunyai garis tersendiri.

Pada panel IF, skor **≥ 0** termasuk wilayah normal dan skor **< 0** termasuk wilayah anomali. Skor yang tidak tersedia tetap kosong. Saat model tidak tersedia, jalur status menampilkan `MODEL_UNAVAILABLE` dan panel skor menampilkan N/A. Skor adalah nilai fungsi keputusan Isolation Forest dalam skala model. Tingkat yang denominatornya nol ditampilkan sebagai N/A.

Buka HTML bersama `plotly.min.js` untuk interaksi offline. Untuk BAB 6 gunakan PNG lebar **2.800 px** atau SVG vektor dengan latar putih. Simpan ketujuh tabel CSV dan Markdown bersama figur, terutama tabel kualitas data dan latensi yang memuat cakupan serta denominator. Ekspor statis memerlukan Kaleido dan Chrome yang tersedia lokal. Periksa inventaris SHA-256 untuk memastikan semua ekspor yang diharapkan terbuat.

## 8. Instrumentasi deadline Phase 9.B.5

Sebelum instrumentasi, `run()` menetapkan rilis pertama dengan `time.monotonic()` setelah sensor dibuka. Setiap siklus membaca sensor, menjalankan pipeline, dan menulis sampel. Loop memajukan `next_tick` satu periode dan tidur selama `max(0, next_tick - time.monotonic())`. Jika satu siklus melewati satu atau beberapa periode, loop memakai tidur nol untuk mengejar rilis terdahulu sesuai urutan. Jadwal tersebut tetap berlaku. Metrik historis `observed_overrun` berasal dari selisih antarsiklus, sehingga hanya menyatakan interval aktual yang melebihi target.

```mermaid
flowchart LR
    R["Rilis terjadwal next_tick"] --> S["Awal aktual"]
    S --> A["Akuisisi sensor selesai"]
    A --> P["Pipeline selesai"]
    P --> F["samples.csv ditulis dan di-flush — siklus selesai"]
    F --> L["Append dan flush cycle_timing.csv"]
    L --> I["Tidur atau langsung mengejar jadwal"]
    R -. "Rilis + periode" .-> D["Deadline"]
    F -. "Bandingkan waktu selesai dengan deadline" .-> D
```

Rilis jadwal yang sudah ada diubah ke nanodetik dengan pembulatan. Pembacaan aktual memakai `time.monotonic_ns()`, yaitu clock monotonic yang sama dengan scheduler. Akuisisi mencakup pemanggilan pembaca sensor dan pembentukan pembacaan. Waktu siklus mencakup akuisisi, pipeline, dan penulisan serta flush baris utama. Batas selesai memakai flush Python, tanpa jaminan persistensi `fsync`. Penulisan dan flush ledger timing, waktu idle, pembukaan serta penutupan sensor, dan finalisasi hash berada di luar batas siklus. Overhead ledger bisa memengaruhi waktu mulai siklus berikutnya. `processing_total_ms` tetap mencakup pemrosesan di dalam pipeline saja.

| Metrik | Definisi |
|---|---|
| Deadline | Rilis jadwal + periode terkonfigurasi. Selesai tepat pada deadline dihitung terpenuhi. |
| Cycle execution time | Waktu selesai siklus dikurangi waktu mulai aktual. |
| Schedule start delay | Waktu mulai aktual dikurangi rilis jadwal, bertanda. |
| Acquisition time | Waktu akuisisi selesai dikurangi waktu mulai aktual. |
| Deadline lateness | Maksimum dari nol dan selisih waktu selesai dengan deadline. Laporkan distribusi semua siklus layak dan khusus siklus yang miss. |
| Deadline miss rate | Jumlah siklus yang selesai setelah deadline dibagi jumlah siklus dengan pengukuran timing lengkap. CSV/JSON menyimpan proporsi dan grafik memakai persen. |
| Sampling jitter | Interval aktual antarawal akuisisi sensor dikurangi periode terkonfigurasi. |
| Skipped sampling slots | Rilis yang dilewati berdasarkan lompatan indeks slot, dengan pasangan baris ledger yang bersebelahan. Jika baris ledger hilang, lompatan terkait tidak diklaim sebagai slot dilewati. |

Slot tertunda saat mulai (`backlog_slots_at_start`) menghitung jumlah periode penuh yang telah berlalu sejak rilis siklus. Scheduler catch-up dapat memiliki backlog dan beberapa miss berturut-turut dengan nol slot dilewati. `slot_audit_observations` mencatat banyaknya transisi slot yang dapat diaudit. Skipped slots selalu dilaporkan terpisah dari denominator miss. Nilai timing yang tidak tersedia tetap kosong dan rate berdenominator nol tampil sebagai N/A. Startup error yang menghasilkan baris diagnostik dan trial terinterupsi disimpan untuk audit, dengan syarat finalisasi Phase 9.B.2 tetap berlaku sebelum evaluasi.

Eksperimen schema **1.2** menyimpan `cycle_timing.csv` schema **1.0** dengan kunci `trial_id` dan `sample_index`. SHA-256 ledger dihitung setelah ditutup dan diikat ke manifest dan `trial.integrity.json` schema **1.1**. Evaluator performa **1.3** menghasilkan schema **1.2**, termasuk `deadline_cycles.csv` dan ringkasan trial/skenario/grup pada `sampling_performance.csv`. Laporan **1.4** menampilkan tabel sampling dan figur deadline dengan gap handling yang sama. Trial schema 1.0 dan 1.1 tanpa pengukuran langsung tetap dapat dibaca dengan status deadline `LEGACY_UNAVAILABLE`. Buat output evaluator baru untuk laporan versi ini dan simpan keluaran terdahulu sebagai arsip.

Pada BAB 5, cantumkan clock, periode, batas pengukuran, prosedur catch-up dan denominator. Pada BAB 6, tampilkan waktu eksekusi terhadap periode, distribusi lateness dan start delay, deadline miss per skenario, skipped slots, dan timing coverage. Letakkan hasil ini terpisah dari jitter, komputasi pipeline, dan latensi deteksi. Pengujian clock terkontrol membuktikan aturan pengukuran. Pengukuran performa Raspberry Pi memerlukan trial SENSOR yang dilaksanakan pada perangkat target.

## 9. Audit notifikasi Telegram Phase 9.B.6

Sebelum instrumentasi, Telegram memanggil `getUpdates` dengan long polling, offset rangkaian update, serta filter pesan dan callback. Perintah memakai allowlist chat dan dijawab sebelum pemeriksaan notifikasi otomatis. Setelah polling, Telegram membaca baris terbaru dari feed SENSOR yang dipakai dashboard. Feed baseline berbentuk tampilan monitoring dan feed LIVE biasa tidak membawa identitas trial serta keputusan yang dapat diverifikasi. `samples.csv` eksperimen menyimpan `trial_id`, `scenario_id`, `sample_index`, dan `decision_timestamp` setelah pipeline mengevaluasi status.

Baris pertama menginisialisasi keadaan tanpa replay. Baris dengan kunci timestamp dan sample ID yang sama disaring. Feed kedaluwarsa tidak memicu notifikasi. Transisi anomali IF dan peringatan keselamatan dievaluasi sendiri. Eskalasi bahaya melewati cooldown. Recovery memakai transisi kembali normal. Galat sensor menunggu grace period dan menilai baris baru. Default cooldown dan grace period masing-masing 60 detik. Bot API memakai POST, timeout, dan retry dengan backoff yang sudah ada. Retry transport setelah timeout dapat menimbulkan lebih dari satu pesan jika Telegram sebenarnya telah menerima permintaan pertama. Audit mempertahankan kebijakan tersebut. Konfigurasi systemd pada perangkat target berada di luar verifikasi lokal ini.

```mermaid
flowchart LR
    D["Keputusan acquisition UTC"] --> O["Telegram mengamati feed UTC"]
    O --> E["Evaluasi trigger, cooldown, dan dedup"]
    E --> S["Mulai permintaan Bot API: UTC dan monotonic"]
    S --> R["Respons HTTP/API lengkap: UTC dan monotonic"]
    S -. "Bukti independen" .-> M["Penerimaan perangkat UTC"]
```

Untuk trial SENSOR yang sudah disetujui, pakai satu penulis audit dan feed eksplisit dari `data/experiments/<trial-id>/samples.csv`. Jika bot operasional sedang mem-poll token yang sama, jadwalkan hanya satu proses Telegram untuk pengujian. Pertahankan kredensial melalui environment yang sudah dikonfigurasi. Verifikasi sinkronisasi jam acquisition, proses Telegram, dan perangkat referensi sebelum mencatat status `SYNCHRONIZED`. Status default `UNKNOWN` menghasilkan N/A untuk durasi lintas proses. Penggunaan `--notification-audit-dir` dengan feed biasa memungkinkan audit fungsional berstatus `CORRELATION_UNAVAILABLE`.

```powershell
python -m src.telegram_service --audit-trial data/experiments/<trial-id> --clock-sync SYNCHRONIZED
# Setelah loop Telegram dihentikan dengan SIGINT/SIGTERM dan trial COMPLETED:
python -m src.telegram_audit finalize data/experiments/<trial-id>
# Langkah opsional setelah pengukuran independen:
python -m src.telegram_audit import-receipts data/experiments/<trial-id> receipt_evidence.csv
python -m src.telegram_evaluation data/experiments/<trial-id> --output-dir data/evaluations/<run>/telegram
```

Hentikan proses dengan memberi kesempatan polling dan semua request aktif pada iterasi terakhir selesai. Writer menutup dan meng-hash `notifications.csv` sebelum menulis `writer.closed.json`. Finalisasi memakai lock yang sama, memeriksa bahwa trial sudah disegel dan berstatus `COMPLETED`, lalu memeriksa identitas, urutan percobaan, status aktual sampel, timestamp keputusan, hash model/policy, dan hash ledger. `notification.provenance.json` schema **1.0** dibuat terpisah. Writer yang mati paksa sebelum menulis penanda penutupan hanya dapat diaudit sebagai arsip belum final. Manifest trial yang sudah disegel tidak ditulis ulang.

Ledger append-only memiliki baris `OPPORTUNITY` dan `ATTEMPT`. Kedua jenis baris memakai `notification_id` yang sama. Setiap pengiriman ke tujuan mendapat `dispatch_id` acak terpisah, dengan nomor percobaan yang bertambah saat retry. Baris perintah dan callback memakai kanal `COMMAND` dan terpisah dari kanal `AUTOMATIC`. Ledger mencatat status transisi, korelasi sampel, keputusan, observasi, kelayakan, awal permintaan, respons, kategori error tetap, dan ID pesan yang dikembalikan API. Identitas yang tidak dapat dibuktikan dikosongkan. Token, chat ID, isi pesan, URL API, dan respons mentah tidak dimasukkan.

| Hasil | Interpretasi |
|---|---|
| `ELIGIBLE` | Transisi lolos aturan notifikasi. Kesempatan ini bisa menghasilkan beberapa dispatch. |
| `SUPPRESSED_COOLDOWN` / `SUPPRESSED_DUPLICATE` | Transisi dibatasi cooldown atau polling membaca baris yang sama lagi. Keduanya terpisah dari percobaan API. |
| `NOT_ELIGIBLE` / `CORRELATION_UNAVAILABLE` | Observasi tidak memenuhi syarat, atau trial/sampel tidak dapat dibuktikan. Kedua status dicatat pada kolom yang berbeda. |
| `API_ACCEPTED` / `API_FAILED` / `API_TIMEOUT` | API menerima permintaan, API/transport gagal, atau respons tidak diketahui saat timeout. Penerimaan membutuhkan `ok=true` dan ID pesan yang valid untuk pengiriman. |
| `DELIVERY_UNCONFIRMED` | Status penerimaan perangkat dalam audit asli. Bukti independen yang lolos verifikasi ditandai `DEVICE_RECEIPT_VERIFIED` pada keluaran evaluator saja. |

Delay observasi dihitung dari waktu observasi dikurangi keputusan. Delay dispatch memakai waktu mulai request dikurangi keputusan. Waktu respons API memakai clock monotonic proses Telegram dari awal request hingga body respons lengkap atau hingga status HTTP error diterima. Timeout dan gangguan jaringan tanpa respons menghasilkan N/A untuk waktu respons. Latensi API memakai UTC respons dikurangi UTC keputusan. Latensi end-to-end memakai waktu penerimaan perangkat independen dikurangi keputusan. Urutan UTC yang tidak konsisten atau sinkronisasi tidak terverifikasi menghasilkan N/A untuk durasi terkait. Pengukuran Telegram berlangsung di proses terpisah dan berada di luar `processing_total_ms` serta latensi deteksi IF.

Untuk pengukuran perangkat, amati kemunculan notifikasi pada smartphone dengan pengamat, video referensi, atau log perangkat independen. Catat waktu UTC dan ketidakpastian timestamp dalam milidetik. Simpan bukti privat di luar repo dan gunakan ID bukti opak, misalnya `VID-01`. Header CSV berisi `notification_id,dispatch_id,telegram_message_id,receipt_timestamp_utc,measurement_method,clock_sync_status,timestamp_uncertainty_ms,evidence_reference,notes`. Metode yang diterima ialah `MANUAL_OBSERVER`, `INDEPENDENT_DEVICE_LOG`, atau `INDEPENDENT_VIDEO`. Kolom catatan dapat kosong atau memakai kode `CLOCK_OBSERVATION`. Gunakan hanya identitas pesan yang dapat dicocokkan secara independen. Jika beberapa penerimaan tidak dapat dibedakan, biarkan tanpa bukti terverifikasi. Import membuat salinan yang tidak dapat ditimpa dan hash tersendiri yang terikat ke segel notifikasi.

Tingkat penerimaan API memakai percobaan diterima dibagi seluruh percobaan API. Cakupan timing memakai percobaan dengan durasi valid dibagi seluruh percobaan. Cakupan penerimaan perangkat memakai bukti perangkat yang terverifikasi dibagi dispatch otomatis yang diterima API. Denominator nol menghasilkan N/A. Kesempatan otomatis menghitung transisi yang eligible atau tertahan cooldown, dengan polling duplikat dicatat terpisah. Hitungan notifikasi unik berdasarkan ID notifikasi, sedangkan metrik permintaan berdasarkan percobaan. Channel perintah dilaporkan terpisah tanpa atribusi sensor. Hasil per skenario dan gabungan dipisahkan per model dan konfigurasi kompatibel.

Untuk pengujian fungsional, verifikasi autorisasi chat, trigger/cooldown, eskalasi, recovery, grace period, respons penolakan, timeout, dan deduplikasi menggunakan respons API mock terlebih dahulu. Untuk pengujian latensi pada perangkat target yang sudah disetujui, gunakan jam sinkron, satu bot, identitas trial eksplisit, lalu arsipkan ledger dan bukti perangkat sebelum menyusun metrik. Tambahkan `--telegram-dir data/evaluations/<run>/telegram` saat menjalankan `src.evaluation_report` untuk memperoleh lampiran CSV/Markdown, HTML, PNG 2.800 px, dan SVG. Tujuh tabel BAB 6 tetap tersedia. BAB 4 menjelaskan arsitektur polling dan traceability, BAB 5 metode clock, evidence, dan denominator, serta BAB 6 menyajikan hasil API dan perangkat secara terpisah.
