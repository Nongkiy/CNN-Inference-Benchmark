# Caption dan sumber data figur

Setiap nama di bawah memiliki SVG, PNG, dan CSV dengan nama dasar yang sama di `review_final/`. Kolom CSV `panel,series,x,y` menyimpan koordinat ilmiah untuk membuat ulang grafik yang dapat diedit. Sumber M8.1 adalah `analysis/m8_1/final/` dan sumber M8.2 adalah `analysis/m8_2/review_final/`.

| Nama dasar figur | Caption dan pemetaan |
|---|---|
| cpu_latency_threads | Mean latensi batch CPU dalam ms pada 1/2/4/6/8/12 thread. Titik adalah tiga mean blok dari `per_run_statistics.csv` M8.1 dan garis adalah mean antarrun dari `per_configuration_summary.csv` M8.1. |
| cpu_gpu_throughput | Gambar per detik pada CPU 1/2/4/6/8/12 thread dan GPU E/W/T. CSV memakai indeks 1–9 sesuai urutan itu. Titik blok berasal dari `per_run_statistics.csv`, simbol hitam pooled dari `per_configuration_summary.csv`. Throughput memakai durasi forward terukur sesuai batas tiap mode. |
| cpu_speedup_ideal | Speedup CPU dengan baseline satu thread pada batch dan blok yang sama. Titik blok dan garis geometric mean dari `cpu_scaling_summary.csv` M8.2. Garis putus-putus menunjukkan ideal S=p. |
| cpu_thread_efficiency | Efisiensi thread terkonfigurasi 100×S/p dalam persen. Titik blok dan garis geometric mean dari `cpu_scaling_summary.csv`. Ideal 100% ditandai garis putus-putus. |
| gpu_wall_speedup | Rasio mean CPU dengan 1/2/4/6/8/12 thread terhadap mean GPU W pada batch dan blok yang sama. Titik blok dan garis geometric mean dari `gpu_speedup_summary.csv`. CPU satu thread adalah pembanding primer. |
| gpu_timing_boundaries | Mean latensi batch GPU dalam ms. CSV memakai indeks 1=E, 2=W, 3=T. Titik blok dan mean tiga run dari tabel M8.1 yang sama dengan figur latensi CPU. E adalah interval event stream, W mencakup forward resident tersinkron, T mencakup H2D + forward + D2H blocking. |
| amdahl_fits_residuals | Atas memperlihatkan titik blok dan geometric mean M8.2 serta kurva dari f di `amdahl_fit.csv`. Garis biru utuh adalah fit primer sampai 6 thread, garis biru putus-putus adalah prediksinya di atas 6, dan garis jingga adalah fit sensitivitas. Bawah memperlihatkan residual terukur dikurangi prediksi dari `amdahl_residuals.csv`. Lingkaran menandai titik yang dipakai dalam fit terkait dan wajik biru menandai prediksi primer di luar fit. |
| trace_cpu_6t_batch1 | Latensi mentah 100 iterasi forward CPU per blok untuk C6b1. |
| trace_cpu_12t_batch32 | Latensi mentah 100 iterasi forward CPU per blok untuk C12b32. |
| trace_gpu_batch1_timing_modes | Latensi mentah 100 iterasi per blok dan per mode Eb1/Wb1/Tb1. Skala y dibagi antarpanel dalam mode yang sama. |

Pada ketiga figur trace, garis jingga memakai median dari iterasi i−9 sampai i, mulai di iterasi 10. Semua titik mentah ditampilkan dalam urutan asli. `review_final/trace_sources.json` mencatat konfigurasi, blok, run ID, path, serta SHA-256 tiap CSV resmi. Marker blok pada figur ringkasan digeser sedikit secara horizontal agar tampak saat nilai berimpit. CSV menyimpan posisi x asli. Persebaran antarmarker menunjukkan variasi antar-run. Arsir di atas 6 menunjukkan bahwa thread terkonfigurasi melebihi jumlah core fisik pada mesin ini.
