# Kesimpulan penelitian

Eksperimen resmi primary-m7-v1 mengukur forward ResNet-18 FP32 pada Ryzen 5 5600H dan RTX 3050 Ti Laptop. Setiap konfigurasi memiliki tiga run independen, masing-masing dengan 20 warm-up dan 100 iterasi terukur. Mean latensi batch menjadi ukuran utama. Speedup diringkas dengan geometric mean tiga rasio mean pada blok dan batch yang sama.

| Batch | Speedup CPU terbaik | Efisiensi konfigurasi itu | GPU W vs CPU 1 thread | GPU W vs CPU terbaik menurut speedup agregat |
|---:|---|---:|---:|---|
| 1 | 2,246× pada 8 thread | 28,08% | 14,507× | 6,458× vs 8 thread |
| 8 | 2,896× pada 8 thread | 36,20% | 33,585× | 11,597× vs 8 thread |
| 32 | 3,316× pada 12 thread | 27,63% | 45,726× | 13,792× vs 12 thread |

Sumber tabel: `cpu_scaling_summary.csv` dan `gpu_speedup_summary.csv` dari M8.2.

- **CPU sekuensial dan paralel.** Semua konfigurasi multi-thread mengurangi mean latensi dibanding baseline satu thread pada pasangan yang diuji. Speedup agregat tetap di bawah ideal linear dan efisiensi S/p turun dengan penambahan thread. Beralih dari 8 ke 12 thread menaikkan mean pada ketiga blok batch 1, memberi arah campuran pada batch 8, dan sedikit menurunkan mean pada ketiga blok batch 32. Jumlah thread PyTorch adalah konfigurasi perangkat lunak. Mesin memiliki enam core fisik dan eksperimen tidak mengukur pemetaan thread ke core. Sumber: tabel CPU M8.2 dan `architectural_interpretation.md`.
- **GPU dan ukuran batch.** Pooled throughput GPU W berturut-turut 258,85, 654,79, dan 809,94 gambar/detik. Pooled throughput GPU T adalah 219,97, 611,92, dan 761,25 gambar/detik. Pada W, latensi batch juga naik dari 3,863 ke 12,218 lalu 39,509 ms. Batch yang lebih besar memberi lebih banyak gambar per detik dengan waktu lebih panjang untuk satu batch. W mencakup dispatch host dan sinkronisasi selesai pada input/model resident. E mengukur interval event stream. T mengukur round trip blocking dari tensor host ke tensor host. Selisih T dan W mencampur perbedaan batas timer, alokasi, dan variasi run sehingga tidak mengisolasi biaya transfer. Sumber: `gpu_timing_metrics.csv` M8.2.
- **Amdahl.** Fit primer memberi f efektif 0,4470, 0,2842, dan 0,2118 untuk batch 1/8/32. Setelah memasukkan 8 dan 12 thread, f menjadi 0,4349, 0,2802, dan 0,2214. Kurva monoton tidak mengikuti penurunan speedup 8→12 thread pada batch 1. Parameter bergantung pada workload dan titik yang dilibatkan dalam fit. Nilai ini merupakan hasil fit deskriptif dan eksperimen tidak mengukur durasi kerja serial secara terpisah. Sumber: `amdahl_fit.csv` dan `amdahl_residuals.csv` M8.2.
- **Variasi antarulang.** CPU 6 thread batch 1 blok 2 memiliki CV 63,936% dan maksimum 208,718 ms. CPU 12 thread batch 32 memiliki drift awal–akhir +0,723%, −8,502%, dan −0,902% pada tiga blok. Untuk GPU batch 1, CV T mencapai 39,691% pada blok 3, dengan maksimum 18,823 ms. Seluruh observasi dipertahankan, dan titik individual menunjukkan sebaran antar-run. Sumber: `per_run_statistics.csv` M8.1 dan tiga figur trace.

Kesimpulan berlaku untuk satu laptop utama, satu foto yang diulang dalam batch, konfigurasi FP32, dan tiga run per konfigurasi. Snapshot batas proses memberi konteks terbatas mengenai keadaan sistem. Data ini tidak menetapkan sebab variasi, signifikansi statistik, efisiensi energi, atau performa pada perangkat dan workload lain.
