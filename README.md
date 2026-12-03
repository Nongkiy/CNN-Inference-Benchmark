# Performance Evaluation of CNN Inference on Single-Thread CPU, Multi-Thread CPU, and GPU Architectures: A Benchmark Study Using Pretrained ResNet-18

This academic Computer Architecture study evaluates how configured CPU threads, CUDA execution and batch size affect ResNet-18 inference. It measures latency, throughput, paired speedup, configured-thread efficiency and descriptive Amdahl fits.
## Academic Disclaimer

This project was developed as a university coursework assignment for a Computer Architecture course. It is intended for educational and academic purposes.

The benchmark results are specific to the tested hardware, software environment, and experimental conditions. They should not be interpreted as universal performance claims or production-grade recommendations.

This repository contains the source code, experimental results, and supporting documentation for a university Computer Architecture coursework project. It contains the original benchmark implementations, 81 official CSVs and approved analysis tables and figures. Private experiment manifests remain in the research archive. The owner intentionally withholds the original photograph. Repository users must supply their own authorized image and prepare the pretrained checkpoint separately.

## Architecture and research questions

RGB image → official ImageNet preprocessing → repeated batch → ResNet-18 FP32 → CPU or CUDA forward → output validation → latency analysis.

The study asks how CPU threading scales, how GPU performance compares with CPU execution, how batch sizes 1/8/32 change that comparison, and which measured setting suits response latency or aggregate throughput. Every batch repeats the same real JPEG. Validation checks logits against a single-thread CPU reference outside timing.

## Reference environment

Windows native, Python 3.13.2 x64, PyTorch 2.7.1+cu126, Torchvision 0.22.1+cu126, CUDA runtime 12.6. The primary machine uses AMD Ryzen 5 5600H (6 physical cores, 12 logical processors) and NVIDIA GeForce RTX 3050 Ti Laptop GPU (4 GiB VRAM). Installed RAM is 16 GB according to the owner. GPU TF32 is disabled during the official benchmark.

## Repository layout

- Root Python modules implement model loading, preprocessing, inference and CPU/GPU measurement.
- `setup.bat`, `run.bat` and `demo.bat` wrap the existing interfaces.
- `results/` contains 81 official CSVs. Future local CSVs are ignored.
- `analysis/m8_1/final/` contains per-run and per-configuration statistics.
- `analysis/m8_2/review_final/` contains paired speedup, efficiency and Amdahl tables.
- `analysis/m8_3/review_final/` contains approved SVG/PNG figures and editable CSV chart data.
- `docs/` documents methods, asset preparation, and public-data verification.

## Installation

Create a fresh environment on each Windows laptop. Review and approve network installation before running pip.

```powershell
py -3.13 --version
py -3.13 -m venv .venv
& .\.venv\Scripts\python.exe -B -m pip --isolated install --no-cache-dir --only-binary=:all: -r requirements.txt
& .\.venv\Scripts\python.exe -B -m pip check
& .\.venv\Scripts\python.exe -B portable.py validate
```

`setup.bat` offers the same package plan and asks for explicit confirmation before installation. It retains an existing environment. The CUDA-enabled build also supports CPU execution on a laptop where CUDA is unavailable. A separately installed CPU-only package build has not been validated. See [environment details](ENVIRONMENT.md).

## Prepare the model and image

Follow [asset preparation](docs/ASSETS.md) before running inference. The model is `ResNet18_Weights.IMAGENET1K_V1`. The loader requires the verified local checkpoint and never downloads weights automatically. Place your own authorized image at `images/testing picture.jpeg`. The owner has explicitly withheld the original Betta fish photograph and all its derivatives. Replacing it limits exact workload reproduction.

## Functional inference and benchmarks

Run from the repository root using the local environment.

```powershell
& .\.venv\Scripts\python.exe -B test_inference.py "images/testing picture.jpeg"
& .\.venv\Scripts\python.exe -B benchmark_cpu.py "images/testing picture.jpeg" --batch-size 1 --threads 1 --pilot
& .\.venv\Scripts\python.exe -B benchmark_cpu.py "images/testing picture.jpeg" --batch-size 8 --threads 4 --pilot
& .\.venv\Scripts\python.exe -B benchmark_gpu.py "images/testing picture.jpeg" --batch-size 1 --mode compute --pilot
& .\.venv\Scripts\python.exe -B benchmark_gpu.py "images/testing picture.jpeg" --batch-size 1 --mode wall --pilot
& .\.venv\Scripts\python.exe -B benchmark_gpu.py "images/testing picture.jpeg" --batch-size 1 --mode transfer --pilot
```

Supported batches are 1, 8 and 32. Configured CPU threads must fit the detected logical processor limit. A pilot uses 2 warm-ups and 3 measurements. For an individual full measurement replace `--pilot` with `--warmup 20 --iterations 100`. CSV files use exclusive timestamped filenames in `results/`.

`run.bat` provides a menu. `demo.bat` runs validation, CPU functional inference and batch-1 pilots on CPU and, when available, GPU wall mode. The public menu explains why the official runner is unavailable. The preserved `run_experiment.py` depends on private freeze and primary-machine records. It is retained for scientific inspection.

## Official methodology

The official experiment used three order-balanced blocks, each containing 27 configurations: CPU intra-op threads 1/2/4/6/8/12 with inter-op 1, plus three GPU timing modes, each at batches 1/8/32. All 81 runs used fresh sequential processes, 20 warm-ups and 100 measured forwards (8,100 observations).

Model preparation, preprocessing, batch construction, warm-up, output checks and file writing are outside inference timers. CPU measures forward completion. GPU `compute` (E) measures CUDA Event intervals, `wall` (W) measures synchronized resident forward time from the host, and `transfer` (T) includes blocking host-to-device, forward and device-to-host output.

Mean batch latency is primary. Three independent runs are the replication units. Speedup uses three block-matched ratios summarized geometrically. Throughput pools processed images over measured seconds. Configured-thread efficiency divides speedup by the requested thread count. See [methods and reproduction](docs/REPRODUCTION.md).

## Key findings on the primary laptop

| Batch | Peak CPU speedup vs 1 thread | GPU W vs CPU 1 thread | GPU W vs selected multithread CPU | GPU W images/s |
|---:|---|---:|---|---:|
| 1 | 2.246× at 8 threads | 14.507× | 6.458× vs 8 threads | 258.85 |
| 8 | 2.896× at 8 threads | 33.585× | 11.597× vs 8 threads | 654.79 |
| 32 | 3.316× at 12 threads | 45.726× | 13.792× vs 12 threads | 809.94 |

These are measured workload comparisons under GPU W timing. Larger batches raise throughput and batch latency. Twelve threads took longer than eight in all three batch-1 blocks. The study does not establish a causal hardware mechanism.

![CPU scaling with individual block observations and ideal linear scaling](analysis/m8_3/review_final/cpu_speedup_ideal.png)

![GPU wall-clock paired speedup with explicit CPU references](analysis/m8_3/review_final/gpu_wall_speedup.png)

## Reproduction and limitations

```powershell
& .\.venv\Scripts\python.exe -B docs/verify_public_data.py
```

This public procedure verifies CSV hashes, observation ordering and per-run statistics without model execution. Approved tables retain original numeric values. Original analysis scripts are preserved for inspection, but their full private audit-chain inputs are excluded. Consequently the public candidate cannot reproduce the complete original manifest audit. See [reproduction scope](docs/REPRODUCTION.md).

The evidence covers one laptop, one repeated image, FP32 and three runs per configuration. Boundary snapshots provide limited operating-condition information. Slow observations remain included. No claims of statistical significance, causal thermal behavior, energy efficiency or universal hardware performance follow from this experiment. Cross-machine installation remains untested.

## Model provenance and licensing

Model provenance and package compatibility refer to the official PyTorch sources recorded in [asset preparation](docs/ASSETS.md) and [environment documentation](ENVIRONMENT.md). External links have not been rechecked during this offline preparation.

This repository is publicly accessible for academic assessment and educational reference. No explicit software license has been assigned. Public accessibility does not imply unrestricted permission to redistribute or modify the project.
