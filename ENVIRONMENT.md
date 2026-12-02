# Reference environment and local setup

The primary experiment used Windows native Python 3.13.2 x64, torch 2.7.1+cu126, torchvision 0.22.1+cu126, CUDA runtime 12.6 and NVIDIA driver 566.07. FP32 forward inference used GPU TF32 disabled. CPU threads refer to PyTorch intra-op configuration, with inter-op fixed at one.

The original compatibility review recorded the [official PyTorch version pairing](https://pytorch.org/get-started/previous-versions/) and Windows CPython 3.13 wheel availability at the [official CUDA 12.6 index](https://download.pytorch.org/whl/cu126). The [CUDA 12.6.3 release notes](https://docs.nvidia.com/cuda/archive/12.6.3/cuda-toolkit-release-notes/index.html) list the driver requirement used for that review. No new online verification occurred during repository preparation.

Use README instructions or setup.bat to create a local environment. Setup accepts 64-bit Python 3.13, prefers the installed reference version when available, and flags a different patch release for local verification. It requests INSTALL confirmation before approved packages can be downloaded. It does not install drivers or the CUDA Toolkit.

The existing CUDA-enabled packages can execute CPU operations without usable CUDA. portable.py validate tests CPU functionality and conditionally CUDA. validate_environment.py is the preserved original M2 CUDA-required check and fails when CUDA is unavailable. A standalone CPU-only PyTorch build is outside the validated environment.

Package versions are pinned for the two direct dependencies. Transitive dependencies are resolved by pip and are not a complete environment lock. Clean installation on another laptop remains an owner-side test.
