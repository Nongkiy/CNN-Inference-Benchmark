"""Windows setup and interactive wrappers for the existing project scripts."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv" / "Scripts" / "python.exe"
IMAGE = ROOT / "images" / "testing picture.jpeg"
WEIGHTS = ROOT / "models" / "torch_hub" / "checkpoints" / "resnet18-f37072fd.pth"
THREADS = (1, 2, 4, 6, 8, 12)
BATCHES = (1, 8, 32)
MODES = ("compute", "wall", "transfer")


def call(args, dry=False):
    print("Command:", subprocess.list2cmdline([str(a) for a in args]), flush=True)
    if dry:
        return 0
    return subprocess.run(args, cwd=ROOT, check=False).returncode


def packages():
    code = (
        "import torch, torchvision; "
        "assert torch.__version__ == '2.7.1+cu126'; "
        "assert torchvision.__version__ == '0.22.1+cu126'; "
        "assert torch.version.cuda == '12.6'"
    )
    return subprocess.run([VENV, "-B", "-c", code], cwd=ROOT, check=False).returncode == 0


def cuda():
    result = subprocess.run(
        [VENV, "-B", "-c", "import torch; print(int(torch.cuda.is_available()))"],
        cwd=ROOT, text=True, capture_output=True, check=False,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or "CUDA check failed")
    return result.stdout.strip() == "1"


def validate():
    import torch
    import torchvision

    print(f"Python {sys.version.split()[0]}, torch {torch.__version__}, torchvision {torchvision.__version__}")
    if torch.__version__ != "2.7.1+cu126" or torchvision.__version__ != "0.22.1+cu126":
        raise RuntimeError("Approved package versions are required")
    a = torch.tensor([[1, 2], [3, 4]], dtype=torch.float32)
    b = torch.tensor([[5, 6], [7, 8]], dtype=torch.float32)
    with torch.inference_mode():
        expected = torch.tensor([[19, 22], [43, 50]], dtype=torch.float32)
        torch.testing.assert_close(a @ b, expected, rtol=0, atol=0)
        print("CPU matrix: PASS")
        if torch.cuda.is_available():
            result = a.cuda() @ b.cuda()
            torch.cuda.synchronize()
            torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
            print("CUDA matrix: PASS", torch.cuda.get_device_name(0))
        else:
            print("CUDA unavailable. CPU functionality remains available.")


def setup():
    import struct

    if sys.version_info[:2] != (3, 13) or struct.calcsize("P") != 8:
        raise RuntimeError("Python 3.13 64-bit required. Install/check Python manually.")
    print("Selected Python:", sys.executable, sys.version.split()[0])
    if sys.version_info[:3] != (3, 13, 2):
        print("Notice: reference environment used Python 3.13.2; this patch release needs local verification.")
    if VENV.exists():
        print("Existing .venv retained.")
    elif (ROOT / ".venv").exists():
        raise RuntimeError(".venv exists but its Python executable is missing. Resolve manually.")
    else:
        rc = call([sys.executable, "-m", "venv", ROOT / ".venv"])
        if rc:
            return rc
    if not VENV.is_file():
        raise RuntimeError("Project .venv Python was not created")
    if not packages():
        print("Approved plan: torch 2.7.1+cu126 and torchvision 0.22.1+cu126")
        print("Official index: https://download.pytorch.org/whl/cu126")
        print("Install inside this project's .venv only. This CUDA build may run CPU-only.")
        if input("Download/install these packages now? Type INSTALL: ").strip() != "INSTALL":
            print("Installation cancelled. Existing environment retained.")
            return 2
        rc = call([VENV, "-B", "-m", "pip", "--isolated", "install", "--no-cache-dir",
                   "--only-binary=:all:", "-r", ROOT / "requirements.txt"])
        if rc:
            return rc
    rc = call([VENV, "-B", "-m", "pip", "check"])
    if rc:
        return rc
    return call([VENV, "-B", "portable.py", "validate"])


def ready(needs_model=False):
    if not VENV.is_file():
        raise RuntimeError("Missing project .venv. Run setup.bat first.")
    if needs_model and (not IMAGE.is_file() or not WEIGHTS.is_file()):
        raise RuntimeError("Missing project image or local checkpoint.")


def count(prompt, options):
    value = input(prompt).strip()
    if not value.isdecimal() or int(value) not in options:
        raise ValueError("Unsupported choice: " + value)
    return int(value)


def run_menu():
    ready()
    menu = (
        "\n[1] Validate Environment\n[2] Test ResNet-18 Inference\n"
        "[3] Single-Thread CPU Benchmark\n[4] Multi-Thread CPU Benchmark\n"
        "[5] GPU Benchmark\n[6] Quick Demonstration\n"
        "[7] Official runner availability\n[0] Exit\n"
    )
    while True:
        print(menu)
        choice = input("Choice: ").strip()
        if choice == "0":
            return 0
        try:
            if choice not in "1234567" or len(choice) != 1:
                raise ValueError("Enter a menu number 0–7")
            if choice == "1":
                rc = call([VENV, "-B", "portable.py", "validate"])
            elif choice == "7":
                print("Official runner requires private freeze and primary-machine records. See docs/REPRODUCTION.md.")
                rc = 0
            elif choice == "6":
                rc = call([VENV, "-B", "portable.py", "demo"])
            else:
                ready(needs_model=True)
                if choice == "2":
                    rc = call([VENV, "-B", "test_inference.py", IMAGE])
                else:
                    batch = count("Batch [1/8/32]: ", BATCHES)
                    mode = count("Run [1 pilot (2+3) / 2 individual full (20+100)]: ", (1, 2))
                    extra = ["--pilot"] if mode == 1 else ["--warmup", "20", "--iterations", "100"]
                    if choice in ("3", "4"):
                        limit = os.process_cpu_count() if hasattr(os, "process_cpu_count") else os.cpu_count()
                        if limit is None:
                            raise RuntimeError("Cannot detect logical processor limit")
                        threads = 1 if choice == "3" else count(
                            f"CPU threads {tuple(t for t in THREADS if 1 < t <= limit)}: ",
                            tuple(t for t in THREADS if 1 < t <= limit),
                        )
                        rc = call([VENV, "-B", "benchmark_cpu.py", IMAGE,
                                   "--batch-size", str(batch), "--threads", str(threads), *extra])
                    else:
                        if not cuda():
                            raise RuntimeError("CUDA unavailable; GPU benchmark skipped")
                        gpu_mode = input("GPU mode [compute/wall/transfer]: ").strip()
                        if gpu_mode not in MODES:
                            raise ValueError("Unsupported GPU mode")
                        rc = call([VENV, "-B", "benchmark_gpu.py", IMAGE,
                                   "--batch-size", str(batch), "--mode", gpu_mode, *extra])
            print("Exit code:", rc)
            if rc:
                return rc
        except (ValueError, RuntimeError) as exc:
            print("Error:", exc)
            return 2


def demo(dry=False, gpu_available=None, logical=None):
    ready(needs_model=True)
    logical = logical if logical is not None else (
        os.process_cpu_count() if hasattr(os, "process_cpu_count") else os.cpu_count()
    )
    if logical is None or logical < 1:
        raise RuntimeError("Cannot detect a supported CPU thread count")
    threads = 8 if logical >= 8 else max(t for t in THREADS if t <= logical)
    print("Live pilot demonstration. These CSVs are supplementary, outside official primary-m7-v1 membership.")
    jobs = [
        ["portable.py", "validate"],
        ["test_inference.py", IMAGE],
        ["benchmark_cpu.py", IMAGE, "--batch-size", "1", "--threads", "1", "--pilot"],
    ]
    if threads > 1:
        jobs.append(["benchmark_cpu.py", IMAGE, "--batch-size", "1", "--threads", str(threads), "--pilot"])
    else:
        print("Only one logical processor available: multithread demonstration skipped.")
    if gpu_available is None:
        gpu_available = cuda() if not dry else False
    if gpu_available:
        jobs.append(["benchmark_gpu.py", IMAGE, "--batch-size", "1", "--mode", "wall", "--pilot"])
    else:
        print("CUDA unavailable: GPU demonstration skipped.")
    for job in jobs:
        print("Pilot settings:", " ".join(str(x) for x in job))
        rc = call([VENV, "-B", *job], dry=dry)
        if rc:
            return rc
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("setup", "run", "demo", "validate"))
    parser.add_argument("--dry-run", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        if args.action == "setup":
            code = setup()
        elif args.action == "run":
            code = run_menu()
        elif args.action == "demo":
            code = demo(dry=args.dry_run)
        else:
            validate()
            code = 0
    except (RuntimeError, ValueError, ImportError) as error:
        print("Error:", error, file=sys.stderr)
        code = 2
    raise SystemExit(code)
