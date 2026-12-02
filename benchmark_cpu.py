"""CPU ResNet-18 inference benchmark with configurable intra-op parallelism."""

import argparse
import csv
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
import torchvision

from model import load_model
from preprocessing import load_image


ROOT = Path(__file__).resolve().parent


def single_thread_reference(image: Path) -> torch.Tensor:
    """Compute actual 1/1-thread FP32 logits in a separate untimed process."""
    code = """
import json, sys, torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
assert torch.get_num_threads() == torch.get_num_interop_threads() == 1
from model import load_model
from preprocessing import load_image
model = load_model('cpu')
with torch.inference_mode():
    output = model(load_image(sys.argv[1]).to(dtype=torch.float32, device='cpu'))
print(json.dumps(output.tolist(), allow_nan=False))
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", code, str(image.resolve())],
        cwd=ROOT, check=True, capture_output=True, text=True,
    )
    return torch.tensor(json.loads(result.stdout), dtype=torch.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Workspace JPEG or PNG path")
    parser.add_argument("--batch-size", type=int, choices=(1, 8, 32), required=True)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=100)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pilot", action="store_true", help="Use 2 warmups and 3 measured iterations")
    mode.add_argument("--smoke", action="store_true", help="Separate single-thread smoke, 2 warmups/3 measurements")
    args = parser.parse_args()
    available_processors = os.process_cpu_count() if hasattr(os, "process_cpu_count") else os.cpu_count()
    if available_processors is None:
        parser.error("Cannot detect available logical processors; refusing to guess thread support")
    if not 1 <= args.threads <= available_processors:
        parser.error(f"Requested threads must be between 1 and {available_processors} available logical processors")
    if args.smoke and args.threads != 1:
        parser.error("--smoke is reserved for the separate single-thread check")
    if not args.image.is_file():
        parser.error(f"Image file not found: {args.image}")
    warmup = 2 if args.pilot or args.smoke else args.warmup
    iterations = 3 if args.pilot or args.smoke else args.iterations
    if warmup < 0 or iterations < 1:
        parser.error("warmup must be >= 0 and iterations must be >= 1")

    # Set both thread pools before model construction or inference.
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    thread_settings = (torch.get_num_threads(), torch.get_num_interop_threads())
    if thread_settings != (args.threads, 1):
        raise RuntimeError(f"Unexpected PyTorch thread settings: {thread_settings}")

    reference_single_thread = single_thread_reference(args.image)
    single = load_image(args.image).to(dtype=torch.float32, device="cpu")
    batch = single.repeat(args.batch_size, 1, 1, 1).contiguous()
    model = load_model("cpu")
    if next(model.parameters()).dtype != torch.float32:
        raise RuntimeError("Expected FP32 model parameters")

    with torch.inference_mode():
        reference = model(single)
        if tuple(reference.shape) != (1, 1000) or not torch.isfinite(reference).all().item():
            raise RuntimeError("Single-image reference output failed validation")
        expected = reference.expand(args.batch_size, -1)
        expected_single_thread = reference_single_thread.expand(args.batch_size, -1)
        torch.testing.assert_close(reference, reference_single_thread, rtol=1e-4, atol=1e-5)
        for _ in range(warmup):
            model(batch)
        probe = model(batch)
        if tuple(probe.shape) != (args.batch_size, 1000):
            raise RuntimeError(f"Unexpected output shape: {tuple(probe.shape)}")
        if not torch.isfinite(probe).all().item():
            raise RuntimeError("Batch output contains non-finite values")
        torch.testing.assert_close(probe, expected, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(probe, expected_single_thread, rtol=1e-4, atol=1e-5)

        latencies = []
        for _ in range(iterations):
            start = time.perf_counter()
            output = model(batch)
            elapsed = time.perf_counter() - start
            latencies.append(elapsed)
        # Validate after timing so validation is excluded from all samples.
        if tuple(output.shape) != (args.batch_size, 1000):
            raise RuntimeError(f"Unexpected output shape: {tuple(output.shape)}")
        if not torch.isfinite(output).all().item():
            raise RuntimeError("Measured output contains non-finite values")
        torch.testing.assert_close(output, expected, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(output, expected_single_thread, rtol=1e-4, atol=1e-5)
        max_reference_error = max(
            (probe - expected_single_thread).abs().max().item(),
            (output - expected_single_thread).abs().max().item(),
        )

    mean_s = statistics.mean(latencies)
    summary = {
        "median_s": statistics.median(latencies),
        "mean_s": mean_s,
        "stdev_s": statistics.stdev(latencies) if len(latencies) > 1 else 0.0,
        "min_s": min(latencies),
        "max_s": max(latencies),
        "throughput_images_s": args.batch_size / mean_s,
    }
    output_dir = ROOT / "results"
    output_dir.mkdir(exist_ok=True)
    stamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")
    run_type = "smoke" if args.smoke else "pilot" if args.pilot else "full"
    result_path = output_dir / f"cpu_{run_type}_t{args.threads}_b{args.batch_size}_{stamp}.csv"
    metadata = {
        "run_type": run_type,
        "timestamp": datetime.now().astimezone().isoformat(),
        "image": args.image.as_posix(),
        "batch_size": args.batch_size,
        "batch_note": "repeated copies of the same real image",
        "requested_threads": args.threads,
        "torch_num_threads": thread_settings[0],
        "torch_num_interop_threads": thread_settings[1],
        "warmup_iterations": warmup,
        "measured_iterations": iterations,
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "cpu_model": platform.processor(),
        "logical_processors_visible": os.cpu_count(),
        "available_logical_processors": available_processors,
        "device": "CPU",
        "dtype": "float32",
        "model_mode": "eval/inference_mode",
        "consistency_rtol": 1e-4,
        "consistency_atol": 1e-5,
        "reference_method": "fresh subprocess, intra-op=1/inter-op=1, single-image logits",
        "validation_scope": "single-image, pre-timing probe and final measured output",
        "validation_result": "PASS",
        "single_thread_max_abs_error": max_reference_error,
        **summary,
    }
    with result_path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("record_type", "key", "value"))
        for key, value in metadata.items():
            writer.writerow(("metadata", key, value))
        for index, latency in enumerate(latencies, 1):
            writer.writerow(("sample", index, f"{latency:.9f}"))

    print(f"Mode: {metadata['run_type']}; batch: {args.batch_size}; repeated copies of one real image")
    print(f"Threads: intra-op={thread_settings[0]}, inter-op={thread_settings[1]}")
    print("Validation: shape, finite outputs, numerical consistency PASS")
    print("Latency (ms):", {key.removesuffix("_s"): round(summary[key] * 1000, 3) for key in ("median_s", "mean_s", "stdev_s", "min_s", "max_s")})
    print(f"Single-thread reference: PASS; max absolute error={max_reference_error:.9g}")
    print(f"Throughput (images/s): {summary['throughput_images_s']:.3f}")
    print("CSV:", result_path.relative_to(ROOT))


if __name__ == "__main__":
    main()
