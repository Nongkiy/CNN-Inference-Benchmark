"""CUDA FP32 benchmark: events, resident forward wall time, or round trip."""
import argparse
import csv
import platform
import statistics
import time
from datetime import datetime
from pathlib import Path

import torch
import torchvision
from benchmark_cpu import single_thread_reference
from model import load_model
from preprocessing import load_image

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', type=Path)
    parser.add_argument('--mode', required=True, choices=('compute', 'wall', 'transfer'))
    parser.add_argument('--batch-size', required=True, type=int, choices=(1, 8, 32))
    parser.add_argument('--warmup', type=int, default=20)
    parser.add_argument('--iterations', type=int, default=100)
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args()
    warmup, iterations = (2, 3) if args.pilot else (args.warmup, args.iterations)
    if warmup < 0 or iterations < 1:
        parser.error('warmup must be nonnegative and iterations positive')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; no CPU fallback')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32:
        raise RuntimeError('Failed to disable TF32')
    ref = single_thread_reference(args.image)
    if tuple(ref.shape) != (1, 1000) or not torch.isfinite(ref).all().item():
        raise RuntimeError('CPU reference is invalid')
    batch_cpu = load_image(args.image).to(dtype=torch.float32, device='cpu').repeat(args.batch_size, 1, 1, 1).contiguous()
    expected = ref.expand(args.batch_size, -1)
    free_before, total = torch.cuda.mem_get_info()
    torch.cuda.reset_peak_memory_stats()
    model = load_model('cuda:0')
    batch_gpu = batch_cpu.to('cuda:0') if args.mode in ('compute', 'wall') else None
    if args.mode == 'wall':
        if batch_gpu.device.type != 'cuda' or batch_gpu.dtype != torch.float32:
            raise RuntimeError('Wall mode requires GPU-resident FP32 input')
        if any(p.device.type != 'cuda' or p.dtype != torch.float32 for p in model.parameters()):
            raise RuntimeError('Wall mode requires GPU-resident FP32 model')
        if model.training:
            raise RuntimeError('Wall mode requires eval mode')
    torch.cuda.synchronize()

    def forward():
        if args.mode in ('compute', 'wall'):
            return model(batch_gpu)
        return model(batch_cpu.to('cuda:0', non_blocking=False)).to('cpu', non_blocking=False)

    def validate(out):
        # Untimed checks: forward() in wall mode contains no device transfer.
        if args.mode == 'wall' and (out.device.type != 'cuda' or out.dtype != torch.float32):
            raise RuntimeError('Wall mode output must remain GPU-resident FP32')
        result = out.to('cpu')
        if tuple(result.shape) != (args.batch_size, 1000) or not torch.isfinite(result).all().item():
            raise RuntimeError('GPU output shape or finiteness validation failed')
        error = (result - expected).abs().max().item()
        torch.testing.assert_close(result, expected, rtol=1e-4, atol=1e-5)
        return error

    with torch.inference_mode():
        for _ in range(warmup):
            forward()
        probe = forward()
        torch.cuda.synchronize()
        probe_error = validate(probe)
        del probe
        samples = []
        for _ in range(iterations):
            if args.mode == 'compute':
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                output = forward()
                end.record()
                end.synchronize()
                elapsed = start.elapsed_time(end) / 1000.0
            else:
                torch.cuda.synchronize()
                start = time.perf_counter()
                output = forward()
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - start
            samples.append(elapsed)
        final_error = validate(output)

    free_after, _ = torch.cuda.mem_get_info()
    meta = {
        'run_type': 'pilot' if args.pilot else 'full', 'mode': args.mode,
        'timestamp': datetime.now().astimezone().isoformat(), 'batch_size': args.batch_size,
        'image': args.image.as_posix(), 'batch_note': 'repeated copies of same real image',
        'warmup_iterations': warmup, 'measured_iterations': iterations,
        'timing_method': {'compute': 'CUDA events device interval', 'wall': 'perf_counter synchronized resident forward; includes host dispatch and completion synchronization', 'transfer': 'perf_counter synchronized H2D+forward+D2H'}[args.mode],
        'transfer_policy': 'none measured; GPU input resident' if args.mode in ('compute', 'wall') else 'pageable CPU input, blocking H2D and D2H, output allocated each iteration',
        'wall_residency_validation': 'PASS: model/input/probe/final CUDA FP32; no transfers in forward' if args.mode == 'wall' else 'not applicable',
        'dtype': 'float32', 'tf32_matmul': torch.backends.cuda.matmul.allow_tf32,
        'tf32_cudnn': torch.backends.cudnn.allow_tf32, 'gpu': torch.cuda.get_device_name(0),
        'torch_version': torch.__version__, 'torchvision_version': torchvision.__version__,
        'cuda_runtime': torch.version.cuda, 'python_version': platform.python_version(), 'platform': platform.platform(),
        'free_before_bytes': free_before, 'free_after_bytes': free_after, 'total_vram_bytes': total,
        'peak_allocated_bytes': torch.cuda.max_memory_allocated(), 'peak_reserved_bytes': torch.cuda.max_memory_reserved(),
        'reference': 'fresh single-thread CPU subprocess', 'rtol': 1e-4, 'atol': 1e-5,
        'validation_scope': 'pre-timing probe and final measured output', 'validation_result': 'PASS',
        'max_abs_error': max(probe_error, final_error),
        'median_s': statistics.median(samples), 'mean_s': statistics.mean(samples),
        'stdev_s': statistics.stdev(samples) if len(samples) > 1 else 0.0,
        'min_s': min(samples), 'max_s': max(samples),
        'throughput_images_s': args.batch_size * len(samples) / sum(samples),
    }
    dest = ROOT / 'results'
    dest.mkdir(exist_ok=True)
    stamp = datetime.now().astimezone().strftime('%Y%m%d_%H%M%S_%f')
    path = dest / f"gpu_{meta['run_type']}_{args.mode}_b{args.batch_size}_{stamp}.csv"
    with path.open('x', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(('record_type', 'key', 'value'))
        writer.writerows(('metadata', k, v) for k, v in meta.items())
        writer.writerows(('sample', i, f'{x:.9f}') for i, x in enumerate(samples, 1))
    print(f"{args.mode} batch={args.batch_size} PASS mean={meta['mean_s']*1000:.3f} ms max_error={meta['max_abs_error']:.9g} CSV={path.name}")


if __name__ == '__main__':
    try:
        main()
    except torch.cuda.OutOfMemoryError as error:
        raise SystemExit(f'CUDA out of memory; configuration not modified: {error}') from error
