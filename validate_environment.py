"""Small CPU/CUDA correctness check; no models, downloads, or timings."""

import sys

import torch
import torchvision


def main():
    print("Python:", sys.version)
    print("PyTorch:", torch.__version__)
    print("Torchvision:", torchvision.__version__)
    print("PyTorch CUDA runtime:", torch.version.cuda)
    assert torch.__version__ == "2.7.1+cu126", "Unexpected PyTorch version"
    assert torchvision.__version__ == "0.22.1+cu126", "Unexpected Torchvision version"
    assert torch.version.cuda == "12.6", "Unexpected CUDA runtime"

    a = torch.tensor([[1, 2], [3, 4]], dtype=torch.float32)
    b = torch.tensor([[5, 6], [7, 8]], dtype=torch.float32)
    expected = torch.tensor([[19, 22], [43, 50]], dtype=torch.float32)
    with torch.inference_mode():
        cpu_result = a @ b
        torch.testing.assert_close(cpu_result, expected, rtol=0, atol=0)
        print("CPU result:", cpu_result.tolist(), "PASS")

        available = torch.cuda.is_available()
        print("CUDA available:", available)
        if not available:
            raise RuntimeError("CUDA unavailable; GPU validation cannot pass")
        print("GPU:", torch.cuda.get_device_name(0))
        gpu_result = a.to("cuda:0") @ b.to("cuda:0")
        torch.cuda.synchronize(0)
        assert gpu_result.is_cuda, "Result must reside on CUDA"
        gpu_on_cpu = gpu_result.cpu()
        torch.testing.assert_close(gpu_on_cpu, expected, rtol=0, atol=0)
        torch.testing.assert_close(gpu_on_cpu, cpu_result, rtol=0, atol=0)
        print("GPU result:", gpu_on_cpu.tolist(), "PASS")
        print("CPU/GPU agreement: PASS (exact for these small integer-valued floats)")


if __name__ == "__main__":
    main()
