"""Run a single CPU FP32 inference on a real JPEG or PNG image."""

import argparse
from pathlib import Path

import torch

from model import load_model
from preprocessing import load_image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Path to a JPEG or PNG image")
    args = parser.parse_args()

    if not args.image.is_file():
        parser.error(f"Image file not found: {args.image}")

    from torchvision.models import ResNet18_Weights

    categories = ResNet18_Weights.IMAGENET1K_V1.meta["categories"]
    input_tensor = load_image(args.image)
    print("Image:", args.image)
    print("Input shape:", list(input_tensor.shape))
    if tuple(input_tensor.shape) != (1, 3, 224, 224):
        raise ValueError(f"Unexpected input shape: {tuple(input_tensor.shape)}")

    model = load_model("cpu")
    with torch.inference_mode():
        output = model(input_tensor)

    print("Output shape:", list(output.shape))
    if tuple(output.shape) != (1, 1000):
        raise ValueError(f"Unexpected output shape: {tuple(output.shape)}")
    if not torch.isfinite(output).all().item():
        raise ValueError("Model output contains non-finite values")

    probabilities = torch.softmax(output[0], dim=0)
    values, indices = torch.topk(probabilities, k=5)
    print("Top-5 ImageNet predictions:")
    for rank, (probability, index) in enumerate(zip(values.tolist(), indices.tolist()), 1):
        print(f"{rank}. {categories[index]}: {probability:.6f}")


if __name__ == "__main__":
    main()
