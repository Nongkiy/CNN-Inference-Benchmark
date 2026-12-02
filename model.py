"""Pretrained ResNet-18 initialization with weights stored in the project."""

from pathlib import Path
import hashlib

import torch
from torchvision.models import ResNet18_Weights, resnet18


PROJECT_ROOT = Path(__file__).resolve().parent
CHECKPOINT_PATH = PROJECT_ROOT / "models" / "torch_hub" / "checkpoints" / "resnet18-f37072fd.pth"
EXPECTED_SHA256 = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"


def _verify_checkpoint() -> None:
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(
            f"Pretrained weights not found: {CHECKPOINT_PATH}. "
            "Place the approved ResNet-18 checkpoint in the project checkpoint directory."
        )

    digest = hashlib.sha256()
    with CHECKPOINT_PATH.open("rb") as checkpoint:
        for chunk in iter(lambda: checkpoint.read(1024 * 1024), b""):
            digest.update(chunk)
    actual = digest.hexdigest()
    if actual != EXPECTED_SHA256:
        raise ValueError(
            "ResNet-18 checkpoint SHA-256 mismatch: "
            f"expected {EXPECTED_SHA256}, got {actual}. Refusing to load weights."
        )


def load_model(device: torch.device | str = "cpu") -> torch.nn.Module:
    """Load verified local ImageNet V1 weights without network access."""
    _verify_checkpoint()
    state_dict = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)
    model = resnet18(weights=None)
    model.load_state_dict(state_dict)
    model.eval()
    return model.to(device)
