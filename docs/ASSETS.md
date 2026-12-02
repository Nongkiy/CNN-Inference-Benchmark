# Prepare assets manually

The selected weights are Torchvision `ResNet18_Weights.IMAGENET1K_V1`.

The recorded official URL is https://download.pytorch.org/models/resnet18-f37072fd.pth. The expected file is 46,830,571 bytes. After approving the network download, obtain that file manually and save it at `models/torch_hub/checkpoints/resnet18-f37072fd.pth`.

Verify in PowerShell:

```powershell
Get-FileHash -Algorithm SHA256 "models/torch_hub/checkpoints/resnet18-f37072fd.pth"
```

Expected SHA-256 is `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`.

model.py verifies the complete hash before `torch.load(weights_only=True, map_location="cpu")`. The model uses local weights with evaluation mode. The checkpoint is excluded because redistribution terms for these weights have not been established in local records. Consult the upstream model terms before any redistribution.

Use your own authorized image at `images/testing picture.jpeg`. The original Betta fish photograph is intentionally withheld by the owner, including all derivatives and thumbnails. It remains exclusively in the private research archive. A replacement changes the input workload and prevents exact reproduction of the original image's logits and timing. Its identification hash is recorded in images/README.md.
