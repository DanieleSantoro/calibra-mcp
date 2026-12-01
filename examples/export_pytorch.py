"""Export a PyTorch classifier's test-set logits for calibra-mcp."""

import numpy as np
import torch


@torch.no_grad()
def export(model: torch.nn.Module, loader, path: str = "preds.npz", device: str = "cpu") -> None:
    model.eval().to(device)
    logits, labels = [], []
    for x, y in loader:
        logits.append(model(x.to(device)).cpu())
        labels.append(y)
    np.savez_compressed(path, logits=torch.cat(logits).numpy(), labels=torch.cat(labels).numpy())
