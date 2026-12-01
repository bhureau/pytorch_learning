import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
from pathlib import Path

import torch
from torchvision import models

# Saved model lives next to this file, so it doesn't depend on where you run from
MODEL_DIR = Path(__file__).parent / "models"
MODEL_NAME = "06_efficientnet_b0_pizza_steak_sushi.pth"
MODEL_PATH = MODEL_DIR / MODEL_NAME


def build_model(num_classes: int, pretrained: bool = True, device: str = "cpu") -> torch.nn.Module:
    """Builds EfficientNet-B0 with a frozen feature extractor and a new classifier head.

    The same function is used for training (pretrained=True, downloads ImageNet weights)
    and for loading (pretrained=False, the saved state_dict overwrites every weight anyway).
    """
    weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = models.efficientnet_b0(weights=weights)

    for param in model.features.parameters():
        param.requires_grad = False

    model.classifier = torch.nn.Sequential(
        torch.nn.Dropout(p=0.2, inplace=True),
        torch.nn.Linear(in_features=1280, out_features=num_classes, bias=True))

    return model.to(device)


def save_trained_model(model: torch.nn.Module, class_names: list, model_path: Path = MODEL_PATH):
    """Saves the weights together with the class names, so predictions can be decoded later."""
    model_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Saving model to: {model_path}")
    torch.save({"model_state_dict": model.state_dict(),
                "class_names": class_names},
               model_path)


def load_trained_model(model_path: Path = MODEL_PATH, device: str = "cpu"):
    """Rebuilds the architecture and loads the saved weights. Returns (model, class_names)."""
    if not model_path.exists():
        raise FileNotFoundError(f"No trained model at {model_path}. "
                                "Run `python -m Chapitre_6.chap6_train_model` first.")
    checkpoint = torch.load(model_path, map_location=device)
    class_names = checkpoint["class_names"]

    model = build_model(num_classes=len(class_names), pretrained=False, device=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, class_names
