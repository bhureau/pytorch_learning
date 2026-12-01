import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import argparse

import torch

from Chapitre_6.chap6_data_setup import new_dataloaders
from Chapitre_6.chap6_get_model import build_model, save_trained_model, MODEL_PATH
from Chapitre_5.engine import train


def main():
    parser = argparse.ArgumentParser(description="Train EfficientNet-B0 once and save it")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--force", action="store_true",
                        help="Retrain even if a saved model already exists")
    args = parser.parse_args()

    if MODEL_PATH.exists() and not args.force:
        print(f"[INFO] Model already trained: {MODEL_PATH}")
        print("[INFO] Use --force to retrain, or run `python -m Chapitre_6.chap6_predict` to predict.")
        return

    device = "cpu"
    train_dataloader, test_dataloader, class_names = new_dataloaders()

    # Set the random seeds
    torch.manual_seed(42)
    torch.cuda.manual_seed(42)

    model_0 = build_model(num_classes=len(class_names), pretrained=True, device=device)

    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model_0.parameters(), lr=0.001)

    model_0_results = train(model=model_0,
                            train_dataloader=train_dataloader,
                            test_dataloader=test_dataloader,
                            optimizer=optimizer,
                            loss_fn=loss_fn,
                            epochs=args.epochs,
                            device=device)

    save_trained_model(model_0, class_names)


if __name__ == "__main__":
    main()
