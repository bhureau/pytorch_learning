import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import argparse
import matplotlib.pyplot as plt
import torch
from PIL import Image
from tqdm.auto import tqdm
from torchmetrics import ConfusionMatrix
from mlxtend.plotting import plot_confusion_matrix
from Chapitre_6.chap6_data_setup import new_dataloaders, simple_transform
from Chapitre_6.chap6_get_model import load_trained_model

def predict_test_set(model, device):
    """Predicts the whole test set. Returns (y_pred_tensor, y_true_tensor)."""
    _, test_dataloader, _ = new_dataloaders()
    y_preds, y_trues = [], []
    model.eval()
    with torch.inference_mode():
        for X, y in tqdm(test_dataloader, desc="Making predictions"):
            y_logit = model(X.to(device))
            y_preds.append(y_logit.argmax(dim=1).cpu())
            y_trues.append(y)
    return torch.cat(y_preds), torch.cat(y_trues)


def confusion_matrix(class_names,y_pred_tensor,y_true_tensor):


    confmat = ConfusionMatrix(num_classes=len(class_names), task='multiclass')
    confmat_tensor = confmat(preds=y_pred_tensor,
                            target=y_true_tensor)

    fig, ax = plot_confusion_matrix(
        conf_mat=confmat_tensor.numpy(), 
        class_names=class_names, 
        figsize=(10, 7)
    )
    return fig
def main():
    device = "cpu"
    model, class_names = load_trained_model(device=device)
    y_pred, y_true = predict_test_set(model, device)
    acc = (y_pred == y_true).float().mean().item()
    print(f"[INFO] Test accuracy: {acc:.1%} on {len(y_true)} images")
    fig = confusion_matrix(class_names,y_pred,y_true)
    plt.show() 



if __name__ == "__main__":
    main()
