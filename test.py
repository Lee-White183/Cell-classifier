import argparse
import csv
from pathlib import Path
from typing import List, Tuple

import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd

from src.data import CellDataset, build_transforms
from src.model import build_resnet

def load_model_from_checkpoint(checkpoint_path: Path, model_name: str, device: torch.device):
    print(f"Loading checkpoint from {checkpoint_path}...")
    payload = torch.load(checkpoint_path, map_location=device)
    class_names = payload["class_names"]
    
    model = build_resnet(model_name=model_name, num_classes=len(class_names), pretrained=False)
    model.load_state_dict(payload["model_state"])
    model.to(device)
    model.eval()
    
    return model, class_names

def evaluate_test_set(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    class_names: List[str],
    output_dir: Path,
    image_paths: List[Path]
):
    all_preds = []
    all_targets = []
    all_probs = []
    
    print("Running inference on test set...")
    with torch.no_grad():
        for images, targets in test_loader:
            images = images.to(device)
            targets = targets.to(device)
            
            logits = model(images)
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(logits, dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    # 1. Classification Report
    report = classification_report(all_targets, all_preds, target_names=class_names, digits=4)
    print("\nClassification Report:")
    print(report)
    
    with open(output_dir / "classification_report.txt", "w") as f:
        f.write(report)

    # 2. Confusion Matrix
    cm = confusion_matrix(all_targets, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix.png")
    print(f"Confusion matrix saved to {output_dir / 'confusion_matrix.png'}")

    # 3. Save detailed predictions to Excel
    results = []
    for i in range(len(all_preds)):
        path = image_paths[i]
        true_idx = all_targets[i]
        pred_idx = all_preds[i]
        prob = all_probs[i][pred_idx]
        
        results.append({
            "Image Name": path.name,
            "Path": str(path),
            "True Label": class_names[true_idx],
            "Predicted Label": class_names[pred_idx],
            "Confidence": float(prob),
            "Correct": true_idx == pred_idx
        })
        
    df = pd.DataFrame(results)
    
    # Save all predictions
    try:
        df.to_excel(output_dir / "all_predictions.xlsx", index=False)
        print(f"Saved all predictions to {output_dir / 'all_predictions.xlsx'}")
        
        # Save errors
        errors_df = df[df["Correct"] == False]
        errors_df.to_excel(output_dir / "prediction_errors.xlsx", index=False)
        print(f"Saved {len(errors_df)} errors to {output_dir / 'prediction_errors.xlsx'}")
    except ImportError:
        print("Error: 'openpyxl' library is missing. Saving as CSV instead.")
        df.to_csv(output_dir / "all_predictions.csv", index=False)
        df[df["Correct"] == False].to_csv(output_dir / "prediction_errors.csv", index=False)
    
    return cm

def main():
    parser = argparse.ArgumentParser(description="Evaluate trained model on test set")
    parser.add_argument("-t","--test_dir", type=Path, required=True, help="Path to test images (folder per class)")
    parser.add_argument("-c","--checkpoint", type=Path, required=True, help="Path to best.pt")
    parser.add_argument("--model", type=str, default="resnet18", choices=["resnet18", "resnet34", "resnet50"])
    parser.add_argument("--image_size", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("-o","--output_dir", type=Path, default=Path("test_results"))
    
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Load Model
    model, class_names = load_model_from_checkpoint(args.checkpoint, args.model, device)
    
    # Build Test Loader
    # Note: Test set should use validation transforms (no augmentation)
    test_tfms = build_transforms(image_size=args.image_size, is_train=False)
    
    # Important: Pass class_names to ensure mapping is consistent with training
    test_ds = CellDataset(args.test_dir, transform=test_tfms, class_names=class_names)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=4)
    
    print(f"Test set size: {len(test_ds)} images")
    print(f"Classes: {class_names}")

    evaluate_test_set(model, test_loader, device, class_names, args.output_dir, test_ds.samples)

if __name__ == "__main__":
    main()
