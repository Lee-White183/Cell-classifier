# CellClassifier

A PyTorch-based pipeline for classifying cell microscopy images using fine-tuned ResNet models (ResNet-18/34/50). Supports large TIFF files, mixed-precision training, and outputs detailed evaluation reports.

## Features

- Fine-tune **ResNet-18, ResNet-34, or ResNet-50** with ImageNet pretrained weights
- Supports image formats: `.tif`, `.tiff`, `.png`, `.jpg`, `.jpeg` (including large TIFFs)
- Mixed-precision training (AMP) for faster GPU training
- Flexible learning rate schedulers: `cosine`, `step`, or `none`
- Evaluation outputs: classification report, confusion matrix, per-image prediction Excel/CSV

## Project Structure

```
CellClassifier/
├── src/
│   ├── data.py       # Dataset class and image transforms
│   └── model.py      # ResNet builder
├── train.py          # Training script
├── test.py           # Evaluation script
└── README.md
```

## Dataset Structure

Organize your images into subfolders, one folder per class:

```
dataset/
├── train/
│   ├── class_A/
│   │   ├── image1.tif
│   │   └── image2.png
│   ├── class_B/
│   └── class_C/
├── val/
│   ├── class_A/
│   ├── class_B/
│   └── class_C/
└── test/             # (optional, for final evaluation)
    ├── class_A/
    ├── class_B/
    └── class_C/
```

## Installation

Requires Python 3.8+.

```bash
pip install torch torchvision
pip install scikit-learn matplotlib seaborn pandas pillow openpyxl
```

## Usage

### 1. Training

```bash
python train.py \
    --train_dir path/to/dataset/train \
    --val_dir   path/to/dataset/val \
    --model     resnet18 \
    --epochs    20 \
    --batch_size 8 \
    --lr        3e-4 \
    --image_size 512 \
    --output_dir outputs \
    --name       my_experiment \
    --log_csv
```

Checkpoints are saved to `outputs/my_experiment/`. The best model (by validation accuracy) is always saved as `best.pt`.

**Key training arguments:**

| Argument | Default | Description |
|---|---|---|
| `--train_dir` | required | Path to training images |
| `--val_dir` | required | Path to validation images |
| `--model` | `resnet18` | Backbone: `resnet18`, `resnet34`, `resnet50` |
| `--epochs` | `20` | Number of training epochs |
| `--batch_size` | `8` | Batch size |
| `--lr` | `3e-4` | Initial learning rate |
| `--weight_decay` | `1e-4` | AdamW weight decay |
| `--scheduler` | `cosine` | LR scheduler: `cosine`, `step`, `none` |
| `--image_size` | `512` | Input image size (square crop) |
| `--output_dir` | `outputs` | Root directory for saving outputs |
| `--name` | `None` | Experiment name (subdirectory under `output_dir`) |
| `--save_freq` | `1` | Save a checkpoint every N epochs |
| `--no_pretrain` | — | Disable ImageNet pretrained weights |
| `--no_amp` | — | Disable mixed-precision training |
| `--log_csv` | — | Save per-epoch metrics to `metrics.csv` |

### 2. Evaluation on Test Set

```bash
python test.py \
    --test_dir   path/to/dataset/test \
    --checkpoint outputs/my_experiment/best.pt \
    --model      resnet18 \
    --image_size 512 \
    --output_dir test_results
```

**Key evaluation arguments:**

| Argument | Default | Description |
|---|---|---|
| `-t` / `--test_dir` | required | Path to test images |
| `-c` / `--checkpoint` | required | Path to `best.pt` checkpoint |
| `--model` | `resnet18` | Must match the model used during training |
| `--image_size` | `512` | Must match the image size used during training |
| `--batch_size` | `32` | Batch size for inference |
| `-o` / `--output_dir` | `test_results` | Directory for output files |

**Evaluation outputs** (saved to `--output_dir`):

| File | Description |
|---|---|
| `classification_report.txt` | Per-class precision, recall, F1-score |
| `confusion_matrix.png` | Heatmap of the confusion matrix |
| `all_predictions.xlsx` | Per-image predictions with confidence scores |
| `prediction_errors.xlsx` | Only misclassified images |

## Example

```bash
# Train for 30 epochs with ResNet-50 and cosine LR schedule
python train.py \
    --train_dir data/train \
    --val_dir   data/val \
    --model     resnet50 \
    --epochs    30 \
    --batch_size 16 \
    --lr        1e-4 \
    --image_size 224 \
    --name      resnet50_exp1 \
    --log_csv

# Evaluate the best checkpoint
python test.py \
    -t data/test \
    -c outputs/resnet50_exp1/best.pt \
    --model resnet50 \
    --image_size 224 \
    -o results/resnet50_exp1
```
