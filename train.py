import argparse
import csv
import time
from pathlib import Path
from typing import Dict, Tuple

import torch
from torch import nn
from torch.cuda import amp

from src.data import build_dataloaders
from src.model import build_resnet


def accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    preds = torch.argmax(logits, dim=1)
    correct = (preds == targets).sum().item()
    total = targets.numel()
    return correct / total if total > 0 else 0.0


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: amp.GradScaler,
) -> Tuple[float, float]:
    model.train()
    running_loss = 0.0
    running_correct = 0
    running_total = 0

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with amp.autocast(enabled=scaler.is_enabled()):
            logits = model(images)
            loss = criterion(logits, targets)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * targets.size(0)
        running_correct += (torch.argmax(logits, dim=1) == targets).sum().item()
        running_total += targets.size(0)

    epoch_loss = running_loss / running_total
    epoch_acc = running_correct / running_total
    return epoch_loss, epoch_acc


def evaluate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    model.eval()
    running_loss = 0.0
    running_correct = 0
    running_total = 0

    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            logits = model(images)
            loss = criterion(logits, targets)

            running_loss += loss.item() * targets.size(0)
            running_correct += (torch.argmax(logits, dim=1) == targets).sum().item()
            running_total += targets.size(0)

    epoch_loss = running_loss / running_total
    epoch_acc = running_correct / running_total
    return epoch_loss, epoch_acc


def save_checkpoint(
    output_dir: Path,
    epoch: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    class_names: Tuple[str, ...],
    best: bool,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, object] = {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "class_names": class_names,
    }
    filename = "best.pt" if best else f"epoch_{epoch:03d}.pt"
    torch.save(payload, output_dir / filename)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a ResNet for cell classification")
    parser.add_argument("--train_dir", type=Path, required=True, help="Path to training images")
    parser.add_argument("--val_dir", type=Path, required=True, help="Path to validation images")
    parser.add_argument("--model", type=str, default="resnet18", choices=["resnet18", "resnet34", "resnet50"], help="ResNet backbone")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4, help="Initial learning rate")
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--scheduler", type=str, default="cosine", choices=["cosine", "step", "none"], help="Learning rate scheduler")
    parser.add_argument("--step_size", type=int, default=10, help="Step size for StepLR (epochs)")
    parser.add_argument("--gamma", type=float, default=0.1, help="Decay factor for StepLR")
    parser.add_argument("--save_freq", type=int, default=1, help="Save checkpoint every N epochs. Best model is always saved.")
    parser.add_argument("--image_size", type=int, default=512)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--output_dir", type=Path, default=Path("outputs"))
    parser.add_argument("--name", type=str, default=None, help="Experiment name. If provided, outputs will be saved to output_dir/name")
    parser.add_argument("--no_pretrain", action="store_true", help="Disable ImageNet pretrained weights")
    parser.add_argument("--no_amp", action="store_true", help="Disable mixed precision even if CUDA is available")
    parser.add_argument("--log_csv", action="store_true", help="Write metrics to output_dir/metrics.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Determine final output directory
    if args.name:
        final_output_dir = args.output_dir / args.name
    else:
        final_output_dir = args.output_dir
    
    final_output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Outputs will be saved to: {final_output_dir}")
    
    log_path = final_output_dir / "metrics.csv"

    train_loader, val_loader, class_names = build_dataloaders(
        train_dir=args.train_dir,
        val_dir=args.val_dir,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    model = build_resnet(
        model_name=args.model,
        num_classes=len(class_names),
        pretrained=not args.no_pretrain,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    
    if args.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    elif args.scheduler == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.step_size, gamma=args.gamma)
    else:
        # Dummy scheduler that does nothing
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda epoch: 1.0)

    use_amp = (device.type == "cuda") and (not args.no_amp)
    scaler = amp.GradScaler(enabled=use_amp)

    best_val_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        start_time = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device, scaler)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step()
        epoch_time = time.time() - start_time

        if args.log_csv:
            header = ["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "lr", "time"]
            lr = optimizer.param_groups[0].get("lr", 0.0)
            write_header = not log_path.exists()
            with log_path.open("a", newline="") as f:
                writer = csv.writer(f)
                if write_header:
                    writer.writerow(header)
                writer.writerow([epoch, train_loss, train_acc, val_loss, val_acc, lr, epoch_time])

        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"Train loss {train_loss:.4f} acc {train_acc:.4f} | "
            f"Val loss {val_loss:.4f} acc {val_acc:.4f} | "
            f"Time {epoch_time:.1f}s"
        )

        is_best = val_acc >= best_val_acc
        if is_best:
            best_val_acc = val_acc
            save_checkpoint(final_output_dir, epoch, model, optimizer, tuple(class_names), best=True)
        
        if epoch % args.save_freq == 0:
            save_checkpoint(final_output_dir, epoch, model, optimizer, tuple(class_names), best=False)

    print(f"Training complete. Best val acc: {best_val_acc:.4f}")


if __name__ == "__main__":
    main()
