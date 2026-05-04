"""
Training functions for Deepfake Detection
Research Paper: Advanced Deepfake Detection Using Multi-Modal Features and Ensemble Learning
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
import logging
import os
from pathlib import Path

from .models import MetaMLP


def setup_logging(log_dir: str, log_name: str):
    """Setup logging configuration."""
    ensure_dir(log_dir)
    logging.basicConfig(
        filename=os.path.join(log_dir, f"{log_name}.log"),
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    logging.getLogger('').addHandler(console)


def train_one_epoch(model: nn.Module, loader, optimizer, criterion, scaler,
                   device: torch.device, epoch: int, model_name: str = ""):
    """Train model for one epoch."""
    model.train()
    losses = []

    pbar = tqdm(loader, desc=f"Training {model_name} Epoch {epoch+1}", leave=False)

    for batch in pbar:
        if len(batch) == 3:  # Advanced dataset
            img, hf, label = batch
            img = img.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
        elif len(batch) == 4:  # Multi-modal dataset
            if isinstance(batch[0], tuple):  # Multi-view
                (img, _, _), _, label = batch
            else:
                img, _, _, label = batch
            img = img.to(device, non_blocking=True)
        else:
            raise ValueError("Unexpected batch structure")

        label = label.float().unsqueeze(1).to(device, non_blocking=True)

        optimizer.zero_grad()

        with torch.cuda.amp.autocast():
            output = model(img)
            loss = criterion(output, label)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        losses.append(loss.item())
        pbar.set_postfix(loss=f"{loss.item():.4f}")

    return np.mean(losses)


def evaluate(model: nn.Module, loader, device: torch.device):
    """Evaluate model on validation/test set."""
    model.eval()
    preds, probs, labels = [], [], []

    pbar = tqdm(loader, desc="Evaluating", leave=False)

    with torch.no_grad():
        for batch in pbar:
            if len(batch) == 3:  # Advanced
                img, hf, label = batch
            elif len(batch) == 4:  # Multi-modal
                if isinstance(batch[0], tuple):
                    (img, _, _), _, label = batch
                else:
                    img, _, _, label = batch
            else:
                raise ValueError("Unexpected batch structure")

            img = img.to(device)

            with torch.cuda.amp.autocast():
                output = model(img)

            prob = torch.sigmoid(output).cpu().numpy()
            probs.extend(prob.flatten())
            preds.extend((prob > 0.5).astype(int).flatten())
            labels.extend(label.numpy())

    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds)
    auc = roc_auc_score(labels, probs)

    return acc, f1, auc, np.array(probs), np.array(labels)


def train_model(model: nn.Module, train_loader, val_loader, config: dict,
               device: torch.device, model_name: str, checkpoint_dir: str):
    """Complete training pipeline for a model."""
    training_config = config["training"]
    ensure_dir(checkpoint_dir)

    # Loss and optimizer
    pos_weight = torch.tensor([training_config["pos_weight"]]).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    scaler = torch.cuda.amp.GradScaler()

    # Phase 1: Train head only
    print(f"\n===== {model_name.upper()} TRAINING =====")
    print("\n--- Phase 1: Head Training ---")

    for param in model.parameters():
        param.requires_grad = False
    for param in model.model.get_classifier().parameters():
        param.requires_grad = True

    optimizer = optim.AdamW(model.model.get_classifier().parameters(),
                           lr=training_config["lr_head"])

    best_auc = 0
    best_probs = None

    for epoch in range(training_config["head_epochs"]):
        loss = train_one_epoch(model, train_loader, optimizer, criterion, scaler,
                              device, epoch, f"{model_name} HEAD")
        acc, f1, auc, probs, labels = evaluate(model, val_loader, device)

        logging.info(f"[HEAD] Epoch {epoch+1} | Loss: {loss:.4f} | AUC: {auc:.4f} | F1: {f1:.4f}")
        print(f"[HEAD] Epoch {epoch+1} | Loss: {loss:.4f} | AUC: {auc:.4f}")

        if auc > best_auc + 0.005:
            best_auc = auc
            best_probs = probs

    # Phase 2: Fine-tune
    print("\n--- Phase 2: Fine-tuning ---")

    for param in model.parameters():
        param.requires_grad = True

    optimizer = optim.AdamW(model.parameters(),
                           lr=training_config["lr_finetune"],
                           weight_decay=training_config["weight_decay"])

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=training_config["patience"]
    )

    patience_counter = 0

    for epoch in range(training_config["finetune_epochs"]):
        loss = train_one_epoch(model, train_loader, optimizer, criterion, scaler,
                              device, epoch, f"{model_name} FT")

        acc, f1, auc, probs, labels = evaluate(model, val_loader, device)

        scheduler.step(auc)

        logging.info(f"[FT] Epoch {epoch+1} | Loss: {loss:.4f} | AUC: {auc:.4f} | F1: {f1:.4f}")
        print(f"[FT] Epoch {epoch+1} | Loss: {loss:.4f} | AUC: {auc:.4f} | F1: {f1:.4f}")

        if auc > best_auc + 0.005:
            best_auc = auc
            best_probs = probs
            patience_counter = 0

            checkpoint_path = os.path.join(checkpoint_dir, f"{model_name}_best.pth")
            torch.save(model.state_dict(), checkpoint_path)
            pred_path = os.path.join(checkpoint_dir, f"{model_name}_val_preds.npy")
            np.save(pred_path, probs)
            print(f"New best AUC: {best_auc:.4f} (model saved)")
        else:
            patience_counter += 1
            if patience_counter >= training_config["patience"] * 2:
                print(f"Early stopping at epoch {epoch+1}")
                break

    print(f"{model_name} BEST AUC: {best_auc:.4f}")
    return best_auc, best_probs, labels


def train_meta_learner(X_meta: np.ndarray, y_meta: np.ndarray, config: dict,
                      device: torch.device, checkpoint_dir: str):
    """Train meta learner for ensemble."""
    meta_config = config["meta_learner"]
    ensure_dir(checkpoint_dir)

    model = MetaMLP(X_meta.shape[1], meta_config["hidden_dims"], meta_config["dropout"])
    model = model.to(device)

    X_tensor = torch.tensor(X_meta, dtype=torch.float32).to(device)
    y_tensor = torch.tensor(y_meta, dtype=torch.float32).unsqueeze(1).to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    print("\n===== TRAINING META LEARNER =====")

    best_auc = 0
    best_probs = None

    for epoch in range(meta_config["epochs"]):
        model.train()
        optimizer.zero_grad()
        output = model(X_tensor)
        loss = criterion(output, y_tensor)
        loss.backward()
        optimizer.step()

        if epoch % 10 == 0 or epoch == meta_config["epochs"] - 1:
            model.eval()
            with torch.no_grad():
                probs = torch.sigmoid(model(X_tensor)).cpu().numpy()
                preds = (probs > 0.5).astype(int)
                auc = roc_auc_score(y_meta, probs)
                f1 = f1_score(y_meta, preds)

                logging.info(f"Meta Epoch {epoch+1} | Loss: {loss.item():.4f} | AUC: {auc:.4f} | F1: {f1:.4f}")
                print(f"Meta Epoch {epoch+1} | Loss: {loss.item():.4f} | AUC: {auc:.4f} | F1: {f1:.4f}")

                if auc > best_auc:
                    best_auc = auc
                    best_probs = probs

                    checkpoint_path = os.path.join(checkpoint_dir, "meta_mlp.pth")
                    torch.save(model.state_dict(), checkpoint_path)
                    pred_path = os.path.join(checkpoint_dir, "meta_val_probs.npy")
                    np.save(pred_path, probs)

    return best_auc, best_probs