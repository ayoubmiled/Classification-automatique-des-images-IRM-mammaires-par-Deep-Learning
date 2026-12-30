"""
train.py — Entrainement des trois approches de classification IRM mammaire.

Usage :
    python train.py --approach A --epochs 30 --batch_size 32
    python train.py --approach B --epochs 30 --batch_size 32
    python train.py --approach C --epochs 30 --batch_size 32  --unfreeze_epoch 10

Approches :
    A : CNN simple entraine de zero.
    B : Transfer Learning — EfficientNet-B0 gele (seule la tete est entrainee).
    C : Fine-tuning de B — degel progressif du backbone a partir de --unfreeze_epoch.

Choix de EfficientNet-B0 vs ResNet18 :
    - Parametres : EfficientNet-B0 ≈ 5.3 M vs ResNet18 ≈ 11.2 M -> moins de risque
      d'overfitting sur un petit dataset (36 patientes).
    - Performances ImageNet : EfficientNet-B0 top-1 ≈ 77.1 % vs ResNet18 ≈ 69.8 %.
    - Pre-entraine sur ImageNet (objets naturels) : les caracteristiques bas-niveau
      (contours, textures) se transferent aux images medicales en niveaux de gris
      converties en 3 canaux.
    - Taille de feature map finale plus adaptee aux petits details tissulaires.
"""

import os
import argparse
import json
import copy
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torchvision import models
from sklearn.metrics import f1_score
import mlflow
import mlflow.pytorch

# Fix OpenMP duplique (Anaconda Windows)
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from data import (
    CLASSES, LABEL_MAP, SEED,
    collect_samples, load_split, make_split,
    get_transforms, compute_train_stats, compute_class_weights,
    MammographyDataset,
    SPLIT_FILE,
)
from torch.utils.data import DataLoader
from pathlib import Path

# ─── Graine globale ──────────────────────────────────────────────────────────

def set_seed(seed: int = SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


# ─── Architectures ───────────────────────────────────────────────────────────

class SimpleCNN(nn.Module):
    """
    Approche A : CNN entraine de zero.

    Architecture :
        3 blocs Conv -> BN -> ReLU -> MaxPool, puis 2 couches FC.
        Dropout(0.4) avant la FC finale pour regulariser.

    Choix de conception :
        - 3 blocs suffisent pour des images 224x224 avec peu de donnees ;
          un reseau plus profond surapprendrait davantage.
        - BatchNorm stabilise l'entrainement et reduit la sensibilite
          au taux d'apprentissage.
        - Canaux : 32 -> 64 -> 128, progression standard qui double a chaque bloc.
    """

    def __init__(self, num_classes: int = 4):
        super().__init__()

        self.features = nn.Sequential(
            # Bloc 1 : 3 -> 32 canaux, 224 -> 112
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Bloc 2 : 32 -> 64 canaux, 112 -> 56
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Bloc 3 : 64 -> 128 canaux, 56 -> 28
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

        # Pooling adaptatif -> vecteur 128-dim independant de la taille d'entree
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


def build_efficientnet(num_classes: int = 4, freeze_backbone: bool = True):
    """
    Approche B (freeze_backbone=True) et C (freeze_backbone=False).

    On charge EfficientNet-B0 pre-entraine sur ImageNet.
    La tete de classification est remplacee par une couche FC adaptee
    a nos 4 classes.

    freeze_backbone=True  -> seule la tete est entrainable (transfer learning pur).
    freeze_backbone=False -> tout le reseau est entrainable (fine-tuning complet).
    """
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    # Remplacer la tete : in_features=1280 pour EfficientNet-B0
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3, inplace=True),
        nn.Linear(in_features, num_classes),
    )
    # La tete est toujours entrainable
    for param in model.classifier.parameters():
        param.requires_grad = True

    return model


def unfreeze_backbone(model: nn.Module):
    """Degele tous les parametres du backbone (utilise pour le fine-tuning)."""
    for param in model.parameters():
        param.requires_grad = True
    print("  -> Backbone degele : fine-tuning complet active.")


def count_trainable_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ─── Boucle d'entrainement ───────────────────────────────────────────────────

def run_epoch(
    model      : nn.Module,
    loader     : DataLoader,
    criterion  : nn.Module,
    optimizer  : optim.Optimizer | None,
    device     : torch.device,
    is_train   : bool,
) -> tuple[float, float, float]:
    """
    Une epoch complete (train ou eval).

    Retourne (loss_moyenne, accuracy, macro_f1).
    """
    model.train() if is_train else model.eval()

    total_loss = 0.0
    all_preds  = []
    all_labels = []

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)

            logits = model(imgs)
            loss   = criterion(logits, labels)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * len(labels)
            preds = logits.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())

    n       = len(all_labels)
    avg_loss = total_loss / n
    acc      = (np.array(all_preds) == np.array(all_labels)).mean()
    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)

    return avg_loss, acc, macro_f1


# ─── Entrainement principal ───────────────────────────────────────────────────

def train(
    approach       : str,
    dataset_root   : str  = "dataset2",
    epochs         : int  = 30,
    batch_size     : int  = 32,
    lr             : float = 1e-3,
    unfreeze_epoch : int  = 10,
    num_workers    : int  = 0,
    checkpoints_dir: str  = "checkpoints",
):
    """
    Entraine l'approche choisie (A, B ou C) et sauvegarde le meilleur modele
    (critere : macro-F1 sur la validation).

    MLflow trace chaque run avec tous les hyperparametres et metriques.
    """
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"Approche {approach} | device={device} | epochs={epochs} | bs={batch_size}")
    print(f"{'='*60}\n")

    Path(checkpoints_dir).mkdir(exist_ok=True)

    # ── Donnees ──────────────────────────────────────────────────────────────
    samples = collect_samples(dataset_root)
    if Path(SPLIT_FILE).exists():
        split_samples = load_split(samples)
    else:
        split_samples = make_split(samples)

    mean, std     = compute_train_stats(split_samples["train"])
    class_weights = compute_class_weights(split_samples["train"]).to(device)

    loaders = {}
    for subset in ["train", "val"]:
        tfm = get_transforms(subset, mean=mean, std=std)
        ds  = MammographyDataset(split_samples[subset], transform=tfm)
        loaders[subset] = DataLoader(
            ds,
            batch_size  = batch_size,
            shuffle     = (subset == "train"),
            num_workers = num_workers,
            pin_memory  = False,
        )

    # ── Modele ───────────────────────────────────────────────────────────────
    if approach == "A":
        model = SimpleCNN(num_classes=len(CLASSES))
        # LR un peu plus eleve pour CNN from scratch
        lr_effective = lr
    elif approach == "B":
        model = build_efficientnet(num_classes=len(CLASSES), freeze_backbone=True)
        # LR plus faible : on n'entraine que la tete
        lr_effective = lr * 0.1
    elif approach == "C":
        # Depart identique a B (poids pre-entraines, backbone gele)
        model = build_efficientnet(num_classes=len(CLASSES), freeze_backbone=True)
        lr_effective = lr * 0.1
    else:
        raise ValueError(f"Approche inconnue : {approach}. Choisir A, B ou C.")

    model = model.to(device)
    print(f"Parametres entrainables : {count_trainable_params(model):,}")

    # ── Loss, optimiseur, scheduler ──────────────────────────────────────────
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # Approche A/B/C : on utilise Adam avec weight_decay leger
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr           = lr_effective,
        weight_decay = 1e-4,
    )

    # Cosine annealing : reduit lr progressivement jusqu'a lr/100
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr_effective / 100)

    # ── MLflow ───────────────────────────────────────────────────────────────
    mlflow.set_experiment(f"MRI_Classification_Approach_{approach}")

    with mlflow.start_run(run_name=f"approach_{approach}"):
        # Enregistrement des hyperparametres
        mlflow.log_params({
            "approach"       : approach,
            "epochs"         : epochs,
            "batch_size"     : batch_size,
            "lr"             : lr_effective,
            "unfreeze_epoch" : unfreeze_epoch if approach == "C" else "N/A",
            "optimizer"      : "Adam",
            "scheduler"      : "CosineAnnealingLR",
            "weight_decay"   : 1e-4,
            "img_size"       : 224,
            "augmentation"   : "flip_h,rot10,shear5,jitter",
            "normalization"  : f"mean={mean:.4f},std={std:.4f}",
            "class_weights"  : "inverse_frequency",
            "seed"           : SEED,
            "device"         : str(device),
            "trainable_params": count_trainable_params(model),
        })

        # ── Boucle d'entrainement ─────────────────────────────────────────
        best_val_f1   = -1.0
        best_state    = None
        history       = {"train_loss": [], "val_loss": [],
                         "train_acc" : [], "val_acc" : [],
                         "train_f1"  : [], "val_f1"  : []}

        for epoch in range(1, epochs + 1):
            t0 = time.time()

            # Degel du backbone a l'epoch choisie (approche C uniquement)
            if approach == "C" and epoch == unfreeze_epoch:
                unfreeze_backbone(model)
                # Reinitialiser l'optimiseur avec un LR plus faible pour le backbone
                lr_finetune = lr_effective * 0.1
                optimizer = optim.Adam(
                    model.parameters(),
                    lr           = lr_finetune,
                    weight_decay = 1e-4,
                )
                scheduler = CosineAnnealingLR(
                    optimizer,
                    T_max   = epochs - unfreeze_epoch,
                    eta_min = lr_finetune / 100,
                )
                print(f"  [Epoch {epoch}] Fine-tuning : lr backbone = {lr_finetune:.2e}")

            # Train
            tr_loss, tr_acc, tr_f1 = run_epoch(
                model, loaders["train"], criterion, optimizer, device, is_train=True
            )
            # Validation
            va_loss, va_acc, va_f1 = run_epoch(
                model, loaders["val"], criterion, None, device, is_train=False
            )

            scheduler.step()

            # Historique
            history["train_loss"].append(tr_loss)
            history["val_loss"  ].append(va_loss)
            history["train_acc" ].append(tr_acc)
            history["val_acc"   ].append(va_acc)
            history["train_f1"  ].append(tr_f1)
            history["val_f1"    ].append(va_f1)

            # MLflow metriques
            mlflow.log_metrics({
                "train_loss": tr_loss, "val_loss": va_loss,
                "train_acc" : tr_acc,  "val_acc" : va_acc,
                "train_f1"  : tr_f1,   "val_f1"  : va_f1,
            }, step=epoch)

            elapsed = time.time() - t0
            print(
                f"Epoch {epoch:3d}/{epochs} | "
                f"TrainLoss={tr_loss:.4f} Acc={tr_acc:.3f} F1={tr_f1:.3f} | "
                f"ValLoss={va_loss:.4f} Acc={va_acc:.3f} F1={va_f1:.3f} | "
                f"{elapsed:.1f}s"
            )

            # Sauvegarde du meilleur modele (critere : macro-F1 val)
            if va_f1 > best_val_f1:
                best_val_f1 = va_f1
                best_state  = copy.deepcopy(model.state_dict())
                print(f"  OK Nouveau meilleur modele (val F1={best_val_f1:.4f})")

        # ── Fin de l'entrainement ─────────────────────────────────────────
        print(f"\nMeilleur val macro-F1 : {best_val_f1:.4f}")
        mlflow.log_metric("best_val_f1", best_val_f1)

        # Sauvegarde du checkpoint
        ckpt_path = os.path.join(checkpoints_dir, f"best_model_{approach}.pt")
        torch.save({
            "approach"      : approach,
            "state_dict"    : best_state,
            "val_f1"        : best_val_f1,
            "mean"          : mean,
            "std"           : std,
            "history"       : history,
            "epochs"        : epochs,
            "unfreeze_epoch": unfreeze_epoch,
        }, ckpt_path)
        print(f"Checkpoint sauvegarde : {ckpt_path}")

        # Sauvegarde de l'historique en JSON (pour evaluate.py)
        hist_path = os.path.join(checkpoints_dir, f"history_{approach}.json")
        with open(hist_path, "w") as f:
            json.dump(history, f, indent=2)

        # Log du modele dans MLflow
        model.load_state_dict(best_state)
        mlflow.pytorch.log_model(model, artifact_path=f"model_{approach}")

    return model, history, best_val_f1


# ─── Point d'entree ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Entrainement classification IRM mammaire — approches A, B, C"
    )
    parser.add_argument(
        "--approach", choices=["A", "B", "C"], required=True,
        help="A=CNN scratch, B=Transfer Learning, C=Fine-tuning"
    )
    parser.add_argument("--dataset_root",    default="dataset2")
    parser.add_argument("--epochs",          type=int,   default=30)
    parser.add_argument("--batch_size",      type=int,   default=64)
    parser.add_argument("--lr",              type=float, default=1e-3)
    parser.add_argument("--unfreeze_epoch",  type=int,   default=10,
                        help="Epoch a partir de laquelle le backbone est degele (C uniquement)")
    parser.add_argument("--num_workers",     type=int,   default=0)
    parser.add_argument("--checkpoints_dir", default="checkpoints")

    args = parser.parse_args()

    train(
        approach        = args.approach,
        dataset_root    = args.dataset_root,
        epochs          = args.epochs,
        batch_size      = args.batch_size,
        lr              = args.lr,
        unfreeze_epoch  = args.unfreeze_epoch,
        num_workers     = args.num_workers,
        checkpoints_dir = args.checkpoints_dir,
    )
