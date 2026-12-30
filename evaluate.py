"""
evaluate.py — Évaluation, comparaison et Grad-CAM pour les trois approches.

Usage :
    # Évaluer une approche sur val et test
    python evaluate.py --approach A --dataset_root dataset2

    # Comparer les trois approches (necessite les 3 checkpoints)
    python evaluate.py --compare --dataset_root dataset2

    # Generer les Grad-CAM pour une approche
    python evaluate.py --approach B --gradcam --dataset_root dataset2
"""

import os
import json
import argparse
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from PIL import Image
from sklearn.metrics import (
    f1_score, precision_score, recall_score, accuracy_score,
    confusion_matrix, classification_report,
)
import pandas as pd
import mlflow

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from data import (
    CLASSES, LABEL_MAP, SEED,
    collect_samples, load_split,
    get_transforms, MammographyDataset,
    SPLIT_FILE,
)
from train import SimpleCNN, build_efficientnet, unfreeze_backbone

# ─── Constantes ──────────────────────────────────────────────────────────────

CHECKPOINTS_DIR = "checkpoints"
RESULTS_DIR     = "results"
APPROACH_NAMES  = {
    "A": "CNN Scratch",
    "B": "Transfer Learning (EfficientNet-B0)",
    "C": "Fine-tuning (EfficientNet-B0)",
}


# ─── Chargement du modele ─────────────────────────────────────────────────────

def load_model(approach: str, checkpoints_dir: str = CHECKPOINTS_DIR):
    """
    Recharge le meilleur modele sauvegarde pour une approche donnee.
    Retourne (model, mean, std, history).
    """
    ckpt_path = os.path.join(checkpoints_dir, f"best_model_{approach}.pt")
    if not Path(ckpt_path).exists():
        raise FileNotFoundError(
            f"Checkpoint introuvable : {ckpt_path}\n"
            f"Lance d'abord : python train.py --approach {approach}"
        )

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    if approach == "A":
        model = SimpleCNN(num_classes=len(CLASSES))
    else:
        # B et C ont la meme architecture ; C a simplement ete fine-tune
        model = build_efficientnet(num_classes=len(CLASSES), freeze_backbone=False)

    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    return model, ckpt["mean"], ckpt["std"], ckpt.get("history", {})


# ─── Predictions ─────────────────────────────────────────────────────────────

def predict(
    model  : nn.Module,
    loader : DataLoader,
    device : torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Retourne (labels_vrais, labels_predits, probabilites).
    probabilites : array (N, nb_classes) apres softmax.
    """
    model.eval()
    all_labels = []
    all_preds  = []
    all_probs  = []

    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            logits = model(imgs)
            probs  = F.softmax(logits, dim=1).cpu().numpy()
            preds  = logits.argmax(dim=1).cpu().numpy()
            all_probs.extend(probs)
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

    return (
        np.array(all_labels),
        np.array(all_preds),
        np.array(all_probs),
    )


# ─── Metriques ───────────────────────────────────────────────────────────────

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Calcule toutes les metriques demandees."""
    acc        = accuracy_score(y_true, y_pred)
    macro_f1   = f1_score(y_true, y_pred, average="macro",    zero_division=0)
    weighted_f1= f1_score(y_true, y_pred, average="weighted", zero_division=0)

    per_class_p  = precision_score(y_true, y_pred, average=None, zero_division=0)
    per_class_r  = recall_score(   y_true, y_pred, average=None, zero_division=0)
    per_class_f1 = f1_score(       y_true, y_pred, average=None, zero_division=0)

    return {
        "accuracy"    : acc,
        "macro_f1"    : macro_f1,
        "weighted_f1" : weighted_f1,
        "per_class"   : {
            cls: {
                "precision": float(per_class_p[i]),
                "recall"   : float(per_class_r[i]),
                "f1"       : float(per_class_f1[i]),
            }
            for i, cls in enumerate(CLASSES)
        },
    }


def print_metrics(metrics: dict, subset: str, approach: str):
    """Affiche les metriques de facon lisible."""
    print(f"\n{'─'*55}")
    print(f"Approche {approach} — {APPROACH_NAMES[approach]} | {subset.upper()}")
    print(f"{'─'*55}")
    print(f"  Accuracy    : {metrics['accuracy']:.4f}")
    print(f"  Macro-F1    : {metrics['macro_f1']:.4f}")
    print(f"  Weighted-F1 : {metrics['weighted_f1']:.4f}")
    print(f"\n  {'Classe':<8} {'Precision':>10} {'Recall':>8} {'F1':>8}")
    print(f"  {'─'*38}")
    for cls, m in metrics["per_class"].items():
        print(f"  {cls:<8} {m['precision']:>10.4f} {m['recall']:>8.4f} {m['f1']:>8.4f}")


# ─── Metriques par sein ───────────────────────────────────────────────────────

def predict_per_breast(
    model        : nn.Module,
    split_samples: list[dict],
    mean         : float,
    std          : float,
    device       : torch.device,
    batch_size   : int = 64,
) -> dict:
    """
    Calcule les predictions agregees par sein : on moyenne les probabilites
    de toutes les coupes d'un meme sein (patient_id + side + phase + classe),
    puis on prend la classe argmax.

    Retourne un dict avec y_true et y_pred au niveau sein.
    """
    tfm     = get_transforms("test", mean=mean, std=std)
    dataset = MammographyDataset(split_samples, transform=tfm)
    loader  = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    _, _, probs = predict(model, loader, device)

    # Regrouper par (patient_id, side, classe) -> cle du sein
    breast_probs  = defaultdict(list)
    breast_labels = {}

    for i, s in enumerate(split_samples):
        key = (s["patient_id"], s["side"] or "X", s["classe"])
        breast_probs[key].append(probs[i])
        breast_labels[key] = s["label"]

    y_true_b = []
    y_pred_b = []
    for key, prob_list in breast_probs.items():
        avg_prob = np.mean(prob_list, axis=0)
        y_true_b.append(breast_labels[key])
        y_pred_b.append(int(np.argmax(avg_prob)))

    return {"y_true": np.array(y_true_b), "y_pred": np.array(y_pred_b)}


# ─── Visualisations ───────────────────────────────────────────────────────────

def plot_confusion_matrix(
    y_true   : np.ndarray,
    y_pred   : np.ndarray,
    approach : str,
    subset   : str,
    save_dir : str = RESULTS_DIR,
):
    """Matrice de confusion normalisee (par ligne = par classe reelle)."""
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, data, title in zip(
        axes,
        [cm, cm_norm],
        ["Nombre d'images", "Proportion (par classe reelle)"],
    ):
        sns.heatmap(
            data,
            annot=True,
            fmt=".2f" if data is cm_norm else "d",
            cmap="Blues",
            xticklabels=CLASSES,
            yticklabels=CLASSES,
            ax=ax,
        )
        ax.set_title(f"Approche {approach} — {subset.upper()}\n{title}")
        ax.set_xlabel("Predit")
        ax.set_ylabel("Reel")

    plt.tight_layout()
    path = os.path.join(save_dir, f"confusion_{approach}_{subset}.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Matrice de confusion sauvegardee : {path}")
    return path


def plot_training_curves(history: dict, approach: str, save_dir: str = RESULTS_DIR):
    """Courbes loss et macro-F1 (train et val) au fil des epochs."""
    if not history:
        print(f"  Pas d'historique disponible pour l'approche {approach}.")
        return None

    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4))

    # Loss
    axes[0].plot(epochs, history["train_loss"], label="Train", color="steelblue")
    axes[0].plot(epochs, history["val_loss"],   label="Val",   color="tomato")
    axes[0].set_title(f"Approche {approach} — Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Accuracy
    axes[1].plot(epochs, history["train_acc"], label="Train", color="steelblue")
    axes[1].plot(epochs, history["val_acc"],   label="Val",   color="tomato")
    axes[1].set_title(f"Approche {approach} — Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # Macro-F1
    axes[2].plot(epochs, history["train_f1"], label="Train", color="steelblue")
    axes[2].plot(epochs, history["val_f1"],   label="Val",   color="tomato")
    axes[2].set_title(f"Approche {approach} — Macro-F1")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Macro-F1")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(save_dir, f"curves_{approach}.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Courbes d'entrainement sauvegardees : {path}")
    return path


def plot_comparison_table(
    results: dict,
    save_dir: str = RESULTS_DIR,
):
    """
    Tableau comparatif des trois approches (val et test).
    Sauvegarde un PNG et affiche dans le terminal.
    """
    rows = []
    for approach in ["A", "B", "C"]:
        if approach not in results:
            continue
        for subset in ["val", "test"]:
            if subset not in results[approach]:
                continue
            m = results[approach][subset]
            row = {
                "Approche"   : APPROACH_NAMES[approach],
                "Ensemble"   : subset.upper(),
                "Accuracy"   : f"{m['accuracy']:.4f}",
                "Macro-F1"   : f"{m['macro_f1']:.4f}",
                "Weighted-F1": f"{m['weighted_f1']:.4f}",
            }
            for cls in CLASSES:
                row[f"F1 {cls}"] = f"{m['per_class'][cls]['f1']:.4f}"
            rows.append(row)

    df = pd.DataFrame(rows)
    print("\n" + df.to_string(index=False))

    # Sauvegarde PNG du tableau
    fig, ax = plt.subplots(figsize=(16, len(rows) * 0.6 + 1.5))
    ax.axis("off")
    tbl = ax.table(
        cellText  = df.values,
        colLabels = df.columns,
        cellLoc   = "center",
        loc       = "center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1, 1.5)
    plt.title("Tableau comparatif — Approches A, B, C", fontsize=12, pad=10)
    plt.tight_layout()
    path = os.path.join(save_dir, "comparison_table.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n  Tableau comparatif sauvegarde : {path}")
    return df


# ─── Grad-CAM ────────────────────────────────────────────────────────────────

class GradCAM:
    """
    Grad-CAM (Gradient-weighted Class Activation Mapping).
    Selkoe & Zhou, 2017 — visualise les regions activees pour la prediction.

    Pour SimpleCNN : cible le dernier bloc Conv (features[-3] avant MaxPool).
    Pour EfficientNet-B0 : cible features[-1] (dernier bloc MBConv).

    Limites (documentees) :
      - Resolution limitee par la taille de la feature map (28x28 pour SimpleCNN,
        7x7 apres 5 poolings pour EfficientNet).
      - La superposition sur l'image originale est une approximation bilineaire.
      - Grad-CAM indique ou le modele regarde, pas ce qu'il a appris.
      - Sur des images IRM, l'activation peut correspondre a des artefacts
        plutot qu'a la lesion si le modele n'a pas converge.
    """

    def __init__(self, model: nn.Module, approach: str):
        self.model    = model
        self.approach = approach
        self.hooks    = []
        self._gradients  = None
        self._activations = None
        self._register_hooks()

    def _get_target_layer(self):
        """Renvoie la couche cible selon l'architecture."""
        if self.approach == "A":
            # Dernier Conv du SimpleCNN (avant le AdaptiveAvgPool)
            return self.model.features[-3]   # Conv2d 64->128
        else:
            # Dernier bloc MBConv d'EfficientNet-B0
            return self.model.features[-1]

    def _register_hooks(self):
        layer = self._get_target_layer()

        def save_activation(module, input, output):
            self._activations = output.detach()

        def save_gradient(module, grad_input, grad_output):
            self._gradients = grad_output[0].detach()

        self.hooks.append(layer.register_forward_hook(save_activation))
        self.hooks.append(layer.register_full_backward_hook(save_gradient))

    def remove_hooks(self):
        for h in self.hooks:
            h.remove()

    def generate(
        self,
        img_tensor : torch.Tensor,   # (1, 3, H, W)
        class_idx  : int | None = None,
    ) -> np.ndarray:
        """
        Retourne une heatmap numpy (H, W) normalisee entre 0 et 1.
        class_idx=None -> classe predite.
        """
        self.model.eval()
        self.model.zero_grad()

        output = self.model(img_tensor)                     # (1, C)
        if class_idx is None:
            class_idx = output.argmax(dim=1).item()

        # Retropropagation du score de la classe cible
        score = output[0, class_idx]
        score.backward()

        # Poids = moyenne globale des gradients par canal
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)   # (1, C, 1, 1)
        cam     = (weights * self._activations).sum(dim=1).squeeze()  # (H', W')
        cam     = F.relu(torch.tensor(cam.numpy())).numpy()

        # Upsampling a la taille de l'image d'entree
        h, w = img_tensor.shape[2], img_tensor.shape[3]
        cam_img = Image.fromarray(cam).resize((w, h), Image.BILINEAR)
        cam_np  = np.array(cam_img, dtype=np.float32)

        # Normalisation [0, 1]
        if cam_np.max() > 0:
            cam_np = cam_np / cam_np.max()
        return cam_np, class_idx


def plot_gradcam_examples(
    model        : nn.Module,
    approach     : str,
    split_samples: list[dict],
    mean         : float,
    std          : float,
    device       : torch.device,
    n_per_class  : int = 2,
    save_dir     : str = RESULTS_DIR,
    seed         : int = SEED,
):
    """
    Genere une figure Grad-CAM avec n_per_class exemples corrects
    et n_per_class exemples incorrects par classe.
    """
    import random
    random.seed(seed)
    np.random.seed(seed)

    tfm = get_transforms("test", mean=mean, std=std)

    # Collecter toutes les predictions
    dataset = MammographyDataset(split_samples, transform=tfm)
    loader  = DataLoader(dataset, batch_size=64, shuffle=False)
    y_true, y_pred, _ = predict(model, loader, device)

    # Separer corrects / incorrects par classe
    correct_idx   = {c: [] for c in range(len(CLASSES))}
    incorrect_idx = {c: [] for c in range(len(CLASSES))}
    for i, (yt, yp) in enumerate(zip(y_true, y_pred)):
        if yt == yp:
            correct_idx[yt].append(i)
        else:
            incorrect_idx[yt].append(i)

    gradcam = GradCAM(model, approach)

    # Inverse de la normalisation pour affichage
    inv_mean = -mean / std
    inv_std  = 1.0 / std

    def to_display(tensor_img):
        """Denormalise et convertit en numpy uint8."""
        img = tensor_img.squeeze().numpy()      # (3, H, W)
        img = img[0]                            # canal rouge = gris
        img = img * std + mean                  # denormalisation
        img = np.clip(img * 255, 0, 255).astype(np.uint8)
        return img

    rows = []
    for cls_idx, cls_name in enumerate(CLASSES):
        for label, pool, title_prefix in [
            ("correct",   correct_idx[cls_idx],   "OK"),
            ("incorrect", incorrect_idx[cls_idx], "✗"),
        ]:
            if not pool:
                continue
            chosen = random.sample(pool, min(n_per_class, len(pool)))
            for idx in chosen:
                img_tensor, lbl = dataset[idx]
                img_tensor = img_tensor.unsqueeze(0).to(device)

                cam, pred_cls = gradcam.generate(img_tensor)
                img_np = to_display(img_tensor.cpu())

                rows.append({
                    "img"    : img_np,
                    "cam"    : cam,
                    "true"   : cls_name,
                    "pred"   : CLASSES[pred_cls],
                    "correct": label == "correct",
                    "prefix" : title_prefix,
                })

    gradcam.remove_hooks()

    if not rows:
        print("  Aucun exemple Grad-CAM disponible.")
        return None

    # Figure
    ncols = 4   # paires (image, cam) x 2
    nrows = len(rows)
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 3, nrows * 3.5))
    if nrows == 1:
        axes = axes[np.newaxis, :]

    for r, row in enumerate(rows):
        # Image originale
        axes[r, 0].imshow(row["img"], cmap="gray")
        axes[r, 0].set_title(
            f"{row['prefix']} Reel: {row['true']}", fontsize=8
        )
        axes[r, 0].axis("off")

        # Overlay Grad-CAM sur image
        axes[r, 1].imshow(row["img"], cmap="gray")
        axes[r, 1].imshow(row["cam"], cmap="jet", alpha=0.4)
        axes[r, 1].set_title(f"Predit: {row['pred']}", fontsize=8)
        axes[r, 1].axis("off")

        # Heatmap seule (si colonnes disponibles)
        if ncols >= 3:
            axes[r, 2].imshow(row["cam"], cmap="jet")
            axes[r, 2].set_title("Grad-CAM", fontsize=8)
            axes[r, 2].axis("off")
        if ncols >= 4:
            axes[r, 3].axis("off")   # colonne vide pour aeration

    plt.suptitle(
        f"Grad-CAM — Approche {approach}\n"
        f"OK = correct, ✗ = incorrect | Limites : resolution basse, "
        f"peut refleter des artefacts",
        fontsize=10,
    )
    plt.tight_layout()
    path = os.path.join(save_dir, f"gradcam_{approach}.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Grad-CAM sauvegarde : {path}")
    return path


# ─── Évaluation complete ─────────────────────────────────────────────────────

def evaluate_approach(
    approach      : str,
    dataset_root  : str = "dataset2",
    batch_size    : int = 64,
    gradcam       : bool = False,
    save_dir      : str = RESULTS_DIR,
) -> dict:
    """
    Évalue une approche sur val et test, genere toutes les figures,
    et logue dans MLflow.
    """
    Path(save_dir).mkdir(exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, mean, std, history = load_model(approach)
    model = model.to(device)

    samples       = collect_samples(dataset_root)
    split_samples = load_split(samples)

    results = {}

    mlflow.set_experiment(f"MRI_Classification_Approach_{approach}")
    with mlflow.start_run(run_name=f"evaluate_{approach}"):

        # ── Courbes d'entrainement ────────────────────────────────────────
        fig_curves = plot_training_curves(history, approach, save_dir)
        if fig_curves:
            mlflow.log_artifact(fig_curves)

        # ── Évaluation par image (val et test) ────────────────────────────
        for subset in ["val", "test"]:
            tfm     = get_transforms(subset, mean=mean, std=std)
            dataset = MammographyDataset(split_samples[subset], transform=tfm)
            loader  = DataLoader(dataset, batch_size=batch_size, shuffle=False)

            y_true, y_pred, probs = predict(model, loader, device)
            metrics = compute_metrics(y_true, y_pred)
            print_metrics(metrics, subset, approach)

            results[subset] = metrics

            # Matrice de confusion
            fig_cm = plot_confusion_matrix(y_true, y_pred, approach, subset, save_dir)
            mlflow.log_artifact(fig_cm)

            # Log MLflow
            prefix = f"{subset}_"
            mlflow.log_metrics({
                f"{prefix}accuracy"    : metrics["accuracy"],
                f"{prefix}macro_f1"   : metrics["macro_f1"],
                f"{prefix}weighted_f1": metrics["weighted_f1"],
            })
            for cls, m in metrics["per_class"].items():
                mlflow.log_metrics({
                    f"{prefix}{cls}_f1"       : m["f1"],
                    f"{prefix}{cls}_precision": m["precision"],
                    f"{prefix}{cls}_recall"   : m["recall"],
                })

            # ── Metriques par sein ────────────────────────────────────────
            print(f"\n  -> Metriques par SEIN ({subset.upper()}) :")
            breast = predict_per_breast(
                model, split_samples[subset], mean, std, device, batch_size
            )
            breast_metrics = compute_metrics(breast["y_true"], breast["y_pred"])
            print_metrics(breast_metrics, f"{subset} (sein)", approach)
            results[f"{subset}_breast"] = breast_metrics

            mlflow.log_metrics({
                f"{prefix}breast_macro_f1"   : breast_metrics["macro_f1"],
                f"{prefix}breast_accuracy"   : breast_metrics["accuracy"],
            })

        # ── Grad-CAM ─────────────────────────────────────────────────────
        if gradcam:
            print(f"\n  Generation des Grad-CAM (approche {approach})...")
            fig_gc = plot_gradcam_examples(
                model, approach, split_samples["test"],
                mean, std, device, n_per_class=2, save_dir=save_dir,
            )
            if fig_gc:
                mlflow.log_artifact(fig_gc)

        # Sauvegarde JSON des resultats
        result_path = os.path.join(save_dir, f"results_{approach}.json")
        with open(result_path, "w") as f:
            json.dump(results, f, indent=2)
        mlflow.log_artifact(result_path)

    return results


# ─── Comparaison des trois approches ─────────────────────────────────────────

def compare_approaches(
    dataset_root: str = "dataset2",
    save_dir    : str = RESULTS_DIR,
):
    """
    Charge les resultats des trois approches et genere le tableau comparatif.
    """
    Path(save_dir).mkdir(exist_ok=True)
    all_results = {}

    for approach in ["A", "B", "C"]:
        result_path = os.path.join(save_dir, f"results_{approach}.json")
        if not Path(result_path).exists():
            print(f"  Resultats manquants pour {approach} -> lance evaluate.py --approach {approach}")
            continue
        with open(result_path) as f:
            all_results[approach] = json.load(f)

    if not all_results:
        print("Aucun resultat disponible. Lance d'abord les evaluations individuelles.")
        return

    df = plot_comparison_table(all_results, save_dir)

    # Analyse textuelle automatique
    print("\n─── Analyse comparative ───────────────────────────────────")
    best_approach = max(
        [a for a in all_results if "test" in all_results[a]],
        key=lambda a: all_results[a]["test"]["macro_f1"],
    )
    print(f"  Meilleure approche (macro-F1 test) : {best_approach} — {APPROACH_NAMES[best_approach]}")

    for approach in ["A", "B", "C"]:
        if approach not in all_results or "test" not in all_results[approach]:
            continue
        m = all_results[approach]["test"]
        worst_cls = min(m["per_class"], key=lambda c: m["per_class"][c]["f1"])
        best_cls  = max(m["per_class"], key=lambda c: m["per_class"][c]["f1"])
        print(
            f"  {approach}: meilleure classe={best_cls} "
            f"(F1={m['per_class'][best_cls]['f1']:.3f}), "
            f"pire={worst_cls} (F1={m['per_class'][worst_cls]['f1']:.3f})"
        )

    return df


# ─── Point d'entree ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Évaluation des approches de classification IRM mammaire"
    )
    parser.add_argument("--approach",     choices=["A", "B", "C"],
                        help="Approche a evaluer (obligatoire sauf --compare)")
    parser.add_argument("--compare",      action="store_true",
                        help="Generer le tableau comparatif des 3 approches")
    parser.add_argument("--gradcam",      action="store_true",
                        help="Generer les visualisations Grad-CAM")
    parser.add_argument("--dataset_root", default="dataset2")
    parser.add_argument("--batch_size",   type=int, default=64)
    parser.add_argument("--save_dir",     default=RESULTS_DIR)

    args = parser.parse_args()

    if args.compare:
        compare_approaches(dataset_root=args.dataset_root, save_dir=args.save_dir)
    elif args.approach:
        evaluate_approach(
            approach     = args.approach,
            dataset_root = args.dataset_root,
            batch_size   = args.batch_size,
            gradcam      = args.gradcam,
            save_dir     = args.save_dir,
        )
    else:
        parser.error("Specifie --approach ou --compare.")
