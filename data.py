"""
data.py — Parsing, split et transformations pour la classification IRM mammaire.

Format des fichiers : ACR{classe}_{id_raw}_{phase}_{index}.jpg
  - classe  : 2, 3, 4 ou 5  -> labels 0, 1, 2, 3
  - id_raw  : identifiant patiente, ex. "11", "10d", "10g"
  - phase   : W0 a W7 (phase temporelle de l'acquisition dynamique)
  - index   : indice de coupe apres pretraitement

Regle de split : par patiente (ID numerique pur, sans suffixe d/g).
  -> "10d" et "10g" appartiennent a la patiente "10" et restent dans le meme
    ensemble, pour eviter tout data leakage inter-sein.
  -> Une meme patiente peut apparaitre dans plusieurs classes (seins distincts) :
    ce n'est pas une fuite, c'est une realite clinique.
"""

import os
import re
import json
import random
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from sklearn.model_selection import train_test_split

# ─── Constantes ──────────────────────────────────────────────────────────────

CLASSES      = ["ACR2", "ACR3", "ACR4", "ACR5"]
LABEL_MAP    = {cls: i for i, cls in enumerate(CLASSES)}   # ACR2->0, ..., ACR5->3
IMG_SIZE     = 224        # taille cible (carre) pour tous les modeles
SEED         = 42
SPLIT_FILE   = "split.json"  # sauvegarde a la racine du projet

# ─── Parsing ─────────────────────────────────────────────────────────────────

def parse_filename(filepath: str) -> dict:
    """
    Extrait les metadonnees d'un chemin d'image.

    Retourne un dict avec :
      path, classe, label, id_raw, patient_id (numerique pur), side, phase, index
    """
    name = Path(filepath).stem                        # ex. "ACR3_10d_W5_3"
    parts = name.split("_")

    if len(parts) < 4:
        raise ValueError(f"Nom de fichier inattendu : {filepath}")

    classe   = parts[0]                               # "ACR3"
    id_raw   = parts[1]                               # "10d", "11", "72"
    phase    = parts[2]                               # "W5"
    index    = int(parts[3])                          # 3

    # ID numerique pur : on retire le suffixe lateral d/g
    patient_id = re.sub(r"[dg]$", "", id_raw)         # "10d" -> "10"

    # Cote : d=droit, g=gauche, None si absent
    m = re.search(r"([dg])$", id_raw)
    side = m.group(1) if m else None

    if classe not in LABEL_MAP:
        raise ValueError(f"Classe inconnue : {classe}")

    return {
        "path"       : filepath,
        "classe"     : classe,
        "label"      : LABEL_MAP[classe],
        "id_raw"     : id_raw,
        "patient_id" : patient_id,
        "side"       : side,
        "phase"      : phase,
        "index"      : index,
    }


def collect_samples(dataset_root: str) -> list[dict]:
    """
    Parcourt dataset_root/ACR{2,3,4,5}/ et renvoie la liste de tous les samples.
    """
    samples = []
    root = Path(dataset_root)
    for cls in CLASSES:
        folder = root / cls
        if not folder.exists():
            raise FileNotFoundError(f"Dossier introuvable : {folder}")
        for img_path in sorted(folder.glob("*.jpg")):
            samples.append(parse_filename(str(img_path)))
    return samples


# ─── Split Train / Validation / Test ─────────────────────────────────────────

def make_split(
    samples: list[dict],
    val_ratio : float = 0.15,
    test_ratio: float = 0.15,
    seed      : int   = SEED,
    save_path : str   = SPLIT_FILE,
) -> dict[str, list[dict]]:
    """
    Divise les samples en train/val/test en regroupant par patient_id.

    Strategie :
      1. Collecter les patient_ids uniques.
      2. Stratifier selon la distribution de classes dominante par patiente
         (approximation, car une patiente peut avoir plusieurs classes).
      3. Sauvegarder les IDs dans split.json pour reproductibilite.
      4. Verifier par assert qu'aucun patient n'est dans deux ensembles.
    """
    random.seed(seed)
    np.random.seed(seed)

    # Regrouper les images par patient_id
    patient_to_samples = defaultdict(list)
    for s in samples:
        patient_to_samples[s["patient_id"]].append(s)

    patient_ids = sorted(patient_to_samples.keys())

    # Label de stratification : classe majoritaire de la patiente
    # (sert uniquement a equilibrer le split, pas au modele)
    def dominant_label(pid):
        labels = [s["label"] for s in patient_to_samples[pid]]
        return max(set(labels), key=labels.count)

    strat = [dominant_label(pid) for pid in patient_ids]

    # Premier decoupage : train vs (val + test)
    # On tente la stratification ; si une classe est trop peu representee
    # (< 2 patientes dans val+test), on bascule sans stratification.
    val_test_ratio = val_ratio + test_ratio
    try:
        train_ids, valtest_ids, _, valtest_strat = train_test_split(
            patient_ids, strat,
            test_size    = val_test_ratio,
            stratify     = strat,
            random_state = seed,
        )
    except ValueError:
        print("⚠ Stratification impossible (classes trop rares) -> split aleatoire simple.")
        train_ids, valtest_ids, _, valtest_strat = train_test_split(
            patient_ids, strat,
            test_size    = val_test_ratio,
            stratify     = None,
            random_state = seed,
        )

    # Second decoupage : val vs test, dans la proportion relative correcte
    relative_test = test_ratio / val_test_ratio
    try:
        val_ids, test_ids = train_test_split(
            valtest_ids,
            test_size    = relative_test,
            stratify     = valtest_strat,
            random_state = seed,
        )
    except ValueError:
        val_ids, test_ids = train_test_split(
            valtest_ids,
            test_size    = relative_test,
            stratify     = None,
            random_state = seed,
        )

    # ── Assert anti-fuite ────────────────────────────────────────────────────
    assert len(set(train_ids) & set(val_ids))  == 0, "FUITE train/val !"
    assert len(set(train_ids) & set(test_ids)) == 0, "FUITE train/test !"
    assert len(set(val_ids)   & set(test_ids)) == 0, "FUITE val/test !"

    # Construire les listes de samples
    id_to_split = {}
    for pid in train_ids : id_to_split[pid] = "train"
    for pid in val_ids   : id_to_split[pid] = "val"
    for pid in test_ids  : id_to_split[pid] = "test"

    split_samples = {"train": [], "val": [], "test": []}
    for s in samples:
        split_samples[id_to_split[s["patient_id"]]].append(s)

    # Sauvegarder les IDs (pas les chemins) pour reproductibilite
    split_ids = {
        "train" : train_ids,
        "val"   : val_ids,
        "test"  : test_ids,
        "seed"  : seed,
    }
    with open(save_path, "w") as f:
        json.dump(split_ids, f, indent=2)

    _print_split_stats(split_samples)
    return split_samples


def load_split(
    samples   : list[dict],
    load_path : str = SPLIT_FILE,
) -> dict[str, list[dict]]:
    """
    Recharge un split existant depuis split.json.
    Garantit la meme partition pour les trois approches.
    """
    with open(load_path) as f:
        split_ids = json.load(f)

    id_to_split = {}
    for pid in split_ids["train"] : id_to_split[pid] = "train"
    for pid in split_ids["val"]   : id_to_split[pid] = "val"
    for pid in split_ids["test"]  : id_to_split[pid] = "test"

    # Assert anti-fuite
    train_set = set(split_ids["train"])
    val_set   = set(split_ids["val"])
    test_set  = set(split_ids["test"])
    assert len(train_set & val_set)  == 0
    assert len(train_set & test_set) == 0
    assert len(val_set   & test_set) == 0

    split_samples = {"train": [], "val": [], "test": []}
    for s in samples:
        subset = id_to_split.get(s["patient_id"])
        if subset:
            split_samples[subset].append(s)

    _print_split_stats(split_samples)
    return split_samples


def _print_split_stats(split_samples: dict):
    """Affiche la distribution des images par ensemble et par classe."""
    print(f"\n{'Ensemble':<8} {'Total':>7}  " + "  ".join(f"{c:>6}" for c in CLASSES))
    print("-" * 50)
    for subset in ["train", "val", "test"]:
        s = split_samples[subset]
        total = len(s)
        per_cls = [sum(1 for x in s if x["classe"] == c) for c in CLASSES]
        print(f"{subset:<8} {total:>7}  " + "  ".join(f"{n:>6}" for n in per_cls))
    print()


# ─── Transformations ─────────────────────────────────────────────────────────

def get_transforms(subset: str, mean: float = 0.5, std: float = 0.5):
    """
    Retourne les transformations torchvision pour train, val ou test.

    Choix d'augmentation (train uniquement) :
      - RandomHorizontalFlip : un sein peut etre a gauche ou a droite.
      - RandomRotation(±10°) : legeres variations d'orientation.
      - RandomAffine(shear) : deformations legeres realistes en IRM.
      - ColorJitter (brightness/contrast) : variabilite d'intensite inter-scanner.
    On evite les flips verticaux (l'anatomie mammaire a un sens haut/bas)
    et les deformations trop agressives (risque de supprimer l'information).

    Les images sont en niveaux de gris (mode L) -> on les convertit en RGB
    pour etre compatibles avec les backbones ImageNet (3 canaux).
    La normalisation utilise mean/std calcules sur le train (voir compute_stats).
    """
    base = [
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.Grayscale(num_output_channels=3),  # L -> RGB (3 canaux identiques)
    ]

    if subset == "train":
        aug = [
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.RandomAffine(degrees=0, shear=5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
        ]
    else:
        aug = []

    end = [
        transforms.ToTensor(),
        transforms.Normalize(mean=[mean, mean, mean],
                             std=[std,  std,  std]),
    ]

    return transforms.Compose(base + aug + end)


def compute_train_stats(train_samples: list[dict]) -> tuple[float, float]:
    """
    Calcule la moyenne et l'ecart-type des pixels sur le jeu d'entrainement.
    Utilise pour normaliser les trois ensembles.
    Calcul par mini-batches pour eviter de tout charger en memoire.
    """
    print("Calcul des statistiques de normalisation sur le train...")
    pixel_sum  = 0.0
    pixel_sq   = 0.0
    n_pixels   = 0

    resize = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),   # -> [0, 1], shape (1, H, W)
    ])

    for s in train_samples:
        img = Image.open(s["path"]).convert("L")
        t   = resize(img)                              # (1, 224, 224)
        pixel_sum += t.sum().item()
        pixel_sq  += (t ** 2).sum().item()
        n_pixels  += t.numel()

    mean = pixel_sum / n_pixels
    std  = (pixel_sq / n_pixels - mean ** 2) ** 0.5
    print(f"  mean={mean:.4f}, std={std:.4f}")
    return mean, std


# ─── Dataset PyTorch ─────────────────────────────────────────────────────────

class MammographyDataset(Dataset):
    """
    Dataset PyTorch pour les images IRM mammaires.

    Parametres
    ----------
    samples   : liste de dicts issus de parse_filename
    transform : pipeline torchvision (get_transforms)
    """

    def __init__(self, samples: list[dict], transform=None):
        self.samples   = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s   = self.samples[idx]
        img = Image.open(s["path"]).convert("L")   # niveaux de gris
        if self.transform:
            img = self.transform(img)
        return img, s["label"]

    def get_meta(self, idx) -> dict:
        """Retourne les metadonnees du sample sans charger l'image."""
        return self.samples[idx]


# ─── Poids de classes ─────────────────────────────────────────────────────────

def compute_class_weights(train_samples: list[dict]) -> torch.Tensor:
    """
    Calcule les poids inversement proportionnels a la frequence de chaque classe
    dans le jeu d'entrainement.
    Utilise dans la loss (CrossEntropyLoss(weight=...)) pour gerer le desequilibre.
    Calcule sur le train uniquement.
    """
    counts = np.zeros(len(CLASSES))
    for s in train_samples:
        counts[s["label"]] += 1

    # Poids = total / (nb_classes * nb_samples_de_la_classe)
    weights = len(train_samples) / (len(CLASSES) * counts)
    weights_tensor = torch.tensor(weights, dtype=torch.float32)
    print("Poids de classes :", {c: f"{w:.3f}" for c, w in zip(CLASSES, weights)})
    return weights_tensor


# ─── DataLoaders ─────────────────────────────────────────────────────────────

def get_dataloaders(
    dataset_root : str,
    batch_size   : int   = 32,
    num_workers  : int   = 0,
    force_new_split: bool = False,
) -> tuple[dict, dict, torch.Tensor, tuple[float, float]]:
    """
    Point d'entree principal : construit ou recharge le split, calcule les stats,
    et retourne les DataLoaders prets a l'emploi.

    Retourne
    --------
    loaders       : dict {"train": DataLoader, "val": DataLoader, "test": DataLoader}
    split_samples : dict {"train": [...], "val": [...], "test": [...]}
    class_weights : Tensor de poids pour la loss
    (mean, std)   : statistiques de normalisation du train
    """
    samples = collect_samples(dataset_root)
    print(f"Total images : {len(samples)}")

    # Split : nouveau ou recharge
    if force_new_split or not Path(SPLIT_FILE).exists():
        split_samples = make_split(samples)
    else:
        print(f"Chargement du split existant depuis {SPLIT_FILE}")
        split_samples = load_split(samples)

    # Stats de normalisation (train uniquement)
    mean, std = compute_train_stats(split_samples["train"])

    # Poids de classes (train uniquement)
    class_weights = compute_class_weights(split_samples["train"])

    # Datasets et DataLoaders
    loaders = {}
    for subset in ["train", "val", "test"]:
        tfm     = get_transforms(subset, mean=mean, std=std)
        dataset = MammographyDataset(split_samples[subset], transform=tfm)
        shuffle = (subset == "train")
        loaders[subset] = DataLoader(
            dataset,
            batch_size  = batch_size,
            shuffle     = shuffle,
            num_workers = num_workers,
            pin_memory  = True,
        )

    return loaders, split_samples, class_weights, (mean, std)


# ─── Test rapide ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    root = sys.argv[1] if len(sys.argv) > 1 else "dataset2"

    loaders, split_samples, class_weights, (mean, std) = get_dataloaders(
        dataset_root    = root,
        batch_size      = 32,
        force_new_split = True,
    )

    # Verification d'un batch
    imgs, labels = next(iter(loaders["train"]))
    print(f"\nBatch test -> images: {imgs.shape}, labels: {labels.shape}")
    print(f"Min/Max pixel normalise : {imgs.min():.3f} / {imgs.max():.3f}")
    print(f"Poids de classes : {class_weights}")
