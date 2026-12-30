"""
app.py — Application Streamlit pour la classification IRM mammaire.

Fonctionnalités :
  - Chargement d'une image JPEG
  - Choix de l'approche (A, B ou C)
  - Affichage de la classe prédite et des probabilités
  - Visualisation Grad-CAM
  - Avertissement non médical permanent

Lancement :
    streamlit run app.py
"""

import os
import io

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from PIL import Image
import streamlit as st

from data import CLASSES, get_transforms, IMG_SIZE
from train import SimpleCNN, build_efficientnet
from evaluate import GradCAM, load_model

# ─── Configuration de la page ────────────────────────────────────────────────

st.set_page_config(
    page_title="Classification IRM Mammaire",
    page_icon="🩻",
    layout="wide",
)

# ─── Avertissement non médical (affiché en permanence) ───────────────────────

st.error(
    "⚠️ **AVERTISSEMENT — Prototype académique non médical**\n\n"
    "Cette application est un prototype de recherche développé à des fins "
    "pédagogiques uniquement. Elle **ne constitue pas un dispositif médical** "
    "et ne doit **en aucun cas** être utilisée pour le diagnostic, le dépistage "
    "ou toute décision clinique. Tout résultat affiché est expérimental et "
    "potentiellement erroné. Consultez un professionnel de santé qualifié."
)

st.title("🩻 Classification IRM Mammaire — ACR2 / ACR3 / ACR4 / ACR5")
st.markdown(
    "Chargez une image IRM mammaire (JPEG, niveaux de gris) pour obtenir "
    "la prédiction du modèle, les probabilités par classe et la carte d'activation Grad-CAM."
)

# ─── Mise en cache du modèle ─────────────────────────────────────────────────

@st.cache_resource(show_spinner="Chargement du modèle…")
def load_cached_model(approach: str):
    """
    Charge et met en cache le modèle pour éviter de le recharger à chaque interaction.
    Retourne (model, mean, std).
    """
    try:
        model, mean, std, _ = load_model(approach)
        model.eval()
        return model, mean, std
    except FileNotFoundError as e:
        return None, None, str(e)


# ─── Prétraitement d'une image uploadée ──────────────────────────────────────

def preprocess_image(
    img_pil : Image.Image,
    mean    : float,
    std     : float,
) -> torch.Tensor:
    """
    Applique le même pipeline que get_transforms("test") à une image PIL.
    Retourne un tenseur (1, 3, 224, 224).
    """
    tfm = get_transforms("test", mean=mean, std=std)
    tensor = tfm(img_pil.convert("L"))   # (3, 224, 224)
    return tensor.unsqueeze(0)           # (1, 3, 224, 224)


# ─── Prédiction ──────────────────────────────────────────────────────────────

def predict_image(
    model      : torch.nn.Module,
    img_tensor : torch.Tensor,
) -> tuple[int, np.ndarray]:
    """
    Retourne (classe_prédite, probabilités_softmax).
    """
    model.eval()
    with torch.no_grad():
        logits = model(img_tensor)                     # (1, 4)
        probs  = F.softmax(logits, dim=1).squeeze().numpy()  # (4,)
    pred_cls = int(np.argmax(probs))
    return pred_cls, probs


# ─── Génération de la figure Grad-CAM ────────────────────────────────────────

def make_gradcam_figure(
    model      : torch.nn.Module,
    approach   : str,
    img_tensor : torch.Tensor,
    img_gray   : np.ndarray,
    pred_cls   : int,
    mean       : float,
    std        : float,
) -> plt.Figure:
    """
    Génère une figure matplotlib avec 3 panneaux :
      1. Image originale (niveaux de gris)
      2. Overlay Grad-CAM colorisé
      3. Heatmap Grad-CAM seule
    """
    gradcam_obj = GradCAM(model, approach)
    cam, _ = gradcam_obj.generate(img_tensor, class_idx=pred_cls)
    gradcam_obj.remove_hooks()

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    # Image originale
    axes[0].imshow(img_gray, cmap="gray")
    axes[0].set_title("Image originale", fontsize=11)
    axes[0].axis("off")

    # Overlay
    axes[1].imshow(img_gray, cmap="gray")
    axes[1].imshow(cam, cmap="jet", alpha=0.45)
    axes[1].set_title(f"Grad-CAM — Prédit : {CLASSES[pred_cls]}", fontsize=11)
    axes[1].axis("off")

    # Heatmap seule
    im = axes[2].imshow(cam, cmap="jet")
    axes[2].set_title("Carte d'activation", fontsize=11)
    axes[2].axis("off")
    plt.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)

    plt.suptitle(
        "Grad-CAM — Régions influençant la prédiction\n"
        "⚠ Visualisation indicative, non diagnostique",
        fontsize=9, color="gray",
    )
    plt.tight_layout()
    return fig


# ─── Barre latérale ──────────────────────────────────────────────────────────

with st.sidebar:
    st.header("⚙️ Paramètres")

    approach = st.selectbox(
        "Approche",
        options=["A", "B", "C"],
        format_func=lambda x: {
            "A": "A — CNN entraîné de zéro",
            "B": "B — Transfer Learning (EfficientNet-B0)",
            "C": "C — Fine-tuning (EfficientNet-B0)",
        }[x],
        help="Choisir le modèle à utiliser pour la prédiction.",
    )

    show_gradcam = st.checkbox("Afficher Grad-CAM", value=True)

    st.markdown("---")
    st.markdown(
        "**Classes ACR :**\n"
        "- **ACR2** : sein normal / bénin\n"
        "- **ACR3** : probablement bénin\n"
        "- **ACR4** : lésion suspecte\n"
        "- **ACR5** : fortement suspect de malignité"
    )
    st.markdown("---")
    st.caption(
        "Prototype académique — M2 Deep Learning\n"
        "Ne pas utiliser à des fins cliniques."
    )


# ─── Zone principale ─────────────────────────────────────────────────────────

col_upload, col_results = st.columns([1, 2], gap="large")

with col_upload:
    st.subheader("📂 Charger une image")
    uploaded = st.file_uploader(
        "Image IRM (JPEG ou PNG, niveaux de gris)",
        type=["jpg", "jpeg", "png"],
    )

    if uploaded is not None:
        img_pil = Image.open(uploaded).convert("L")
        st.image(img_pil, caption="Image chargée", use_container_width=True)
        st.caption(
            f"Taille originale : {img_pil.size[0]} × {img_pil.size[1]} px | "
            f"Redimensionnée à {IMG_SIZE}×{IMG_SIZE} pour le modèle"
        )

with col_results:
    if uploaded is None:
        st.info("👈 Chargez une image pour obtenir une prédiction.")
    else:
        # Chargement du modèle
        with st.spinner(f"Chargement du modèle {approach}…"):
            model, mean, std = load_cached_model(approach)

        if model is None:
            # mean contient None, std contient le message d'erreur
            st.error(
                f"❌ Modèle {approach} introuvable.\n\n"
                f"{std}\n\n"
                "Lance d'abord : `python train.py --approach " + approach + "`"
            )
        else:
            # Prétraitement et prédiction
            img_tensor = preprocess_image(img_pil, mean, std)
            pred_cls, probs = predict_image(model, img_tensor)

            # ── Résultat principal ────────────────────────────────────────
            st.subheader("📊 Résultat de la prédiction")

            # Carte de couleur par classe
            class_colors = {
                "ACR2": "#2ecc71",   # vert
                "ACR3": "#f1c40f",   # jaune
                "ACR4": "#e67e22",   # orange
                "ACR5": "#e74c3c",   # rouge
            }
            pred_name  = CLASSES[pred_cls]
            confidence = float(probs[pred_cls]) * 100

            st.markdown(
                f"<div style='background-color:{class_colors[pred_name]}22;"
                f"border-left:5px solid {class_colors[pred_name]};"
                f"padding:12px 16px;border-radius:6px;margin-bottom:12px;'>"
                f"<span style='font-size:1.5em;font-weight:bold;'>{pred_name}</span>"
                f"<span style='margin-left:12px;color:gray;'>"
                f"Confiance : {confidence:.1f}%</span>"
                f"</div>",
                unsafe_allow_html=True,
            )

            # ── Probabilités par classe ───────────────────────────────────
            st.markdown("**Probabilités par classe :**")
            for i, (cls, prob) in enumerate(zip(CLASSES, probs)):
                bar_color = class_colors[cls]
                is_pred = (i == pred_cls)
                label = f"**{cls}**" if is_pred else cls
                st.markdown(
                    f"{label} {'← prédit' if is_pred else ''}",
                )
                st.progress(
                    float(prob),
                    text=f"{prob*100:.1f}%",
                )

            # ── Grad-CAM ─────────────────────────────────────────────────
            if show_gradcam:
                st.subheader("🔥 Visualisation Grad-CAM")

                with st.spinner("Calcul de la carte d'activation…"):
                    img_gray_np = np.array(img_pil.resize((IMG_SIZE, IMG_SIZE)))
                    try:
                        fig = make_gradcam_figure(
                            model, approach, img_tensor,
                            img_gray_np, pred_cls, mean, std,
                        )
                        st.pyplot(fig)
                        plt.close(fig)
                    except Exception as e:
                        st.warning(f"Grad-CAM indisponible : {e}")

                st.caption(
                    "**Limites du Grad-CAM :** "
                    "La résolution de la carte est limitée par la taille de la feature map "
                    f"({28 if approach == 'A' else 7}×{28 if approach == 'A' else 7} px avant upsampling). "
                    "Les zones activées indiquent où le modèle concentre son attention, "
                    "pas nécessairement la localisation de la lésion. "
                    "Sur des images IRM à faible intensité, les activations peuvent "
                    "correspondre à des artefacts ou au contour du sein."
                )

            # ── Avertissement redondant sous les résultats ────────────────
            st.warning(
                "🔬 Ces résultats sont produits par un modèle expérimental entraîné "
                "sur un petit dataset académique. Ils ne constituent pas un avis médical."
            )
