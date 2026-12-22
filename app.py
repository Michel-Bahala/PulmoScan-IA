import io
import json
import tempfile
import time
import uuid
import zipfile
from pathlib import Path

import matplotlib
import numpy as np
import streamlit as st
import tensorflow as tf
import keras
from PIL import Image, ImageDraw

# ============================================================
# 1. CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="PulmoScan AI | Aide à l'imagerie thoracique",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CT_HERO_IMAGE_URL = "CT_Poumo_image.jpeg"

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "pulmoscan_mobilenetv3small_final.keras"
METADATA_PATH = BASE_DIR / "models" / "metadata.json"

IMAGE_SIZE = (224, 224)

DISPLAY_CLASS_LABELS = {
    "Bengin cases": "Bénin",
    "Benign cases": "Bénin",
    "Malignant cases": "Malin",
    "Normal cases": "Normal",
}

# ============================================================
# 2. DESIGN CSS (SOBRE, RAPIDE, COCKPIT COLLÉ)
# ============================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background: #08111f;
        color: #f1f5f9;
    }

    header[data-testid="stHeader"] {
        background: transparent;
    }

    .block-container {
        padding-top: 1.25rem;
        padding-bottom: 2.25rem;
        max-width: 1360px;
    }

    .hero {
        background: linear-gradient(125deg, #10283c, #0c1626);
        border: 1px solid #1e3a50;
        border-radius: 20px;
        padding: 32px;
        margin-bottom: 24px;
    }

    .section-title {
        font-size: 22px;
        font-weight: 700;
        color: #f8fafc;
        margin-top: 12px;
        margin-bottom: 10px;
    }

    .info-card {
        background: #101f30;
        border: 1px solid #21374d;
        padding: 18px;
        border-radius: 14px;
    }

    .metric-card {
        background: #10283c;
        border: 1px solid #24465e;
        padding: 16px 20px;
        border-radius: 14px;
        text-align: center;
        margin-bottom: 12px;
    }

    .metric-card h2 {
        color: #38bdf8;
        font-size: 24px;
        margin: 4px 0;
    }

    .metric-card p {
        color: #cbd5e1;
        font-size: 13px;
        margin: 0;
    }

    .stButton > button {
        background: #0891b2;
        color: #ffffff;
        border: none;
        border-radius: 10px;
        padding: 8px 16px;
        font-weight: 600;
        width: 100%;
        transition: background-color 0.12s ease;
    }

    .stButton > button:hover {
        background: #0e7490;
        color: #ffffff;
    }

    div[data-testid="stFileUploader"] {
        background: #101f30;
        border: 1px dashed #31516c;
        padding: 12px;
        border-radius: 14px;
    }

    /* Barre de contrôle collée à la zone d'images dans le fragment */
    div[data-testid="stVerticalBlock"]:has(> div #ps-cockpit-anchor)
      > div[data-testid="stLayoutWrapper"]:first-of-type {
        position: sticky;
        top: 0;
        z-index: 30;
        background: rgba(8, 17, 31, 0.96);
        backdrop-filter: blur(6px);
        padding: 8px 0 6px 0;
        border-bottom: 1px solid rgba(148, 163, 184, 0.18);
    }

    footer {
        visibility: hidden;
    }

    div[data-testid="stImage"] img {
        max-height: 82vh;
        width: 100% !important;
        min-height: 460px;
        object-fit: contain;
        margin: 0 auto;
        display: block;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# 3. CHARGEMENT DU MODÈLE & MÉTADONNÉES
# ============================================================


@keras.saving.register_keras_serializable(package="PulmoScan")
class CompatibleGlorotUniform(tf.keras.initializers.GlorotUniform):
    def __init__(self, seed=None, input_axes=None, output_axes=None, **kwargs):
        kwargs.pop("input_axes", None)
        kwargs.pop("output_axes", None)
        super().__init__(seed=seed, **kwargs)

    @classmethod
    def from_config(cls, config):
        cfg = dict(config)
        cfg.pop("input_axes", None)
        cfg.pop("output_axes", None)
        return super().from_config(cfg)


@keras.saving.register_keras_serializable(package="PulmoScan")
class CompatibleBatchNormalization(tf.keras.layers.BatchNormalization):
    def __init__(
        self,
        renorm=False,
        renorm_clipping=None,
        renorm_momentum=0.99,
        **kwargs,
    ):
        super().__init__(**kwargs)

    @classmethod
    def from_config(cls, config):
        cfg = dict(config)
        for key in ("renorm", "renorm_clipping", "renorm_momentum"):
            cfg.pop(key, None)
        return super().from_config(cfg)


@keras.saving.register_keras_serializable(package="PulmoScan")
class CompatibleDense(tf.keras.layers.Dense):
    def __init__(self, quantization_config=None, **kwargs):
        super().__init__(**kwargs)

    @classmethod
    def from_config(cls, config):
        cfg = dict(config)
        cfg.pop("quantization_config", None)
        return super().from_config(cfg)


def _clean_keras_config(obj):
    if isinstance(obj, dict):
        cls_name = obj.get("class_name")
        cfg = obj.get("config")
        if isinstance(cfg, dict):
            if cls_name == "GlorotUniform":
                cfg.pop("input_axes", None)
                cfg.pop("output_axes", None)
            elif cls_name == "BatchNormalization":
                for key in ("renorm", "renorm_clipping", "renorm_momentum"):
                    cfg.pop(key, None)
            elif cls_name == "Dense":
                cfg.pop("quantization_config", None)
        for value in obj.values():
            _clean_keras_config(value)
    elif isinstance(obj, list):
        for item in obj:
            _clean_keras_config(item)


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Modèle introuvable : {MODEL_PATH}")

    custom_objects = {
        "GlorotUniform": CompatibleGlorotUniform,
        "glorot_uniform": CompatibleGlorotUniform,
        "CompatibleGlorotUniform": CompatibleGlorotUniform,
        "BatchNormalization": CompatibleBatchNormalization,
        "CompatibleBatchNormalization": CompatibleBatchNormalization,
        "Dense": CompatibleDense,
        "CompatibleDense": CompatibleDense,
    }

    try:
        return tf.keras.models.load_model(
            str(MODEL_PATH),
            compile=False,
            custom_objects=custom_objects,
            safe_mode=False,
        )
    except Exception:
        with tempfile.TemporaryDirectory() as tmpdir:
            cleaned_path = Path(tmpdir) / "model_cleaned.keras"
            with (
                zipfile.ZipFile(MODEL_PATH, "r") as zin,
                zipfile.ZipFile(cleaned_path, "w", zipfile.ZIP_DEFLATED) as zout,
            ):
                for item in zin.infolist():
                    data = zin.read(item.filename)
                    if item.filename == "config.json":
                        cfg = json.loads(data.decode("utf-8"))
                        _clean_keras_config(cfg)
                        data = json.dumps(cfg).encode("utf-8")
                    zout.writestr(item, data)

            return tf.keras.models.load_model(
                str(cleaned_path),
                compile=False,
                custom_objects=custom_objects,
                safe_mode=False,
            )


@st.cache_data
def load_metadata():
    if METADATA_PATH.exists():
        with open(METADATA_PATH, "r", encoding="utf-8") as file:
            return json.load(file)
    return {"classes": ["Bengin cases", "Malignant cases", "Normal cases"]}


def format_class_label(raw_label: str) -> str:
    cleaned = raw_label.strip().lower()
    if "bengin" in cleaned or "benign" in cleaned or "bénin" in cleaned:
        return "Bénin"
    if "malign" in cleaned or "malin" in cleaned:
        return "Malin"
    if "normal" in cleaned:
        return "Normal"
    return DISPLAY_CLASS_LABELS.get(raw_label, raw_label)


# ============================================================
# 4. GRAD-CAM & MASQUAGE ANATOMIQUE SOBRES
# ============================================================


def _find_last_conv_layer(container):
    for layer in reversed(container.layers):
        if isinstance(layer, tf.keras.Model):
            found = _find_last_conv_layer(layer)
            if found is not None:
                return found
        if isinstance(
            layer,
            (
                tf.keras.layers.Conv2D,
                tf.keras.layers.DepthwiseConv2D,
            ),
        ):
            shape = getattr(layer, "output_shape", None)
            if shape is None:
                try:
                    shape = layer.output.shape
                except Exception:
                    shape = None
            if shape is not None and len(shape) == 4:
                return layer
    return None


@st.cache_resource
def load_gradcam_model():
    model = load_model()

    base_model = next(
        (layer for layer in model.layers if isinstance(layer, tf.keras.Model)),
        None,
    )

    if base_model is not None:
        target_layer = _find_last_conv_layer(base_model)
        if target_layer is not None:
            feature_model = tf.keras.Model(
                inputs=base_model.input,
                outputs=[target_layer.output, base_model.output],
            )
            base_index = model.layers.index(base_model)
            classification_layers = model.layers[base_index + 1 :]
            return ("nested", feature_model, classification_layers)

    target_layer = _find_last_conv_layer(model)
    if target_layer is None:
        raise ValueError("Aucune couche convolutive 4D exploitable trouvée.")

    inputs = model.inputs[0] if isinstance(model.inputs, (list, tuple)) else model.inputs
    outputs = model.outputs[0] if isinstance(model.outputs, (list, tuple)) else model.outputs
    grad_model = tf.keras.Model(
        inputs=inputs,
        outputs=[target_layer.output, outputs],
    )
    return ("direct", grad_model, [])


def generate_gradcam(image_array: np.ndarray, class_index: int) -> np.ndarray:
    mode, grad_model, classification_layers = load_gradcam_model()
    image_tensor = tf.convert_to_tensor(image_array, dtype=tf.float32)

    with tf.GradientTape() as tape:
        if mode == "nested":
            conv_outputs, base_outputs = grad_model(image_tensor, training=False)
            predictions = base_outputs
            for layer in classification_layers:
                predictions = layer(predictions, training=False)
        else:
            conv_outputs, predictions = grad_model(image_tensor, training=False)

        tape.watch(conv_outputs)
        class_score = predictions[:, class_index]

    gradients = tape.gradient(class_score, conv_outputs)
    if gradients is None:
        raise ValueError("Gradients indisponibles pour cette couche.")

    pooled_gradients = tf.reduce_mean(gradients, axis=(0, 1, 2))
    heatmap = tf.reduce_sum(conv_outputs[0] * pooled_gradients, axis=-1)
    heatmap = tf.maximum(heatmap, 0)

    max_value = tf.reduce_max(heatmap)
    heatmap = tf.cond(
        max_value > 1e-8,
        lambda: heatmap / max_value,
        lambda: tf.zeros_like(heatmap),
    )
    return heatmap.numpy()


@st.cache_data(show_spinner=False, max_entries=128)
def generate_gradcam_cached(image_bytes: bytes, class_index: int) -> np.ndarray:
    image_array = np.frombuffer(image_bytes, dtype=np.float32).reshape(
        (1, *IMAGE_SIZE, 3)
    )
    return generate_gradcam(image_array, int(class_index))


@st.cache_data(show_spinner=False, max_entries=256)
def create_targeted_gradcam_overlay_cached(
    image_bytes: bytes,
    heatmap_bytes: bytes,
    heatmap_shape: tuple[int, int],
    threshold: float = 0.60,
    alpha: float = 0.35,
) -> Image.Image:
    original_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    original_arr = np.asarray(original_image, dtype=np.float32)

    heatmap = np.frombuffer(heatmap_bytes, dtype=np.float32).reshape(heatmap_shape)
    heatmap_resized = np.asarray(
        Image.fromarray(np.uint8(np.clip(heatmap, 0.0, 1.0) * 255)).resize(
            original_image.size,
            Image.Resampling.BILINEAR,
        ),
        dtype=np.float32,
    ) / 255.0

    # Exclut le fond noir extérieur pour éviter les faux points chauds hors thorax
    gray = np.mean(original_arr, axis=-1)
    foreground_mask = gray > 18.0
    activation_mask = (heatmap_resized >= threshold) & foreground_mask

    # Palette ambre/corail sobre (plus lisible que JET saturé)
    cmap = matplotlib.colormaps["YlOrRd"]
    colored = (cmap(np.clip(heatmap_resized, 0.0, 1.0))[:, :, :3] * 255.0).astype(
        np.float32
    )

    result = original_arr.copy()
    result[activation_mask] = (
        (1.0 - alpha) * original_arr[activation_mask]
        + alpha * colored[activation_mask]
    )
    return Image.fromarray(np.clip(result, 0, 255).astype(np.uint8))


def get_target_coordinates(heatmap: np.ndarray, image_size: tuple[int, int]) -> tuple[int, int]:
    width, height = image_size
    resized = np.asarray(
        Image.fromarray(np.uint8(np.clip(heatmap, 0.0, 1.0) * 255)).resize(
            (width, height),
            Image.Resampling.BILINEAR,
        )
    )
    y, x = np.unravel_index(np.argmax(resized), resized.shape)
    return int(x), int(y)


def draw_target_circle(
    image: Image.Image, center: tuple[int, int], radius: int = 32
) -> Image.Image:
    marked = image.convert("RGB").copy()
    draw = ImageDraw.Draw(marked)
    x, y = center
    red = (239, 68, 68)  # rouge net pour le cercle et le point central
    draw.ellipse((x - radius, y - radius, x + radius, y + radius), outline=red, width=3)
    draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=red)
    return marked


def crop_target_zone(
    image: Image.Image, center: tuple[int, int], zoom_percent: int = 35
) -> Image.Image:
    rgb = image.convert("RGB")
    width, height = rgb.size
    x, y = center
    crop_w = max(16, int(width * zoom_percent / 100))
    crop_h = max(16, int(height * zoom_percent / 100))

    left = max(0, min(x - crop_w // 2, width - crop_w))
    top = max(0, min(y - crop_h // 2, height - crop_h))
    cropped = rgb.crop((left, top, left + crop_w, top + crop_h))
    return cropped.resize((448, 448), Image.Resampling.LANCZOS)


def render_circled_and_zoomed_target(
    base_rgb: Image.Image,
    overlay_rgb: Image.Image,
    heatmap: np.ndarray,
    radius: int = 34,
    zoom_percent: int = 35,
):
    center = get_target_coordinates(heatmap, overlay_rgb.size)
    overlay_circled = draw_target_circle(
        overlay_rgb,
        center,
        radius=radius,
    )
    zoom_target = crop_target_zone(
        overlay_circled,
        center,
        zoom_percent=zoom_percent,
    )
    zoom_raw = crop_target_zone(
        base_rgb,
        center,
        zoom_percent=zoom_percent,
    )
    return center, overlay_circled, zoom_raw, zoom_target


# ============================================================
# 5. CACHE SÉRIE CT & FRAGMENT MULTI-COUPES
# ============================================================


@st.cache_data(show_spinner=False, max_entries=128)
def decode_ct_slice(file_bytes: bytes):
    with Image.open(io.BytesIO(file_bytes)) as image:
        original = image.convert("RGB")

    processed = original.resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
    image_array = np.expand_dims(np.asarray(processed, dtype=np.float32), axis=0)

    buf_orig = io.BytesIO()
    original.save(buf_orig, format="PNG")
    buf_proc = io.BytesIO()
    processed.save(buf_proc, format="PNG")

    return (
        buf_orig.getvalue(),
        buf_proc.getvalue(),
        image_array.tobytes(),
    )


@st.cache_data(show_spinner=False, max_entries=128)
def predict_ct_slice_cached(file_bytes: bytes):
    _, _, array_bytes = decode_ct_slice(file_bytes)
    image_array = np.frombuffer(array_bytes, dtype=np.float32).reshape(
        (1, *IMAGE_SIZE, 3)
    )
    model = load_model()
    predictions = model.predict(image_array, verbose=0)[0]
    pred_idx = int(np.argmax(predictions))
    return predictions, pred_idx


@st.fragment
def viewer_cockpit_fragment(series_items: list[tuple[str, bytes]], class_names: list[str]):
    total_slices = len(series_items)
    st.markdown('<div id="ps-cockpit-anchor"></div>', unsafe_allow_html=True)

    c_slice, c_mode, c_thresh, c_alpha = st.columns([2.2, 1.8, 1.2, 1.2])

    with c_slice:
        if total_slices == 1:
            slice_idx = 0
            st.caption("Coupe 1 / 1 (navigation désactivée)")
        else:
            slice_idx = st.slider(
                "Défilement des coupes",
                min_value=0,
                max_value=total_slices - 1,
                value=st.session_state.get("ct_slice_idx", 0),
                step=1,
                key="ct_slice_idx",
            )

    with c_mode:
        display_mode = st.radio(
            "Affichage",
            ["Côte à côte", "Grad-CAM ciblé", "Coupe brute"],
            horizontal=True,
            key="ct_display_mode",
        )

    with c_thresh:
        threshold = st.slider(
            "Seuil cible",
            min_value=0.20,
            max_value=0.90,
            value=0.60,
            step=0.05,
            key="ct_gradcam_threshold",
        )

    with c_alpha:
        alpha = st.slider(
            "Opacité",
            min_value=0.10,
            max_value=0.70,
            value=0.35,
            step=0.05,
            key="ct_gradcam_alpha",
        )

    c_zoom, c_rad, c_pct = st.columns([1.4, 1.3, 1.3])
    with c_zoom:
        show_zoom = st.toggle(
            "Zoom + cercle cible",
            value=True,
            key="ct_show_zoom",
        )
    with c_rad:
        circle_radius = st.slider(
            "Rayon cercle",
            min_value=16,
            max_value=70,
            value=34,
            step=2,
            key="ct_circle_radius",
        )
    with c_pct:
        zoom_percent = st.slider(
            "Zoom (%)",
            min_value=15,
            max_value=75,
            value=35,
            step=5,
            key="ct_zoom_pct",
        )

    file_name, file_bytes = series_items[slice_idx]
    orig_bytes, proc_bytes, array_bytes = decode_ct_slice(file_bytes)

    try:
        predictions, pred_idx = predict_ct_slice_cached(file_bytes)
        safe_idx = min(pred_idx, len(class_names) - 1)
        raw_class = class_names[safe_idx]
        label_short = format_class_label(raw_class)
        score_pct = float(predictions[safe_idx]) * 100.0

        m1, m2 = st.columns([1.4, 1.0])
        m1.metric("Résultat", label_short)
        m2.metric("Score", f"{score_pct:.1f}%")

        orig_img = Image.open(io.BytesIO(orig_bytes))
        if display_mode == "Coupe brute":
            st.image(orig_img, caption="Coupe CT originale", use_container_width=True)
            return

        heatmap = generate_gradcam_cached(array_bytes, safe_idx).astype(np.float32)
        overlay_img = create_targeted_gradcam_overlay_cached(
            proc_bytes,
            heatmap.tobytes(),
            heatmap.shape,
            threshold=threshold,
            alpha=alpha,
        )

        if show_zoom:
            center, overlay_circled, zoom_raw, zoom_target = (
                render_circled_and_zoomed_target(
                    orig_img,
                    overlay_img,
                    heatmap,
                    radius=circle_radius,
                    zoom_percent=zoom_percent,
                )
            )
            st.caption(
                f"Cible repérée : x={center[0]}, y={center[1]} px "
                f"(zoom {zoom_percent}%)"
            )

            col_l, col_r = st.columns(2)
            col_l.image(orig_img, caption="Coupe CT brute", use_container_width=True)
            col_r.image(
                overlay_circled,
                caption="Zone cible encerclée",
                use_container_width=True,
            )

            z_l, z_r = st.columns(2)
            z_l.image(
                zoom_raw,
                caption="Zoom coupe brute",
                use_container_width=True,
            )
            z_r.image(
                zoom_target,
                caption="Zoom zone cible encerclée",
                use_container_width=True,
            )
        elif display_mode == "Grad-CAM ciblé":
            st.image(
                overlay_img,
                caption="Zone d'attention ciblée",
                use_container_width=True,
            )
        else:
            col_l, col_r = st.columns(2)
            col_l.image(orig_img, caption="Coupe CT brute", use_container_width=True)
            col_r.image(
                overlay_img,
                caption="Zone d'attention ciblée",
                use_container_width=True,
            )

    except Exception as error:
        st.warning("Visualisation ciblée indisponible sur cette coupe.")
        st.caption(f"Détail : {error}")


def render_ct_slice_viewer():
    st.markdown("---")
    st.markdown(
        '<div class="section-title">Visionneur CT — Navigation multi-coupes</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        "Importez plusieurs coupes d'une même série CT pour naviguer sans rechargement complet."
    )

    ct_files = st.file_uploader(
        "Importer les coupes CT",
        type=["png", "jpg", "jpeg"],
        accept_multiple_files=True,
        key="ct_series_uploader",
    )
    if not ct_files:
        return

    ct_files = sorted(ct_files, key=lambda f: f.name.lower())
    series_items = [(f.name, f.getvalue()) for f in ct_files]
    class_names = load_metadata().get(
        "classes", ["Bengin cases", "Malignant cases", "Normal cases"]
    )
    viewer_cockpit_fragment(series_items, class_names)


# ============================================================
# 6. NAVIGATION RAPIDE
# ============================================================

if "page" not in st.session_state:
    st.session_state.page = "Accueil"

if "analysis_result" not in st.session_state:
    st.session_state.analysis_result = None


def set_page(target: str):
    if target == "Analyse CT":
        if not st.session_state.get("patient", {}).get("identity_complete"):
            st.session_state.page = "Identité"
            return
        st.session_state.page = "Analyse"
        return
    st.session_state.page = target


logo_col, nav_col = st.columns([2, 3])
with logo_col:
    st.markdown("## 🩺 PulmoScan AI")

with nav_col:
    nav1, nav2, nav3, nav4 = st.columns(4)
    nav1.button("Accueil", on_click=set_page, args=("Accueil",))
    nav2.button("Identité", on_click=set_page, args=("Identité",))
    nav3.button("Analyse CT", on_click=set_page, args=("Analyse CT",))
    nav4.button("À propos", on_click=set_page, args=("À propos",))

st.markdown("---")

# ============================================================
# 7. PAGE ACCUEIL
# ============================================================

if st.session_state.page == "Accueil":
    hero_left, hero_right = st.columns([1.15, 0.85], gap="large")

    with hero_left:
        st.caption("AIDE À LA REVUE D'IMAGERIE THORACIQUE")
        st.markdown("# Explorez les séries CT thoraciques avec PulmoScan AI")
        st.write(
            "Plateforme d'aide à la visualisation conçue pour parcourir "
            "les coupes CT et mettre en évidence les zones d'attention "
            "associées aux prédictions. Cet outil ne remplace pas le "
            "médecin ; l'interprétation et la décision clinique "
            "reviennent exclusivement aux professionnels de santé."
        )
        st.button("Commencer →", on_click=set_page, args=("Identité",))

    with hero_right:
        if CT_HERO_IMAGE_URL.startswith("http"):
            st.image(CT_HERO_IMAGE_URL, use_container_width=True)
        else:
            local_image = BASE_DIR / CT_HERO_IMAGE_URL
            if local_image.exists():
                st.image(str(local_image), use_container_width=True)
            else:
                st.warning(f"Image d'accueil introuvable : {local_image.name}")

    st.markdown('<div class="section-title">Points clés</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    c1.markdown("### Navigation coupe par coupe\n\nDéfilement fluide dans la série pour comparer les plans anatomiques.")
    c2.markdown("### Zones d'attention ciblées\n\nMise en relief sélective des régions actives au-dessus du seuil choisi.")
    c3.markdown("### Accompagnement clinique\n\nConçu pour appuyer la revue humaine, jamais pour poser un diagnostic seul.")

# ============================================================
# 8. PAGE IDENTITÉ
# ============================================================

elif st.session_state.page == "Identité":
    st.markdown('<div class="section-title">Informations du patient</div>', unsafe_allow_html=True)
    st.write("Renseignez les informations de session avant d'accéder au visionneur CT.")

    patient = st.session_state.get("patient", {})
    if "draft_patient_id" not in st.session_state:
        st.session_state.draft_patient_id = f"PS-{uuid.uuid4().hex[:8].upper()}"

    col1, col2 = st.columns(2)
    with col1:
        full_name = st.text_input("Nom complet", value=patient.get("full_name", ""))
        birth_date = st.date_input("Date de naissance")
    with col2:
        st.text_input(
            "Identifiant patient",
            value=st.session_state.draft_patient_id,
            disabled=True,
        )
        sex = st.selectbox("Sexe", ["", "Féminin", "Masculin", "Autre"])

    consent = st.checkbox(
        "Je confirme que ces informations sont saisies avec autorisation "
        "et seront utilisées uniquement dans le cadre de cette revue."
    )

    if st.button("Continuer vers l'analyse CT", type="primary"):
        if not full_name.strip():
            st.error("Le nom complet est obligatoire.")
        elif not consent:
            st.error("Veuillez confirmer l'autorisation d'utilisation.")
        else:
            st.session_state.patient = {
                "full_name": full_name.strip(),
                "patient_id": st.session_state.draft_patient_id,
                "birth_date": birth_date.isoformat(),
                "sex": sex,
                "identity_complete": True,
            }
            st.session_state.draft_patient_id = f"PS-{uuid.uuid4().hex[:8].upper()}"
            st.session_state.page = "Analyse"
            st.rerun()

# ============================================================
# 9. PAGE ANALYSE
# ============================================================

elif st.session_state.page == "Analyse":
    if not st.session_state.get("patient", {}).get("identity_complete"):
        st.session_state.page = "Identité"
        st.rerun()

    render_ct_slice_viewer()

# ============================================================
# 10. PAGE RÉSULTATS (CONSERVÉE POUR COMPATIBILITÉ)
# ============================================================

elif st.session_state.page == "Résultats":
    result = st.session_state.analysis_result
    if result is None:
        st.warning("Aucun résultat disponible.")
        st.button("Nouvelle analyse", on_click=set_page, args=("Analyse CT",))
    else:
        st.markdown('<div class="section-title">Synthèse de revue</div>', unsafe_allow_html=True)
        label_display = format_class_label(result["predicted_class"])
        confidence = float(result["confidence"]) * 100.0
        st.markdown(
            f"""
            <div class="metric-card">
                <p>INDICATEUR DE REVUE</p>
                <h2>{label_display}</h2>
                <p>Indice de confiance : {confidence:.2f}%</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.info(
            "Cet indicateur sert uniquement d'aide à l'exploration visuelle. "
            "La décision médicale revient aux professionnels de santé."
        )
        if st.button("Retour au visionneur"):
            st.session_state.analysis_result = None
            st.session_state.page = "Analyse"
            st.rerun()

# ============================================================
# 11. PAGE À PROPOS
# ============================================================

elif st.session_state.page == "À propos":
    st.markdown('<div class="section-title">À propos de PulmoScan AI</div>', unsafe_allow_html=True)
    st.write(
        "PulmoScan AI est un outil d'aide à la visualisation d'images CT "
        "thoraciques. Il vise à faciliter la navigation multi-coupes et "
        "l'inspection des régions d'attention afin d'appuyer le travail "
        "des équipes médicales."
    )
    st.warning(
        "Outil d'aide à la revue visuelle : ne remplace pas l'avis d'un "
        "médecin. Le diagnostic et la prise en charge relèvent "
        "exclusivement des professionnels de santé."
    )

# ============================================================
# 12. FOOTER
# ============================================================

st.markdown("---")
st.markdown(
    """
    <div style="text-align:center;padding:16px;color:#94a3b8;">
        <h3 style="color:#38bdf8;margin-bottom:4px;">PulmoScan AI</h3>
        <p style="font-size:13px;margin:0;">
            Outil d'aide à l'exploration d'images CT — La décision clinique revient aux professionnels de santé.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)