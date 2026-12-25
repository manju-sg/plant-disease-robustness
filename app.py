from __future__ import annotations

import re
from io import BytesIO
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image
from torchvision import transforms

from src.modeling import build_model


PROJECT_ROOT = Path(__file__).resolve().parent
CHECKPOINTS = {
    "Robust model": PROJECT_ROOT / "runs" / "robust" / "best.pt",
    "Baseline model": PROJECT_ROOT / "runs" / "baseline" / "best.pt",
}

CLASS_DESCRIPTIONS = {
    "Apple___Apple_scab": "Fungal disease causing olive, brown, or dark scabby lesions on apple leaves and fruit.",
    "Apple___Black_rot": "Fungal disease associated with dark leaf spots and black rot symptoms on apple tissue.",
    "Apple___Cedar_apple_rust": "Rust disease that produces yellow-orange leaf spots, often with darker structures underneath.",
    "Apple___healthy": "Apple leaf with no visible disease symptoms in the supported training categories.",
    "Background_without_leaves": "Image containing mostly background or no clearly visible leaf.",
    "Blueberry___healthy": "Blueberry leaf with no visible disease symptoms in the supported training categories.",
    "Cherry___Powdery_mildew": "Powdery mildew class characterized by pale, powder-like fungal growth on leaf surfaces.",
    "Cherry___healthy": "Cherry leaf with no visible disease symptoms in the supported training categories.",
    "Corn___Cercospora_leaf_spot Gray_leaf_spot": "Gray leaf spot class showing narrow gray or tan lesions that can expand across corn leaves.",
    "Corn___Common_rust": "Corn rust class associated with small reddish-brown to rust-colored pustules on leaves.",
    "Corn___Northern_Leaf_Blight": "Northern leaf blight class associated with elongated gray-green or tan lesions on corn leaves.",
    "Corn___healthy": "Corn leaf with no visible disease symptoms in the supported training categories.",
    "Grape___Black_rot": "Black rot class associated with brown or reddish leaf lesions and dark fungal structures.",
    "Grape___Esca_(Black_Measles)": "Esca or black measles class associated with mottled leaf discoloration and characteristic dark lesions.",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": "Grape leaf blight class associated with brown or dark irregular leaf spots.",
    "Grape___healthy": "Grape leaf with no visible disease symptoms in the supported training categories.",
    "Orange___Haunglongbing_(Citrus_greening)": "Citrus greening class associated with uneven leaf yellowing and green veins.",
    "Peach___Bacterial_spot": "Bacterial spot class associated with small dark lesions that may enlarge or form holes in peach leaves.",
    "Peach___healthy": "Peach leaf with no visible disease symptoms in the supported training categories.",
    "Pepper,_bell___Bacterial_spot": "Bacterial spot class associated with small dark or water-soaked lesions on bell pepper leaves.",
    "Pepper,_bell___healthy": "Bell pepper leaf with no visible disease symptoms in the supported training categories.",
    "Potato___Early_blight": "Early blight class associated with brown target-like lesions, often with concentric rings.",
    "Potato___Late_blight": "Late blight class associated with irregular dark lesions that can rapidly spread over potato leaves.",
    "Potato___healthy": "Potato leaf with no visible disease symptoms in the supported training categories.",
    "Raspberry___healthy": "Raspberry leaf with no visible disease symptoms in the supported training categories.",
    "Soybean___healthy": "Soybean leaf with no visible disease symptoms in the supported training categories.",
    "Squash___Powdery_mildew": "Powdery mildew class characterized by white powder-like growth on squash leaf surfaces.",
    "Strawberry___Leaf_scorch": "Leaf scorch class associated with dark purple, brown, or scorched-looking spots on strawberry leaves.",
    "Strawberry___healthy": "Strawberry leaf with no visible disease symptoms in the supported training categories.",
    "Tomato___Bacterial_spot": "Bacterial spot class associated with small dark lesions on tomato leaves and stems.",
    "Tomato___Early_blight": "Early blight class associated with brown target-like lesions and yellowing around older leaf tissue.",
    "Tomato___Late_blight": "Late blight class associated with irregular dark, water-soaked lesions on tomato leaves.",
    "Tomato___Leaf_Mold": "Leaf mold class associated with yellow areas above the leaf and olive or gray fungal growth below.",
    "Tomato___Septoria_leaf_spot": "Septoria leaf spot class associated with many small circular spots, often with pale centers.",
    "Tomato___Spider_mites Two-spotted_spider_mite": "Two-spotted spider mite class associated with stippling, bronzing, and fine webbing on leaves.",
    "Tomato___Target_Spot": "Target spot class associated with circular brown lesions that may show concentric rings.",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": "Viral disease class associated with yellowing, upward leaf curling, and reduced leaf growth.",
    "Tomato___Tomato_mosaic_virus": "Viral disease class associated with mottled light and dark green mosaic patterns on leaves.",
    "Tomato___healthy": "Tomato leaf with no visible disease symptoms in the supported training categories.",
}


st.set_page_config(
    page_title="PlantGuard | Plant Disease Classification",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp { background: #f5f8f6; }
    [data-testid="stHeader"] { background: rgba(255, 255, 255, 0.94); }
    [data-testid="stSidebar"] { background: #ffffff; border-right: 1px solid #e1e9e3; }
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
    .block-container { padding-top: 1.8rem; padding-bottom: 2rem; max-width: 1240px; }
    .hero { background: linear-gradient(115deg, #e1f4e6 0%, #f8fcf9 55%, #d7efe0 100%);
            border: 1px solid #c3e2cc; border-radius: 24px; padding: 2rem 2.2rem;
            box-shadow: 0 12px 30px rgba(38, 92, 56, 0.08); }
    .hero-kicker { color: #2f855a; font-size: 0.76rem; font-weight: 800;
                   letter-spacing: 0.14em; text-transform: uppercase; }
    .hero-title { color: #123c2a; font-size: 3rem; line-height: 1.05; font-weight: 850;
                  margin-top: 0.35rem; }
    .hero-subtitle { color: #526b5b; font-size: 1.08rem; margin-top: 0.55rem; max-width: 650px; }
    .hero-pills { margin-top: 1.2rem; display: flex; gap: 0.55rem; flex-wrap: wrap; }
    .hero-pill { background: rgba(255,255,255,0.72); border: 1px solid #c5e2cd;
                 color: #276749; border-radius: 999px; padding: 0.35rem 0.7rem;
                 font-size: 0.78rem; font-weight: 700; }
    .section-title { color: #173b2a; font-size: 1.25rem; font-weight: 750; margin: 0.2rem 0; }
    .section-caption { color: #6b7c71; font-size: 0.9rem; }
    [data-testid="stFileUploaderDropzone"] { background: #fbfefc; border: 2px dashed #a8cfb3;
                                                border-radius: 18px; padding: 1.1rem; }
    [data-testid="stFileUploaderDropzone"]:hover { border-color: #2f855a; background: #f1faf3; }
    [data-testid="stMetric"] { background: #ffffff; border: 1px solid #e3ebe5;
                                border-radius: 14px; padding: 0.75rem 0.9rem; }
    .prediction-card { background: linear-gradient(135deg, #effaf1, #e1f3e7);
                       border: 1px solid #b7ddc2; border-radius: 16px; padding: 1.25rem;
                       margin: 0.5rem 0 1rem 0; }
    .prediction-label { color: #52705d; font-size: 0.85rem; text-transform: uppercase;
                        letter-spacing: 0.08em; font-weight: 700; }
    .prediction-name { color: #123c2a; font-size: 1.65rem; font-weight: 750; margin-top: 0.25rem; }
    .info-card { background: #ffffff; border: 1px solid #e3ebe5; border-radius: 14px;
                 padding: 1rem 1.1rem; color: #44574b; }
    .confidence-note { color: #65756b; font-size: 0.83rem; margin-top: 0.55rem; }
    .explain-card { background: linear-gradient(135deg, #f6f2ff, #ffffff);
                    border: 1px solid #ded4f4; border-radius: 16px; padding: 1rem 1.15rem;
                    color: #4a4260; }
    .explain-title { color: #463a68; font-size: 1.1rem; font-weight: 750; }
    .heatmap-note { color: #6c6680; font-size: 0.84rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


def format_class_name(raw_label: str) -> str:
    """Convert dataset labels into presentation-ready plant/disease names."""
    cleaned = re.sub(r"\\([_()])", r"\1", raw_label).replace("\\", "")
    if cleaned.lower().startswith("background"):
        return "Background / No Visible Leaf"

    if "___" not in cleaned:
        return cleaned.replace("_", " ").strip().title()

    plant, disease = cleaned.split("___", maxsplit=1)
    plant = plant.replace("_", " ").strip()
    plant = {"Pepper, bell": "Bell Pepper"}.get(plant, plant)
    disease = disease.replace("_", " ").strip()
    disease = re.sub(r"\s+", " ", disease)
    disease = disease.replace("Cercospora leaf spot Gray leaf spot", "Cercospora Leaf Spot (Gray Leaf Spot)")
    disease = disease.replace("Two-spotted spider mite", "Two-Spotted Spider Mite")
    disease = disease.replace("Haunglongbing (Citrus greening)", "Haunglongbing (Citrus Greening)")

    if disease.lower() == "healthy":
        disease = "Healthy Leaf"
    else:
        disease = disease.title()

    return f"{plant.title()} — {disease}"


def class_description(raw_label: str) -> str:
    return CLASS_DESCRIPTIONS.get(
        raw_label,
        "A supported plant/disease category learned from the training dataset.",
    )


@st.cache_data(show_spinner=False)
def checkpoint_metadata(checkpoint_path: str):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    return {
        "class_names": checkpoint["class_names"],
        "model": checkpoint["model"],
        "image_size": checkpoint["image_size"],
    }


@st.cache_resource(show_spinner="Loading the trained model…")
def load_model(checkpoint_path: str):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    class_names = checkpoint["class_names"]
    model = build_model(checkpoint["model"], len(class_names), pretrained=False)
    model.load_state_dict(checkpoint["model_state"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    return model, checkpoint, class_names, device


def predict(image: Image.Image, model, checkpoint, class_names, device):
    transform = transforms.Compose(
        [
            transforms.Resize((checkpoint["image_size"], checkpoint["image_size"])),
            transforms.ToTensor(),
            transforms.Normalize(checkpoint["mean"], checkpoint["std"]),
        ]
    )
    tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)
    with torch.inference_mode():
        probabilities = model(tensor).softmax(dim=1)[0]
    values, indices = probabilities.topk(min(5, len(class_names)))
    return [(class_names[i], float(v)) for v, i in zip(values.cpu(), indices.cpu())]


def gradcam_target_layer(model, model_name):
    if model_name == "resnet18":
        return model.layer4[-1]
    if model_name == "mobilenet_v3_small":
        return model.features[-1]
    if model_name == "efficientnet_b0":
        return model.features[-1]
    raise ValueError(f"Grad-CAM is not configured for {model_name}.")


def generate_gradcam(image: Image.Image, model, checkpoint, class_index: int, device):
    """Return a Grad-CAM overlay and heatmap for the selected class."""
    transform = transforms.Compose(
        [
            transforms.Resize((checkpoint["image_size"], checkpoint["image_size"])),
            transforms.ToTensor(),
            transforms.Normalize(checkpoint["mean"], checkpoint["std"]),
        ]
    )
    original = image.convert("RGB")
    tensor = transform(original).unsqueeze(0).to(device)
    layer = gradcam_target_layer(model, checkpoint["model"])
    activations = []
    gradients = []

    def forward_hook(_, __, output):
        activations.append(output)

    def backward_hook(_, __, grad_output):
        gradients.append(grad_output[0])

    forward_handle = layer.register_forward_hook(forward_hook)
    backward_handle = layer.register_full_backward_hook(backward_hook)
    try:
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = model(tensor)
            logits[0, class_index].backward()
        weights = gradients[0].mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * activations[0]).sum(dim=1, keepdim=True))
        cam = torch.nn.functional.interpolate(
            cam,
            size=original.size[::-1],
            mode="bilinear",
            align_corners=False,
        )[0, 0]
        cam = cam.detach().cpu().numpy()
    finally:
        forward_handle.remove()
        backward_handle.remove()
        model.zero_grad(set_to_none=True)

    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    heat = np.zeros((*cam.shape, 3), dtype=np.uint8)
    heat[..., 0] = (255 * cam).astype(np.uint8)
    heat[..., 1] = (255 * (1 - np.abs(cam - 0.5) * 2)).astype(np.uint8)
    heat[..., 2] = (255 * (1 - cam)).astype(np.uint8)
    heat_image = Image.fromarray(heat, mode="RGB")
    overlay = Image.blend(original, heat_image, alpha=0.42)
    return overlay, heat_image


def image_bytes(image: Image.Image, image_format: str = "PNG") -> bytes:
    buffer = BytesIO()
    image.save(buffer, format=image_format)
    return buffer.getvalue()


st.markdown(
    '<div class="hero">'
    '<div class="hero-kicker">Intelligent leaf analysis</div>'
    '<div class="hero-title">🌿 PlantGuard</div>'
    '<div class="hero-subtitle">Robust plant disease classification under real-world conditions. '
    'Upload a leaf image and receive an interpretable prediction in seconds.</div>'
    '<div class="hero-pills"><span class="hero-pill">39 supported classes</span>'
    '<span class="hero-pill">Robust ResNet-18</span><span class="hero-pill">GPU accelerated</span></div>'
    '</div>',
    unsafe_allow_html=True,
)
st.write("")
stat1, stat2, stat3, stat4 = st.columns(4)
stat1.metric("Supported classes", "39")
stat2.metric("Training images", "55,448")
stat3.metric("Robust source F1", "99.40%")
stat4.metric("PlantDoc test images", "236")
st.divider()


with st.sidebar:
    st.markdown("## PlantGuard")
    st.caption("Plant disease classification workspace")
    st.divider()
    st.header("Model settings")
    model_label = st.selectbox("Choose classifier", list(CHECKPOINTS), index=0)
    checkpoint_path = CHECKPOINTS[model_label]

    if checkpoint_path.exists():
        metadata = checkpoint_metadata(str(checkpoint_path))
        st.success("Model checkpoint ready")
        st.caption(f"Architecture: {metadata['model']} · Classes: {len(metadata['class_names'])}")
    else:
        metadata = None
        st.error(f"Missing checkpoint: {checkpoint_path}")

    st.divider()
    st.subheader("Supported classes")
    st.caption("The model predicts only the classes below.")
    if metadata:
        supported = [format_class_name(name) for name in metadata["class_names"]]
        guide_text = "\n\n".join(
            f"{format_class_name(raw)}\n{class_description(raw)}"
            for raw in metadata["class_names"]
        )
        st.download_button(
            "Download class guide",
            guide_text,
            file_name="plantguard_class_guide.txt",
            mime="text/plain",
            use_container_width=True,
        )
        with st.expander("View all supported classes"):
            for raw, name in zip(metadata["class_names"], supported):
                st.markdown(f"**{name}**")
                st.caption(class_description(raw))

        selected_class = st.selectbox("Explore a class description", supported)
        selected_index = supported.index(selected_class)
        selected_raw = metadata["class_names"][selected_index]
        st.markdown(f"**{selected_class}**")
        st.caption(class_description(selected_raw))

    st.divider()
    st.info(
        "Research model: the robust checkpoint uses class-balanced loss and real-world "
        "augmentation. It is intended for experimentation, not medical or agricultural advice."
    )


st.markdown('<div class="section-title">Analyze a leaf</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-caption">Choose the trained model, then upload a clear image with the leaf and symptoms in focus.</div>',
    unsafe_allow_html=True,
)
left, right = st.columns([1.35, 1], gap="large")
with left:
    with st.container(border=True):
        uploaded_file = st.file_uploader(
            "Drop a leaf image here or browse your files",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
            help="Supported formats: JPG, JPEG, PNG, BMP and WEBP.",
        )
        st.caption("Best results: one leaf, natural lighting, minimal background, visible symptoms.")

with right:
    with st.container(border=True):
        st.markdown("**Before you upload**")
        st.markdown(
            "Use a close-up image and avoid blur, heavy shadows, multiple overlapping leaves, "
            "or large areas of background."
        )
        st.metric("Current inference device", "GPU (CUDA)" if torch.cuda.is_available() else "CPU")


if uploaded_file is None:
    st.markdown("### Three simple steps")
    step1, step2, step3 = st.columns(3)
    with step1.container(border=True):
        st.markdown("**01 · Select a model**")
        st.caption("Choose the Robust model for the research result.")
    with step2.container(border=True):
        st.markdown("**02 · Upload an image**")
        st.caption("Use a clear photograph of one visible leaf.")
    with step3.container(border=True):
        st.markdown("**03 · Review results**")
        st.caption("Compare the prediction and top-5 confidence scores.")
elif not checkpoint_path.exists():
    st.error("The selected checkpoint was not found. Check the runs folder or train the model first.")
else:
    image = Image.open(uploaded_file).convert("RGB")
    model, checkpoint, class_names, device = load_model(str(checkpoint_path))
    results = predict(image, model, checkpoint, class_names, device)
    top_raw_class, top_probability = results[0]
    top_display_class = format_class_name(top_raw_class)
    top_class_index = class_names.index(top_raw_class)
    with st.spinner("Generating Grad-CAM explanation…"):
        gradcam_overlay, gradcam_heatmap = generate_gradcam(
            image,
            model,
            checkpoint,
            top_class_index,
            device,
        )

    st.divider()
    image_col, result_col = st.columns([1, 1], gap="large")
    with image_col:
        st.markdown('<div class="section-title">Uploaded image</div>', unsafe_allow_html=True)
        with st.container(border=True):
            st.image(image, use_container_width=True)
        st.caption(f"File: {uploaded_file.name} · Size: {image.width} × {image.height} px")

    with result_col:
        st.markdown('<div class="section-title">Prediction result</div>', unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown(
                f'<div class="prediction-card"><div class="prediction-label">Most likely class</div>'
                f'<div class="prediction-name">{top_display_class}</div></div>',
                unsafe_allow_html=True,
            )
            metric1, metric2 = st.columns(2)
            metric1.metric("Confidence", f"{top_probability:.2%}")
            metric2.metric("Model", model_label)
            st.markdown(f"**About this class**  \n{class_description(top_raw_class)}")
            st.markdown(
                '<div class="confidence-note">Confidence represents the model probability, not a guarantee of correctness.</div>',
                unsafe_allow_html=True,
            )

        if top_raw_class == "Background_without_leaves":
            st.warning("The model classified this image as mostly background or no visible leaf. Try a closer image.")
        elif top_probability < 0.60:
            st.warning("Low confidence: treat this result as uncertain and try another image.")
        else:
            st.success("The model has a relatively confident prediction.")

    st.divider()
    st.markdown('<div class="section-title">Model attention explanation</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-caption">Grad-CAM highlights image regions that most influenced the predicted class. '
        'Warm colours indicate stronger contribution; it is an explanation aid, not a disease boundary.</div>',
        unsafe_allow_html=True,
    )
    cam_original, cam_overlay = st.columns(2, gap="large")
    with cam_original:
        with st.container(border=True):
            st.markdown("**Original image**")
            st.image(image, use_container_width=True)
    with cam_overlay:
        with st.container(border=True):
            st.markdown(f"**Grad-CAM for {top_display_class}**")
            st.image(gradcam_overlay, use_container_width=True)
            st.download_button(
                "Download Grad-CAM overlay",
                data=image_bytes(gradcam_overlay),
                file_name="plantguard_gradcam.png",
                mime="image/png",
                use_container_width=True,
            )
    st.markdown(
        '<div class="explain-card"><div class="explain-title">How to read this result</div>'
        '<div class="heatmap-note">If the highlighted area covers the leaf symptoms, the model is using relevant visual evidence. '
        'If it focuses on the background or image border, the prediction may be affected by a shortcut and should be treated cautiously.</div></div>',
        unsafe_allow_html=True,
    )

    st.divider()
    st.markdown('<div class="section-title">Top alternative predictions</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-caption">The five classes with the highest model probabilities for this image.</div>', unsafe_allow_html=True)
    with st.container(border=True):
        for rank, (raw_class, probability) in enumerate(results, start=1):
            display_class = format_class_name(raw_class)
            col_name, col_score = st.columns([4, 1])
            col_name.write(f"**{rank}. {display_class}**")
            col_score.write(f"**{probability:.2%}**")
            st.progress(probability)

    with st.expander("Technical details"):
        st.write(f"Checkpoint: `{checkpoint_path.name}`")
        st.write(f"Architecture: `{checkpoint['model']}`")
        st.write(f"Input size: `{checkpoint['image_size']} × {checkpoint['image_size']}`")
        st.write(f"Inference device: `{device.type.upper()}`")
        st.write(f"Internal class label: `{top_raw_class}`")

st.divider()
st.caption(
    "PlantGuard · Robust Plant Disease Classification · Academic demonstration"
)
