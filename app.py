import streamlit as st
import cv2
import numpy as np
from PIL import Image
import io

st.set_page_config(page_title="Image Enhancer", page_icon="🖼️", layout="wide")

st.markdown("""
    <style>
    .block-container { padding-top: 1rem; }
    .stSlider > label { font-size: 13px; font-weight: 500; }
    h1 { font-size: 2rem; }
    </style>
""", unsafe_allow_html=True)

# ── IMAGE PROCESSING FUNCTIONS (same logic as your original) ──

def apply_grayscale(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

def apply_sepia(img):
    kernel = np.array([[0.272, 0.534, 0.131],
                       [0.349, 0.686, 0.168],
                       [0.393, 0.769, 0.189]])
    return np.clip(cv2.transform(img, kernel), 0, 255).astype(np.uint8)

def apply_negative(img):
    return cv2.bitwise_not(img)

def apply_sharpen(img):
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    return cv2.filter2D(img, -1, kernel)

def apply_cartoon(img):
    gray = cv2.medianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 5)
    edges = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                   cv2.THRESH_BINARY, 9, 9)
    color = cv2.bilateralFilter(img, 7, 150, 150)
    return cv2.bitwise_and(color, color, mask=edges)

def preset_warm(img):
    b, g, r = cv2.split(img.astype(np.int16))
    r = np.clip(r + 20, 0, 255)
    b = np.clip(b - 10, 0, 255)
    return cv2.merge((b.astype(np.uint8), g.astype(np.uint8), r.astype(np.uint8)))

def preset_cool(img):
    b, g, r = cv2.split(img.astype(np.int16))
    b = np.clip(b + 20, 0, 255)
    r = np.clip(r - 10, 0, 255)
    return cv2.merge((b.astype(np.uint8), g.astype(np.uint8), r.astype(np.uint8)))

def preset_vintage(img):
    sepia = apply_sepia(img)
    f = sepia.astype(np.float32)
    f = (f - 127.5) * 0.9 + 127.5
    return np.clip(f, 0, 255).astype(np.uint8)

def preset_high_contrast(img):
    f = img.astype(np.float32)
    f = (f - 127.5) * 1.5 + 127.5
    return np.clip(f, 0, 255).astype(np.uint8)

def blur_background_radial(img):
    h, w = img.shape[:2]
    blurred = cv2.GaussianBlur(img, (75, 75), 0)
    mask = np.zeros((h, w), dtype=np.float32)
    cx, cy = w // 2, h // 2
    rx, ry = int(w * 0.35), int(h * 0.35)
    cv2.ellipse(mask, (cx, cy), (rx, ry), 0, 0, 360, 1, -1)
    mask = cv2.GaussianBlur(mask, (101, 101), 0)
    mask = mask[..., None]
    return (img * mask + blurred * (1 - mask)).astype(np.uint8)

def smoothstep(edge0, edge1, x):
    t = np.clip((x - edge0) / (edge1 - edge0 + 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)

def process_image(img, settings):
    # ── Apply filter ──
    f = settings["filter"]
    if f == "Grayscale":   img = apply_grayscale(img)
    elif f == "Sepia":     img = apply_sepia(img)
    elif f == "Negative":  img = apply_negative(img)
    elif f == "Sharpen":   img = apply_sharpen(img)
    elif f == "Cartoon":   img = apply_cartoon(img)

    # ── Apply preset ──
    p = settings["preset"]
    if p == "Warm":          img = preset_warm(img)
    elif p == "Cool":        img = preset_cool(img)
    elif p == "Vintage":     img = preset_vintage(img)
    elif p == "High Contrast": img = preset_high_contrast(img)

    # ── Background blur ──
    if settings["bg_blur"]:
        img = blur_background_radial(img)

    # ── Rotation ──
    rot = settings["rotation"] % 4
    if rot == 1:   img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    elif rot == 2: img = cv2.rotate(img, cv2.ROTATE_180)
    elif rot == 3: img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)

    # ── Flips ──
    if settings["flip_h"]: img = cv2.flip(img, 1)
    if settings["flip_v"]: img = cv2.flip(img, 0)

    # ── Tone adjustments ──
    out = img.astype(np.float32) / 255.0

    # Exposure
    if abs(settings["exposure"]) > 1e-3:
        out *= (2.0 ** settings["exposure"])
        out = np.clip(out, 0, 1)

    luma = 0.299 * out[..., 2] + 0.587 * out[..., 1] + 0.114 * out[..., 0]

    # Shadows
    if abs(settings["shadows"]) > 1e-3:
        mask = 1.0 - smoothstep(0.0, 0.6, luma)
        out += settings["shadows"] * mask[..., None] * 0.7
        out = np.clip(out, 0, 1)

    # Highlights
    if abs(settings["highlights"]) > 1e-3:
        mask = smoothstep(0.4, 1.0, luma)
        out += settings["highlights"] * mask[..., None] * 0.7
        out = np.clip(out, 0, 1)

    # Whites
    if abs(settings["whites"]) > 1e-3:
        mask = smoothstep(0.7, 1.0, luma)
        out += settings["whites"] * mask[..., None] * 0.8
        out = np.clip(out, 0, 1)

    # Blacks
    if abs(settings["blacks"]) > 1e-3:
        mask = 1.0 - smoothstep(0.0, 0.3, luma)
        out += settings["blacks"] * mask[..., None] * 0.8
        out = np.clip(out, 0, 1)

    # Tone curve
    if abs(settings["tone_curve"]) > 1e-3:
        gamma = 2.0 ** (-settings["tone_curve"])
        out = np.power(np.clip(out, 0, 1), gamma)

    img8 = (out * 255).clip(0, 255).astype(np.uint8)

    # HSV — Hue / Saturation / Vibrance
    hsv = cv2.cvtColor(img8, cv2.COLOR_BGR2HSV).astype(np.float32)
    h, s, v = cv2.split(hsv)
    h = (h + settings["hue"]) % 180.0
    s *= settings["saturation"]
    if abs(settings["vibrance"]) > 1e-3:
        sat_norm = np.clip(s / 255.0, 0, 1)
        if settings["vibrance"] > 0:
            s += (1.0 - sat_norm) * settings["vibrance"] * 255.0
        else:
            s -= sat_norm * (-settings["vibrance"]) * 255.0
    s = np.clip(s, 0, 255)
    img8 = cv2.cvtColor(cv2.merge((h, s, v)).astype(np.uint8), cv2.COLOR_HSV2BGR)

    # Temperature
    if abs(settings["temperature"]) > 1e-3:
        b, g, r = cv2.split(img8.astype(np.int16))
        t = int(settings["temperature"])
        r = np.clip(r + t, 0, 255)
        b = np.clip(b - 0.7 * t, 0, 255)
        img8 = cv2.merge((b.astype(np.uint8), g.astype(np.uint8), r.astype(np.uint8)))

    # Tint
    if abs(settings["tint"]) > 1e-3:
        lab = cv2.cvtColor(img8, cv2.COLOR_BGR2LAB).astype(np.float32)
        L, a, b = cv2.split(lab)
        a = np.clip(a + settings["tint"] * 12.0, 0, 255)
        img8 = cv2.cvtColor(cv2.merge((L, a, b)).astype(np.uint8), cv2.COLOR_LAB2BGR)

    # Contrast
    if abs(settings["contrast"] - 1.0) > 1e-3:
        f = img8.astype(np.float32)
        f = (f - 127.5) * settings["contrast"] + 127.5
        img8 = np.clip(f, 0, 255).astype(np.uint8)

    return img8

def bgr_to_pil(img):
    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

def pil_to_bgr(pil_img):
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

def img_to_bytes(pil_img):
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return buf.getvalue()

# ── UI ──

st.title("🖼️ Image Enhancer")
st.markdown("Upload an image and use the controls in the sidebar to enhance it.")

uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "bmp"])

if uploaded:
    pil_orig = Image.open(uploaded).convert("RGB")
    # Resize for performance
    MAX_SIZE = 900
    w, h = pil_orig.size
    scale = MAX_SIZE / max(w, h)
    if scale < 1.0:
        pil_orig = pil_orig.resize((int(w * scale), int(h * scale)))
    bgr_orig = pil_to_bgr(pil_orig)

    # ── SIDEBAR CONTROLS ──
    with st.sidebar:
        st.header("⚙️ Controls")

        st.subheader("🎨 Filter")
        selected_filter = st.selectbox("Filter", ["None", "Grayscale", "Sepia", "Negative", "Sharpen", "Cartoon"])

        st.subheader("✨ Preset")
        selected_preset = st.selectbox("Preset", ["None", "Warm", "Cool", "Vintage", "High Contrast"])

        st.subheader("🔄 Transform")
        col1, col2 = st.columns(2)
        rotation = st.session_state.get("rotation", 0)
        if col1.button("↺ Rotate Left"):
            st.session_state["rotation"] = (st.session_state.get("rotation", 0) - 1) % 4
        if col2.button("↻ Rotate Right"):
            st.session_state["rotation"] = (st.session_state.get("rotation", 0) + 1) % 4
        rotation = st.session_state.get("rotation", 0)

        flip_h = st.checkbox("↔ Flip Horizontal")
        flip_v = st.checkbox("↕ Flip Vertical")

        st.subheader("🌫️ Background")
        bg_blur = st.checkbox("Radial Background Blur")

        st.subheader("💡 Tone")
        exposure   = st.slider("Exposure (EV)",   -2.0, 2.0,  0.0, 0.05)
        highlights = st.slider("Highlights",      -1.0, 1.0,  0.0, 0.05)
        shadows    = st.slider("Shadows",         -1.0, 1.0,  0.0, 0.05)
        whites     = st.slider("Whites",          -1.0, 1.0,  0.0, 0.05)
        blacks     = st.slider("Blacks",          -1.0, 1.0,  0.0, 0.05)
        tone_curve = st.slider("Tone Curve",      -1.0, 1.0,  0.0, 0.05)
        contrast   = st.slider("Contrast",         0.7, 1.6,  1.0, 0.05)

        st.subheader("🌈 Color")
        hue        = st.slider("Hue Shift",      -45.0, 45.0, 0.0, 1.0)
        saturation = st.slider("Saturation",       0.0,  2.0,  1.0, 0.05)
        vibrance   = st.slider("Vibrance",        -1.0,  1.0,  0.0, 0.05)
        temperature= st.slider("Temperature",    -40.0, 40.0,  0.0, 1.0)
        tint       = st.slider("Tint (G ↔ M)",   -1.0,  1.0,  0.0, 0.05)

    settings = {
        "filter": selected_filter,
        "preset": selected_preset,
        "rotation": rotation,
        "flip_h": flip_h,
        "flip_v": flip_v,
        "bg_blur": bg_blur,
        "exposure": exposure,
        "highlights": highlights,
        "shadows": shadows,
        "whites": whites,
        "blacks": blacks,
        "tone_curve": tone_curve,
        "contrast": contrast,
        "hue": hue,
        "saturation": saturation,
        "vibrance": vibrance,
        "temperature": temperature,
        "tint": tint,
    }

    # ── Process ──
    bgr_result = process_image(bgr_orig.copy(), settings)
    pil_result = bgr_to_pil(bgr_result)

    # ── Side by side preview ──
    col_orig, col_proc = st.columns(2)
    with col_orig:
        st.markdown("**Original**")
        st.image(pil_orig, use_container_width=True)
    with col_proc:
        st.markdown("**Processed**")
        st.image(pil_result, use_container_width=True)

    # ── Download button ──
    st.download_button(
        label="⬇️ Download Processed Image",
        data=img_to_bytes(pil_result),
        file_name="enhanced_image.png",
        mime="image/png"
    )

else:
    st.info("👆 Upload an image to get started.")
