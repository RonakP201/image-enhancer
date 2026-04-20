import cv2
import numpy as np
from PIL import Image
import customtkinter as ctk
from tkinter import filedialog
import tkinter as tk

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

MAX_SIZE = 900             # max working resolution
DISPLAY_SIZE = (360, 360)  # preview size in UI

# GLOBALS 
original_image = None   # fixed uploaded image
base_image = None       # original after rotation/flip/filter/blur/preset
processed_image = None  # base_image + adjustments

panel_original = None
panel_processed = None

exposure_ev = 0.0          # -2 .. +2
contrast_value = 1.0       # 0.7 .. 1.6
hue_shift = 0.0            # -45 .. +45 
saturation_value = 1.0     # 0.0 .. 2.0
temperature_value = 0.0    # -40 .. +40

highlights_value = 0.0     # -1 .. +1
shadows_value = 0.0        # -1 .. +1
whites_value = 0.0         # -1 .. +1
blacks_value = 0.0         # -1 .. +1

vibrance_value = 0.0       # -1 .. +1
tint_value = 0.0           # -1 .. +1 (green↔magenta)
tone_curve_value = 0.0     # -1 .. +1 (gamma-style curve)

REMBG_AVAILABLE = None     # None = not checked

current_rotation = 0       # 0, 1, 2, 3 (90° steps clockwise)
flip_h = False
flip_v = False
current_filter = None      # filters
current_preset = None      # presets
current_background = None  # "blur", "ai_blur"

class ToolTip:
    def __init__(self, widget, text):
        self.widget = widget
        self.text = text
        self.tip = None
        widget.bind("<Enter>", self.show)
        widget.bind("<Leave>", self.hide)

    def show(self, event=None):
        if self.tip:
            return
        x = self.widget.winfo_rootx() + 40
        y = self.widget.winfo_rooty() + 20
        self.tip = tw = tk.Toplevel(self.widget)
        tw.overrideredirect(True)
        tw.geometry(f"+{x}+{y}")
        tk.Label(
            tw, text=self.text, bg="#333", fg="white",
            relief="solid", borderwidth=1, font=("Segoe UI", 9)
        ).pack(ipadx=4, ipady=2)

    def hide(self, event=None):
        if self.tip:
            self.tip.destroy()
            self.tip = None

def add_tooltip(widget, text):
    ToolTip(widget, text)

#   BASIC FILTERS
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
    kernel = np.array([[0, -1, 0],
                       [-1, 5, -1],
                       [0, -1, 0]])
    return cv2.filter2D(img, -1, kernel)

def apply_cartoon(img):
    gray = cv2.medianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 5)
    edges = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY, 9, 9
    )
    color = cv2.bilateralFilter(img, 7, 150, 150)
    return cv2.bitwise_and(color, color, mask=edges)

#   PRESETS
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

#   BLUR FUNCTIONS
def blur_background_radial(img):
    h, w = img.shape[:2]
    blurred = cv2.GaussianBlur(img, (75, 75), 0)

    mask = np.zeros((h, w), dtype=np.float32)
    cx, cy = w // 2, h // 2
    rx, ry = int(w * 0.35), int(h * 0.35)
    cv2.ellipse(mask, (cx, cy), (rx, ry), 0, 0, 360, 1, -1)
    mask = cv2.GaussianBlur(mask, (101, 101), 0)

    mask = mask[..., None]
    out = img * mask + blurred * (1 - mask)
    return out.astype(np.uint8)

def blur_background_ai(img):
    global REMBG_AVAILABLE

    if REMBG_AVAILABLE is False:
        return blur_background_radial(img)

    if REMBG_AVAILABLE is None:
        try:
            from rembg import remove  
            import onnxruntime  
            REMBG_AVAILABLE = True
        except Exception as e:
            print(f"[INFO] rembg not available ({e}). Using radial blur.")
            REMBG_AVAILABLE = False
            return blur_background_radial(img)

    from rembg import remove  

    rgba = cv2.cvtColor(img, cv2.COLOR_BGR2RGBA)
    try:
        result = remove(rgba)
    except Exception as e:
        print(f"[WARN] rembg failed ({e}). Using radial blur.")
        return blur_background_radial(img)

    alpha = result[:, :, 3].astype(np.float32) / 255.0
    alpha = cv2.GaussianBlur(alpha, (21, 21), 0)
    alpha_3 = alpha[..., None]

    blurred = cv2.GaussianBlur(img, (75, 75), 0)
    out = img * alpha_3 + blurred * (1 - alpha_3)
    return out.astype(np.uint8)

#   HELPERS FOR TONE CONTROLS
def smoothstep(edge0, edge1, x):
    t = np.clip((x - edge0) / (edge1 - edge0 + 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)

#   REBUILD BASE IMAGE FROM STATE
def rebuild_base_from_state():
    global base_image
    if original_image is None:
        return

    img = original_image.copy()

    # rotation 
    rot = current_rotation % 4
    if rot == 1:
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    elif rot == 2:
        img = cv2.rotate(img, cv2.ROTATE_180)
    elif rot == 3:
        img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)

    # flips
    if flip_h:
        img = cv2.flip(img, 1)
    if flip_v:
        img = cv2.flip(img, 0)

    # background blur
    if current_background == "blur":
        img = blur_background_radial(img)
    elif current_background == "ai_blur":
        img = blur_background_ai(img)

    # filter
    if current_filter == "gray":
        img = apply_grayscale(img)
    elif current_filter == "sepia":
        img = apply_sepia(img)
    elif current_filter == "neg":
        img = apply_negative(img)
    elif current_filter == "sharp":
        img = apply_sharpen(img)
    elif current_filter == "cartoon":
        img = apply_cartoon(img)

    # preset
    if current_preset == "warm":
        img = preset_warm(img)
    elif current_preset == "cool":
        img = preset_cool(img)
    elif current_preset == "vintage":
        img = preset_vintage(img)
    elif current_preset == "high":
        img = preset_high_contrast(img)

    base_image = img
    apply_all_adjustments()  

#   UNIFIED ADJUSTMENT PIPELINE 
def apply_all_adjustments():

    global processed_image
    if base_image is None:
        return

    img = base_image.astype(np.float32) / 255.0

    # 1. Exposure
    if abs(exposure_ev) > 1e-3:
        img *= (2.0 ** exposure_ev)
        img = np.clip(img, 0.0, 1.0)

    # 2. Luminance
    luma = 0.299 * img[..., 2] + 0.587 * img[..., 1] + 0.114 * img[..., 0]

    # 3. Shadows
    if abs(shadows_value) > 1e-3:
        mask_sh = 1.0 - smoothstep(0.0, 0.6, luma)
        img += shadows_value * mask_sh[..., None] * 0.7
        img = np.clip(img, 0.0, 1.0)

    # 4. Highlights
    if abs(highlights_value) > 1e-3:
        mask_hi = smoothstep(0.4, 1.0, luma)
        img += highlights_value * mask_hi[..., None] * 0.7
        img = np.clip(img, 0.0, 1.0)

    # 5. Whites
    if abs(whites_value) > 1e-3:
        mask_wh = smoothstep(0.7, 1.0, luma)
        img += whites_value * mask_wh[..., None] * 0.8
        img = np.clip(img, 0.0, 1.0)

    # 6. Blacks
    if abs(blacks_value) > 1e-3:
        mask_bl = 1.0 - smoothstep(0.0, 0.3, luma)
        img += blacks_value * mask_bl[..., None] * 0.8
        img = np.clip(img, 0.0, 1.0)

    # 7. Tone Curve
    if abs(tone_curve_value) > 1e-3:
        gamma = 2.0 ** (-tone_curve_value)
        img = np.power(np.clip(img, 0.0, 1.0), gamma)

    # Convert to uint8
    img8 = (img * 255.0).clip(0, 255).astype(np.uint8)

    # 8. Hue / Saturation / Vibrance
    hsv = cv2.cvtColor(img8, cv2.COLOR_BGR2HSV).astype(np.float32)
    h, s, v = cv2.split(hsv)

    # Hue
    h = (h + hue_shift) % 180.0

    # Saturation
    s *= saturation_value

    # Vibrance
    if abs(vibrance_value) > 1e-3:
        sat_norm = np.clip(s / 255.0, 0.0, 1.0)
        if vibrance_value > 0:
            boost = (1.0 - sat_norm) * vibrance_value
            s += boost * 255.0
        else:
            reduce = sat_norm * (-vibrance_value)
            s -= reduce * 255.0

    s = np.clip(s, 0, 255)
    hsv = cv2.merge((h, s, v))
    img8 = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    # 9. Temperature
    if abs(temperature_value) > 1e-3:
        b, g, r = cv2.split(img8.astype(np.int16))
        t = int(temperature_value)
        r = np.clip(r + t, 0, 255)
        b = np.clip(b - 0.7 * t, 0, 255)
        img8 = cv2.merge((b.astype(np.uint8), g.astype(np.uint8), r.astype(np.uint8)))

    # 10. Tint
    if abs(tint_value) > 1e-3:
        lab = cv2.cvtColor(img8, cv2.COLOR_BGR2LAB).astype(np.float32)
        L, a, b = cv2.split(lab)
        a += tint_value * 12.0
        a = np.clip(a, 0, 255)
        lab = cv2.merge((L, a, b))
        img8 = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)

    # 11. Contrast
    if abs(contrast_value - 1.0) > 1e-3:
        f = img8.astype(np.float32)
        f = (f - 127.5) * contrast_value + 127.5
        img8 = np.clip(f, 0, 255).astype(np.uint8)

    global processed_image
    processed_image = img8
    show_images()

#   DISPLAY HELPERS
def convert_to_ctk(img):
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb).resize(DISPLAY_SIZE)
    return ctk.CTkImage(pil, size=DISPLAY_SIZE)

def show_images():
    if original_image is not None:
        img1 = convert_to_ctk(original_image)
        panel_original.configure(image=img1, text="")
        panel_original.image = img1
    if processed_image is not None:
        img2 = convert_to_ctk(processed_image)
        panel_processed.configure(image=img2, text="")
        panel_processed.image = img2

#   FILE OPERATIONS
def upload_image():
    global original_image, base_image, processed_image
    global current_rotation, flip_h, flip_v, current_filter, current_preset, current_background

    path = filedialog.askopenfilename(
        filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp")]
    )
    if not path:
        return

    img = cv2.imread(path)
    if img is None:
        return

    # Resize for performance
    h, w = img.shape[:2]
    scale = MAX_SIZE / max(h, w)
    if scale < 1.0:
        img = cv2.resize(img, None, fx=scale, fy=scale)

    original_image = img
    # Reset state
    current_rotation = 0
    flip_h = False
    flip_v = False
    current_filter = None
    current_preset = None
    current_background = None

    reset_adjustment_values()
    reset_sliders_visual()

    base_image = original_image.copy()
    processed_image = original_image.copy()
    show_images()

def save_image():
    if processed_image is None:
        return
    path = filedialog.asksaveasfilename(defaultextension=".jpg")
    if path:
        cv2.imwrite(path, processed_image)

def reset_image():

    global base_image, processed_image
    global current_rotation, flip_h, flip_v, current_filter, current_preset, current_background

    if original_image is None:
        return

    current_rotation = 0
    flip_h = False
    flip_v = False
    current_filter = None
    current_preset = None
    current_background = None

    reset_adjustment_values()
    reset_sliders_visual()

    base_image = original_image.copy()
    processed_image = original_image.copy()
    show_images()

def reset_adjustment_values():
    global exposure_ev, contrast_value, hue_shift, saturation_value, temperature_value
    global highlights_value, shadows_value, whites_value, blacks_value
    global vibrance_value, tint_value, tone_curve_value

    exposure_ev = 0.0
    contrast_value = 1.0
    hue_shift = 0.0
    saturation_value = 1.0
    temperature_value = 0.0
    highlights_value = 0.0
    shadows_value = 0.0
    whites_value = 0.0
    blacks_value = 0.0
    vibrance_value = 0.0
    tint_value = 0.0
    tone_curve_value = 0.0

#   TRANSFORMATIONS
def rotate_left():
    global current_rotation
    if original_image is None:
        return
    current_rotation = (current_rotation - 1) % 4
    rebuild_base_from_state()

def rotate_right():
    global current_rotation
    if original_image is None:
        return
    current_rotation = (current_rotation + 1) % 4
    rebuild_base_from_state()

def flip_horizontal():
    global flip_h
    if original_image is None:
        return
    flip_h = not flip_h
    rebuild_base_from_state()

def flip_vertical():
    global flip_v
    if original_image is None:
        return
    flip_v = not flip_v
    rebuild_base_from_state()

#   FILTER / PRESET / BACKGROUND 
def apply_filter(kind):
    global current_filter
    if original_image is None:
        return
    current_filter = kind   
    rebuild_base_from_state()

def apply_preset(kind):
    global current_preset
    if original_image is None:
        return
    current_preset = kind
    rebuild_base_from_state()

def apply_background(kind):
    global current_background
    if original_image is None:
        return
    current_background = kind
    rebuild_base_from_state()

#   SLIDER CALLBACKS
def slider_exposure(val):
    global exposure_ev
    exposure_ev = float(val)
    apply_all_adjustments()

def slider_contrast(val):
    global contrast_value
    contrast_value = float(val)
    apply_all_adjustments()

def slider_hue(val):
    global hue_shift
    hue_shift = float(val)
    apply_all_adjustments()

def slider_saturation(val):
    global saturation_value
    saturation_value = float(val)
    apply_all_adjustments()

def slider_temperature(val):
    global temperature_value
    temperature_value = float(val)
    apply_all_adjustments()

def slider_highlights(val):
    global highlights_value
    highlights_value = float(val)
    apply_all_adjustments()

def slider_shadows(val):
    global shadows_value
    shadows_value = float(val)
    apply_all_adjustments()

def slider_whites(val):
    global whites_value
    whites_value = float(val)
    apply_all_adjustments()

def slider_blacks(val):
    global blacks_value
    blacks_value = float(val)
    apply_all_adjustments()

def slider_vibrance(val):
    global vibrance_value
    vibrance_value = float(val)
    apply_all_adjustments()

def slider_tint(val):
    global tint_value
    tint_value = float(val)
    apply_all_adjustments()

def slider_tone_curve(val):
    global tone_curve_value
    tone_curve_value = float(val)
    apply_all_adjustments()

#   UI CONSTRUCTION
app = ctk.CTk()
app.title("Image Enhancer")
app.geometry("1350x820")

app.grid_columnconfigure(1, weight=1)

# LEFT TOOLBAR
toolbar = ctk.CTkFrame(app, corner_radius=12)
toolbar.grid(row=1, column=0, rowspan=4, padx=15, pady=15, sticky="ns")

def add_btn(text, cmd, tip):
    b = ctk.CTkButton(toolbar, text=text, command=cmd, width=160)
    b.pack(pady=5)
    add_tooltip(b, tip)
    return b

add_btn("Upload", upload_image, "Upload image")
add_btn("Save", save_image, "Save processed image")
add_btn("Reset", reset_image, "Reset everything to original")

ctk.CTkLabel(toolbar, text="Transform", font=("Segoe UI", 14, "bold")).pack(pady=10)
add_btn("Rotate Left", rotate_left, "Rotate 90° left")
add_btn("Rotate Right", rotate_right, "Rotate 90° right")
add_btn("Flip Horizontal", flip_horizontal, "Flip horizontally")
add_btn("Flip Vertical", flip_vertical, "Flip vertically")

ctk.CTkLabel(toolbar, text="Background", font=("Segoe UI", 14, "bold")).pack(pady=10)
add_btn("Blur BG", lambda: apply_background("blur"), "Radial portrait blur (fast)")
add_btn("AI Blur BG", lambda: apply_background("ai_blur"),
        "AI segmentation blur (slower, best quality)")

# CENTER IMAGE AREA
center = ctk.CTkFrame(app, corner_radius=12)
center.grid(row=1, column=1, padx=10, pady=10, sticky="nsew")
center.grid_columnconfigure((0, 1), weight=1)

lf = ctk.CTkFrame(center)
rf = ctk.CTkFrame(center)
lf.grid(row=0, column=0, padx=10, pady=10)
rf.grid(row=0, column=1, padx=10, pady=10)

ctk.CTkLabel(lf, text="Original", font=("Segoe UI", 16, "bold")).pack()
ctk.CTkLabel(rf, text="Processed", font=("Segoe UI", 16, "bold")).pack()

panel_original = ctk.CTkLabel(lf, text="No Image")
panel_processed = ctk.CTkLabel(rf, text="No Image")
panel_original.pack(pady=10)
panel_processed.pack(pady=10)

# RIGHT ADJUSTMENTS PANEL
props = ctk.CTkFrame(app, corner_radius=12)
props.grid(row=1, column=2, rowspan=4, padx=15, pady=15, sticky="ns")
ctk.CTkLabel(props, text="Tone & Color Controls", font=("Segoe UI", 16, "bold")).pack(pady=10)

# Exposure
ctk.CTkLabel(props, text="Exposure (EV)").pack()
slider_exp = ctk.CTkSlider(props, from_=-2.0, to=2.0, command=slider_exposure)
slider_exp.set(0.0)
slider_exp.pack(pady=5)

# Contrast
ctk.CTkLabel(props, text="Contrast").pack()
slider_con = ctk.CTkSlider(props, from_=0.7, to=1.6, command=slider_contrast)
slider_con.set(1.0)
slider_con.pack(pady=5)

# Highlights
ctk.CTkLabel(props, text="Highlights").pack()
slider_hi = ctk.CTkSlider(props, from_=-1.0, to=1.0, command=slider_highlights)
slider_hi.set(0.0)
slider_hi.pack(pady=5)

# Shadows
ctk.CTkLabel(props, text="Shadows").pack()
slider_sh = ctk.CTkSlider(props, from_=-1.0, to=1.0, command=slider_shadows)
slider_sh.set(0.0)
slider_sh.pack(pady=5)

# Whites
ctk.CTkLabel(props, text="Whites").pack()
slider_wh = ctk.CTkSlider(props, from_=-1.0, to=1.0, command=slider_whites)
slider_wh.set(0.0)
slider_wh.pack(pady=5)

# Blacks
ctk.CTkLabel(props, text="Blacks").pack()
slider_bl = ctk.CTkSlider(props, from_=-1.0, to=1.0, command=slider_blacks)
slider_bl.set(0.0)
slider_bl.pack(pady=5)

# Hue
ctk.CTkLabel(props, text="Hue Shift").pack()
slider_hu = ctk.CTkSlider(props, from_=-45, to=45, command=slider_hue)
slider_hu.set(0.0)
slider_hu.pack(pady=5)

# Saturation
ctk.CTkLabel(props, text="Saturation").pack()
slider_sa = ctk.CTkSlider(props, from_=0.0, to=2.0, command=slider_saturation)
slider_sa.set(1.0)
slider_sa.pack(pady=5)

# Vibrance
ctk.CTkLabel(props, text="Vibrance").pack()
slider_vib = ctk.CTkSlider(props, from_=-1.0, to=1.0, command=slider_vibrance)
slider_vib.set(0.0)
slider_vib.pack(pady=5)

# Temperature
ctk.CTkLabel(props, text="Temperature").pack()
slider_temp = ctk.CTkSlider(props, from_=-40, to=40, command=slider_temperature)
slider_temp.set(0.0)
slider_temp.pack(pady=5)

# Tint
ctk.CTkLabel(props, text="Tint (G ↔ M)").pack()
slider_tint = ctk.CTkSlider(props, from_=-1.0, to=1.0, command=slider_tint)
slider_tint.set(0.0)
slider_tint.pack(pady=5)

# Tone Curve
ctk.CTkLabel(props, text="Tone Curve (Gamma)").pack()
slider_tc = ctk.CTkSlider(props, from_=-1.0, to=1.0, command=slider_tone_curve)
slider_tc.set(0.0)
slider_tc.pack(pady=5)

def reset_sliders_visual():
    slider_exp.set(0.0)
    slider_con.set(1.0)
    slider_hi.set(0.0)
    slider_sh.set(0.0)
    slider_wh.set(0.0)
    slider_bl.set(0.0)
    slider_hu.set(0.0)
    slider_sa.set(1.0)
    slider_vib.set(0.0)
    slider_temp.set(0.0)
    slider_tint.set(0.0)
    slider_tc.set(0.0)

# FILTERS ROW
filter_box = ctk.CTkFrame(app, corner_radius=12)
filter_box.grid(row=2, column=1, padx=10, pady=5, sticky="ew")
filter_box.grid_columnconfigure((0, 1, 2, 3, 4), weight=1)

ctk.CTkLabel(filter_box, text="Filters",
             font=("Segoe UI", 15, "bold")).grid(row=0, column=0, columnspan=5)

filters = [
    ("Grayscale", "gray"),
    ("Sepia", "sepia"),
    ("Negative", "neg"),
    ("Sharpen", "sharp"),
    ("Cartoon", "cartoon"),
]

for i, (name, key) in enumerate(filters):
    btn = ctk.CTkButton(filter_box, text=name,
                        command=lambda k=key: apply_filter(k))
    btn.grid(row=1, column=i, padx=8, pady=8, sticky="ew")

# PRESETS ROW
preset_box = ctk.CTkFrame(app, corner_radius=12)
preset_box.grid(row=3, column=1, padx=10, pady=5, sticky="ew")
preset_box.grid_columnconfigure((0, 1, 2, 3), weight=1)

ctk.CTkLabel(preset_box, text="Presets",
             font=("Segoe UI", 15, "bold")).grid(row=0, column=0, columnspan=4)

presets = [
    ("Warm", "warm"),
    ("Cool", "cool"),
    ("Vintage", "vintage"),
    ("High Contrast", "high"),
]

for i, (name, key) in enumerate(presets):
    btn = ctk.CTkButton(preset_box, text=name,
                        command=lambda k=key: apply_preset(k))
    btn.grid(row=1, column=i, padx=8, pady=8, sticky="ew")

app.mainloop()
