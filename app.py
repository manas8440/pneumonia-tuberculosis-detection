from tensorflow.keras.models import load_model
from flask import Flask, render_template, request, send_from_directory
from PIL import Image
import tensorflow as tf
import cv2
import numpy as np
import uuid
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"


# =========================
# CONFIG
# =========================
MODEL_PATH = "trained_model.keras"
UPLOAD_FOLDER = "uploads"
IMG_SIZE = 224
CLASS_NAMES = ["NORMAL", "PNEUMONIA", "TUBERCULOSIS"]

# IMPORTANT:
# Change this if your model is NOT DenseNet121
# DenseNet121 -> "conv5_block16_concat"
# ResNet50    -> "conv5_block3_out"
# EfficientNetB0 -> "top_conv"
LAST_CONV_LAYER_NAME = "conv5_block16_concat"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load model once
model = load_model(MODEL_PATH)

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


# =========================
# SERVE UPLOADED / GENERATED FILES
# =========================
@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)


# =========================
# ROBUST PREPROCESSING
# =========================
def preprocess_image(image_path, img_size=224):
    """
    Robust preprocessing for PNG/JPG/JPEG/WEBP:
    - Safe PIL decoding
    - Handles WEBP alpha/transparency
    - Converts to grayscale
    - Auto-inverts white-background web images
    - Removes borders
    - Center crop standardization
    - CLAHE contrast normalization
    - Converts to 3 channels for model
    """

    # 1) Safe read with PIL
    pil_img = Image.open(image_path)

    # Handle transparency / alpha (common in WEBP)
    if pil_img.mode in ("RGBA", "LA"):
        bg = Image.new("RGBA", pil_img.size, (0, 0, 0, 255))
        pil_img = Image.alpha_composite(
            bg, pil_img.convert("RGBA")).convert("RGB")
    else:
        pil_img = pil_img.convert("RGB")

    img_rgb = np.array(pil_img)

    # 2) Convert to grayscale
    img_gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)

    # 3) Auto-invert if borders are bright (common for internet X-rays)
    border_pixels = np.concatenate([
        img_gray[0, :],
        img_gray[-1, :],
        img_gray[:, 0],
        img_gray[:, -1]
    ])
    border_mean = np.mean(border_pixels)

    if border_mean > 127:
        img_gray = 255 - img_gray

    # 4) Remove outer borders
    _, thresh = cv2.threshold(img_gray, 8, 255, cv2.THRESH_BINARY)
    coords = cv2.findNonZero(thresh)

    if coords is not None:
        x, y, w, h = cv2.boundingRect(coords)
        img_gray = img_gray[y:y+h, x:x+w]

    # 5) Standard center crop (helps remove web margins / labels)
    h, w = img_gray.shape
    x1 = int(w * 0.10)
    x2 = int(w * 0.90)
    y1 = int(h * 0.05)
    y2 = int(h * 0.95)

    if (x2 - x1) > 20 and (y2 - y1) > 20:
        img_gray = img_gray[y1:y2, x1:x2]

    # 6) Resize
    img_gray = cv2.resize(img_gray, (img_size, img_size))

    # 7) CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img_gray = clahe.apply(img_gray)

    # 8) Normalize
    img_norm = img_gray.astype("float32") / 255.0

    # 9) Convert grayscale -> 3 channels
    img_3ch = np.stack([img_norm, img_norm, img_norm], axis=-1)
    img_array = np.expand_dims(img_3ch, axis=0)

    # For display
    display_img = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2RGB)

    return display_img, img_array


# =========================
# PREDICT
# =========================
def predict_xray(img_array):
    preds = model.predict(img_array, verbose=0)[0]

    pred_index = int(np.argmax(preds))
    pred_label = CLASS_NAMES[pred_index]
    confidence = float(np.max(preds))

    return preds, pred_index, pred_label, confidence


# =========================
# GRAD-CAM
# =========================
def make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=None):
    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(last_conv_layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)

        if pred_index is None:
            pred_index = tf.argmax(predictions[0])

        class_channel = predictions[:, pred_index]

    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0)
    max_val = tf.math.reduce_max(heatmap)

    if max_val == 0:
        return np.zeros((conv_outputs.shape[0], conv_outputs.shape[1]), dtype=np.float32)

    heatmap = heatmap / max_val
    return heatmap.numpy()


# =========================
# OVERLAY HEATMAP
# =========================
def overlay_heatmap_on_image(original_img_rgb, heatmap, alpha=0.28):
    heatmap_resized = cv2.resize(
        heatmap, (original_img_rgb.shape[1], original_img_rgb.shape[0]))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)

    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

    overlay = cv2.addWeighted(original_img_rgb, 1 -
                              alpha, heatmap_color, alpha, 0)

    return overlay, heatmap_resized


# =========================
# LESION BOX EXTRACTION
# =========================
def extract_lesion_box(display_img_rgb, heatmap_resized, pred_label):
    """
    Creates a lesion box from Grad-CAM.
    NORMAL -> no lesion box
    """
    boxed_img = display_img_rgb.copy()
    h, w, _ = display_img_rgb.shape

    if pred_label == "NORMAL":
        return boxed_img, None

    # Thresholds tuned for tighter localization
    if pred_label == "PNEUMONIA":
        threshold = 0.62
        box_color = (255, 0, 0)      # Red in RGB
    else:
        threshold = 0.68
        box_color = (255, 255, 0)    # Yellow in RGB for TB

    # Focus on central chest region
    focus_mask = np.zeros((h, w), dtype=np.uint8)
    fx1 = int(w * 0.15)
    fx2 = int(w * 0.85)
    fy1 = int(h * 0.10)
    fy2 = int(h * 0.90)
    focus_mask[fy1:fy2, fx1:fx2] = 1

    masked_heatmap = heatmap_resized * focus_mask

    binary_mask = np.uint8(masked_heatmap > threshold) * 255

    # Clean noise
    kernel = np.ones((3, 3), np.uint8)
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(
        binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if len(contours) == 0:
        return boxed_img, None

    valid = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 60:
            continue

        x, y, bw, bh = cv2.boundingRect(cnt)

        region = masked_heatmap[y:y+bh, x:x+bw]
        if region.size == 0:
            continue

        # Prefer strong + compact + central-ish activations
        mean_heat = float(np.mean(region))
        center_x = x + bw / 2
        center_y = y + bh / 2

        dist_x = abs(center_x - w / 2)
        dist_y = abs(center_y - h / 2)

        score = (mean_heat * 1000) + (0.01 * area) - (0.15 * (dist_x + dist_y))
        valid.append((score, x, y, bw, bh))

    if not valid:
        return boxed_img, None

    valid.sort(key=lambda z: z[0], reverse=True)
    _, x, y, bw, bh = valid[0]

    # Tight padding
    pad_x = max(3, int(bw * 0.10))
    pad_y = max(3, int(bh * 0.10))

    x_min = max(0, x - pad_x)
    y_min = max(0, y - pad_y)
    x_max = min(w, x + bw + pad_x)
    y_max = min(h, y + bh + pad_y)

    cv2.rectangle(boxed_img, (x_min, y_min), (x_max, y_max), box_color, 2)

    return boxed_img, (x_min, y_min, x_max - x_min, y_max - y_min)


# =========================
# BUILD FINAL RESULT IMAGE
# =========================
def build_result_image(display_img_rgb, img_array, pred_label, confidence, pred_index):
    """
    Creates:
    - AI highlighted X-ray
    - Grad-CAM overlay
    - lesion box
    - header text
    Returns saved filename
    """

    final_img = display_img_rgb.copy()

    try:
        # Grad-CAM
        heatmap = make_gradcam_heatmap(
            img_array=img_array,
            model=model,
            last_conv_layer_name=LAST_CONV_LAYER_NAME,
            pred_index=pred_index
        )

        # Overlay
        overlay_img, heatmap_resized = overlay_heatmap_on_image(
            display_img_rgb, heatmap, alpha=0.28)

        # Lesion box
        boxed_img, bbox = extract_lesion_box(
            overlay_img, heatmap_resized, pred_label)

        final_img = boxed_img

    except Exception as e:
        # Fallback: if Grad-CAM fails (wrong layer name etc.), still show plain image
        print(f"[Grad-CAM fallback] {str(e)}")
        final_img = display_img_rgb.copy()

    # Add header strip
    header_h = 38
    canvas = np.ones(
        (final_img.shape[0] + header_h, final_img.shape[1], 3), dtype=np.uint8) * 255
    canvas[header_h:, :, :] = final_img

    text = f"{pred_label} | {confidence * 100:.2f}%"

    if pred_label == "NORMAL":
        text_color = (22, 101, 52)   # green
    elif pred_label == "PNEUMONIA":
        text_color = (153, 27, 27)   # red
    else:
        text_color = (146, 64, 14)   # amber

    cv2.putText(
        canvas,
        text,
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        text_color,
        2,
        cv2.LINE_AA
    )

    # Save
    filename = f"{uuid.uuid4().hex}_result.png"
    result_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)

    canvas_bgr = cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)
    cv2.imwrite(result_path, canvas_bgr)

    return filename


# =========================
# MAIN ROUTE
# =========================
@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    error = None

    if request.method == "POST":
        if "file" not in request.files:
            error = "No file uploaded."
            return render_template("index.html", error=error)

        file = request.files["file"]

        if file.filename == "":
            error = "Please select an image file."
            return render_template("index.html", error=error)

        allowed_extensions = {"png", "jpg", "jpeg", "webp"}
        ext = file.filename.rsplit(
            ".", 1)[-1].lower() if "." in file.filename else ""

        if ext not in allowed_extensions:
            error = "Only PNG, JPG, JPEG, and WEBP files are allowed."
            return render_template("index.html", error=error)

        try:
            # Save original upload
            original_filename = f"{uuid.uuid4().hex}.{ext}"
            original_path = os.path.join(
                app.config["UPLOAD_FOLDER"], original_filename)
            file.save(original_path)

            # Preprocess
            display_img, img_array = preprocess_image(original_path, IMG_SIZE)

            # Predict
            preds, pred_index, pred_label, confidence = predict_xray(img_array)

            # Low-confidence warning
            sorted_probs = np.sort(preds)[::-1]
            warning = None
            if len(sorted_probs) >= 2 and (sorted_probs[0] - sorted_probs[1]) < 0.15:
                warning = "Low confidence: possible overlap between classes."

            # Build final result image
            result_filename = build_result_image(
                display_img_rgb=display_img,
                img_array=img_array,
                pred_label=pred_label,
                confidence=confidence,
                pred_index=pred_index
            )

            result = {
                "result_image_path": result_filename,
                "pred_label": pred_label,
                "confidence": round(confidence * 100, 2),
                "warning": warning
            }

        except Exception as e:
            error = f"Prediction failed: {str(e)}"

    return render_template("index.html", result=result, error=error)


# =========================
# RUN
# =========================
if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True, use_reloader=False)
