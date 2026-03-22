# utils.py
import cv2
import numpy as np


def overlay_mask(image, mask, alpha=0.4):
    """
    Overlay a binary/float mask on top of an image.

    Args:
        image: HxW or HxWx3 (uint8) original image (OpenCV BGR or grayscale)
        mask:  HxW mask, either 0/1 or 0–255 or probabilities
        alpha: transparency factor for overlay

    Returns:
        overlay: HxWx3 uint8 image with colored mask overlay
    """
    img = image.copy()

    # ensure 3 channels
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    # normalize mask to 0/1
    m = mask.astype(np.float32)
    if m.max() > 1.0:
        m = m / 255.0

    m = np.clip(m, 0.0, 1.0)
    m_color = np.zeros_like(img, dtype=np.float32)

    # color: red for lesion regions
    m_color[..., 2] = m  # BGR -> R channel

    img_f = img.astype(np.float32) / 255.0

    overlay = img_f * (1 - alpha * m[..., None]) + m_color * (alpha * m[..., None])
    overlay = np.clip(overlay * 255.0, 0, 255).astype(np.uint8)
    return overlay


def get_bounding_boxes(mask, thresh=0.5, min_area=50):
    """
    Extract bounding boxes from a probability or binary mask.

    Args:
        mask:  HxW mask (0–1, 0–255, or probabilities)
        thresh: threshold to binarize if mask is float
        min_area: minimum area in pixels to keep a box

    Returns:
        List of (x, y, w, h) boxes in mask coordinates.
    """
    m = mask.copy().astype(np.float32)
    if m.max() > 1.0:
        m = m / 255.0

    # binarize
    _, m_bin = cv2.threshold((m * 255).astype(np.uint8), int(thresh * 255), 255, cv2.THRESH_BINARY)

    contours, _ = cv2.findContours(m_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w * h >= min_area:
            boxes.append((x, y, w, h))

    return boxes
