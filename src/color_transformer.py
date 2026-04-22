import cv2
import numpy as np
from PIL import Image


def hex_to_hsv(hex_color):
    """Converts a hex color string (e.g., '#RRGGBB') to HSV (H, S, V)."""
    hex_color = hex_color.lstrip("#")
    rgb = tuple(int(hex_color[i : i + 2], 16) for i in (0, 2, 4))
    rgb_normalized = np.array([[rgb]], dtype=np.uint8)
    hsv = cv2.cvtColor(rgb_normalized, cv2.COLOR_RGB2HSV)
    return hsv[0][0]


def change_shirt_color(original_image_pil, shirt_mask, target_hex_color):
    """Shifts the hue channel of the masked shirt region in HSV space."""
    if shirt_mask is None or np.sum(shirt_mask) == 0:
        return original_image_pil

    original_image_cv = cv2.cvtColor(np.array(original_image_pil), cv2.COLOR_RGB2BGR)
    hsv_image = cv2.cvtColor(original_image_cv, cv2.COLOR_BGR2HSV)
    target_hue = hex_to_hsv(target_hex_color)[0]

    mask_indices = shirt_mask == 1
    hsv_image[:, :, 0][mask_indices] = target_hue
    processed_bgr = cv2.cvtColor(hsv_image, cv2.COLOR_HSV2BGR)

    final_output_bgr = original_image_cv.copy()
    final_output_bgr[mask_indices] = processed_bgr[mask_indices]
    return Image.fromarray(cv2.cvtColor(final_output_bgr.astype(np.uint8), cv2.COLOR_BGR2RGB))
