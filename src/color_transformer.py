import cv2
import numpy as np
from PIL import Image

def hex_to_hsv(hex_color):
    """Converts a hex color string (e.g., '#RRGGBB') to HSV (H, S, V)."""
    hex_color = hex_color.lstrip('#')
    rgb = tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
    rgb_normalized = np.array([[rgb]], dtype=np.uint8)
    hsv = cv2.cvtColor(rgb_normalized, cv2.COLOR_RGB2HSV)
    return hsv[0][0]

def hex_to_lab(hex_color):
    """Converts a hex color string (e.g., '#RRGGBB') to CIELAB (L, a, b)."""
    hex_color = hex_color.lstrip('#')
    rgb = tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
    rgb_normalized = np.array([[rgb]], dtype=np.uint8)
    lab = cv2.cvtColor(cv2.cvtColor(rgb_normalized, cv2.COLOR_RGB2BGR), cv2.COLOR_BGR2Lab)
    return lab[0][0]

def is_grayscale_shirt(hsv_image, mask):
    """Checks if the masked shirt region is primarily grayscale (low saturation)."""
    if mask is None or np.sum(mask) == 0:
        return True
    # Extract saturation channel for masked pixels
    s_channel = hsv_image[:, :, 1]
    masked_s = s_channel[mask == 1]
    avg_saturation = np.mean(masked_s)
    # Threshold: if average saturation is below 30 (out of 255), consider it grayscale
    return avg_saturation < 30

def change_shirt_color(original_image_pil, shirt_mask, target_hex_color, method='lab'):
    """
    Changes the shirt color using the specified method:
    - 'hsv': Preserves original saturation/value and shifts the hue. Best for natural colored shirts.
    - 'lab': Direct colorization using CIELAB. Best for grayscale or drastic color changes.
    """
    if shirt_mask is None or np.sum(shirt_mask) == 0:
        return original_image_pil

    # Convert PIL Image to OpenCV format (BGR)
    original_image_cv = cv2.cvtColor(np.array(original_image_pil), cv2.COLOR_RGB2BGR)
    mask_indices = shirt_mask == 1

    if method == 'hsv':
        # --- HSV METHOD ---
        hsv_image = cv2.cvtColor(original_image_cv, cv2.COLOR_BGR2HSV)
        target_hsv = hex_to_hsv(target_hex_color)
        target_hue = target_hsv[0]
        
        # Apply Hue shift while preserving original texture and saturation
        hsv_image[:, :, 0][mask_indices] = target_hue
        processed_bgr = cv2.cvtColor(hsv_image, cv2.COLOR_HSV2BGR)
    else:
        # --- CIELAB METHOD ---
        lab_image = cv2.cvtColor(original_image_cv, cv2.COLOR_BGR2Lab).astype(np.float32)
        l_channel, a_channel, b_channel = cv2.split(lab_image)
        
        target_lab = hex_to_lab(target_hex_color).astype(np.float32)
        target_l, target_a, target_b = target_lab
        
        # Lightness Variation Extraction
        original_l_shirt = l_channel[mask_indices]
        mean_original_l = np.mean(original_l_shirt)
        l_variation = original_l_shirt - mean_original_l
        
        l_channel[mask_indices] = np.clip(target_l + l_variation, 0, 255)
        a_channel[mask_indices] = target_a
        b_channel[mask_indices] = target_b
        
        processed_lab = cv2.merge([l_channel, a_channel, b_channel]).astype(np.uint8)
        processed_bgr = cv2.cvtColor(processed_lab, cv2.COLOR_Lab2BGR)

    # Apply processed region through the mask
    final_output_bgr = original_image_cv.copy()
    final_output_bgr[mask_indices] = processed_bgr[mask_indices]

    return Image.fromarray(cv2.cvtColor(final_output_bgr.astype(np.uint8), cv2.COLOR_BGR2RGB))
