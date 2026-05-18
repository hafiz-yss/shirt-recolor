import torch
import torchvision
from torchvision.models.segmentation import DeepLabV3_ResNet101_Weights
import torchvision.transforms as T
from PIL import Image, ImageOps
import numpy as np
import cv2

class SegmentationModel:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.preprocess = T.Compose([
            T.Resize(520),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def load_model(self):
        """Loads the pre-trained DeepLabV3 model lazily."""
        if self.model is None:
            weights = DeepLabV3_ResNet101_Weights.DEFAULT
            self.model = torchvision.models.segmentation.deeplabv3_resnet101(weights=weights)
            self.model.eval()
            self.model.to(self.device)
        return self.model

_model_handler = SegmentationModel()


def get_person_mask(image_input):
    """
    Detects a person (COCO/VOC class 15) in the given image path or PIL Image
    and returns a binary (H, W) mask along with the RGB PIL image.
    """
    model = _model_handler.load_model()
    device = _model_handler.device
    preprocess = _model_handler.preprocess

    if isinstance(image_input, Image.Image):
        input_image = ImageOps.exif_transpose(image_input).convert("RGB")
    else:
        input_image = Image.open(image_input)
        input_image = ImageOps.exif_transpose(input_image).convert("RGB")
    width, height = input_image.size

    input_tensor = preprocess(input_image)
    input_batch = input_tensor.unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(input_batch)['out'][0]

    output_predictions = output.argmax(0)
    person_mask = (output_predictions == 15).cpu().numpy().astype(np.uint8)
    person_mask = cv2.resize(person_mask, (width, height), interpolation=cv2.INTER_NEAREST)

    if np.sum(person_mask) == 0:
        return None, input_image

    return person_mask, input_image

def refine_mask_to_shirt(original_image_pil, person_mask, fg_seeds=None, bg_seeds=None, threshold=20):
    """
    Refines the person mask using a Region Growing (Flood Fill) approach.
    - Grows from fg_seeds within a similarity 'threshold'.
    - Uses person_mask as a hard boundary to prevent leaking.
    - Uses bg_seeds as manual 'barriers'.
    """
    if person_mask is None:
        w, h = original_image_pil.size
        return np.zeros((h, w), dtype=np.uint8)
    
    if not fg_seeds:
        # Fallback to GrabCut or simple torso logic if no seeds
        # For now, return a blank mask to encourage interaction
        return np.zeros_like(person_mask)

    # Convert PIL Image to OpenCV (BGR)
    image_cv = cv2.cvtColor(np.array(original_image_pil), cv2.COLOR_RGB2BGR)
    
    # Pre-process: Smooth to handle fabric texture and micro-noise
    # This prevents the flood fill from getting "stuck" on tiny dark pixels
    image_cv = cv2.medianBlur(image_cv, 5)
    
    h, w = image_cv.shape[:2]
    
    # --- PHASE 1: Setup the Flood Mask ---
    # OpenCV floodFill needs a mask that is (h+2, w+2)
    # 0 = Fillable, 1 = Barrier
    working_mask = np.zeros((h + 2, w + 2), np.uint8)
    
    # 1. Block everything outside the person mask
    working_mask[1:-1, 1:-1][person_mask == 0] = 1
    
    # 2. Block areas marked by background seeds (Barriers)
    if bg_seeds:
        for (x, y) in bg_seeds:
            # Block a small area around the background seed
            cv2.circle(working_mask, (int(x)+1, int(y)+1), 5, 1, -1)

    # --- PHASE 2: Perform Flood Fill from all FG seeds ---
    # We use a separate mask to store the cumulative result of all seeds
    final_shirt_mask = np.zeros((h, w), np.uint8)
    
    # loDiff and upDiff define the similarity threshold
    diff = (threshold, threshold, threshold)
    
    # Flag: Use 4-connectivity, fill mask only, and comparison is FIXED to the seed color
    # (Fixed is safer for shirts to prevent it from slowly "drifting" into skin color)
    flags = 4 | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE | (255 << 8)

    for (x, y) in fg_seeds:
        # Check if this point is already filled in the final result
        if final_shirt_mask[y, x] == 0:
            # temp_mask for this specific seed
            temp_flood_mask = working_mask.copy()
            
            # This fills temp_flood_mask with 255 where the region grew
            cv2.floodFill(image_cv, temp_flood_mask, (x, y), 255, diff, diff, flags)
            
            # Extract only the newly filled pixels (value 255 in the (h+2, w+2) mask)
            filled_region = temp_flood_mask[1:-1, 1:-1] == 255
            final_shirt_mask[filled_region] = 1

    return final_shirt_mask
