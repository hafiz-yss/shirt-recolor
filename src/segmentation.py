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
        output = model(input_batch)["out"][0]

    output_predictions = output.argmax(0)
    person_mask = (output_predictions == 15).cpu().numpy().astype(np.uint8)
    person_mask = cv2.resize(person_mask, (width, height), interpolation=cv2.INTER_NEAREST)

    if np.sum(person_mask) == 0:
        return None, input_image

    return person_mask, input_image
