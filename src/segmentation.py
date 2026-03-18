import torch
import torchvision
import torchvision.transforms as T
from PIL import Image
import numpy as np
import cv2

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = torchvision.models.segmentation.deeplabv3_resnet101(pretrained=True)
model.eval()
model.to(device)

preprocess = T.Compose([
    T.Resize(520),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def get_person_mask(image_path):
    """Detects a person (VOC class 15) and returns a binary mask."""
    input_image = Image.open(image_path).convert("RGB")
    width, height = input_image.size

    input_batch = preprocess(input_image).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(input_batch)["out"][0]

    output_predictions = output.argmax(0)
    person_mask = (output_predictions == 15).cpu().numpy().astype(np.uint8)
    person_mask = cv2.resize(person_mask, (width, height), interpolation=cv2.INTER_NEAREST)

    if np.sum(person_mask) == 0:
        return None, input_image

    return person_mask, input_image
