# gaze_model.py
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IDX_TO_LABEL = {0: "center", 1: "right", 2: "left"}

GazeTransform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


def load_gaze_model(weights_path: str):
    """Load trained ResNet50 gaze model."""
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(IDX_TO_LABEL))

    state = torch.load(weights_path, map_location=DEVICE)
    model.load_state_dict(state)

    model.to(DEVICE)
    model.eval()
    return model


def preprocess_eye_bgr(eye_bgr: np.ndarray) -> torch.Tensor:
    """Convert BGR eye crop to model input tensor."""
    if eye_bgr is None:
        return None

    eye_rgb = eye_bgr[:, :, ::-1]  # BGR -> RGB
    pil_img = Image.fromarray(eye_rgb)
    tensor = GazeTransform(pil_img).unsqueeze(0).to(DEVICE)
    return tensor


def predict_gaze(model, eye_bgr: np.ndarray) -> str:
    """Return 'center' / 'left' / 'right'."""
    if eye_bgr is None:
        return "unknown"

    x = preprocess_eye_bgr(eye_bgr)
    if x is None:
        return "unknown"

    with torch.no_grad():
        logits = model(x)
        idx = logits.argmax(1).item()

    return IDX_TO_LABEL[idx]
