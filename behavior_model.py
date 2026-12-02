# behavior_model.py
import cv2
import torch
import torch.nn as nn
from torchvision import models, transforms
import numpy as np

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# VERIFY: set this to the ImageFolder class order used during training.
# Most likely: ['normal','suspicious'] -> 0: normal, 1: suspicious
IDX_TO_LABEL_BEHAV = {0: "normal", 1: "suspicious"}

_behavior_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


def preprocess_face_crop(face_bgr: np.ndarray):
    """Convert BGR face crop into normalized model input tensor or return None."""
    if face_bgr is None:
        return None
    if face_bgr.ndim != 3 or face_bgr.shape[2] != 3:
        return None
    h, w, _ = face_bgr.shape
    if h < 20 or w < 20:
        return None

    if face_bgr.dtype != np.uint8:
        face_bgr = (np.clip(face_bgr, 0, 255)).astype(np.uint8)

    x = _behavior_transform(face_bgr).unsqueeze(0).to(DEVICE)
    return x


def load_behavior_model(weights_path: str):
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(IDX_TO_LABEL_BEHAV))
    try:
        state = torch.load(weights_path, map_location=DEVICE)
        model.load_state_dict(state)
    except Exception as e:
        print(f"[ERROR] Failed to load behavior model '{weights_path}': {e}")
        raise
    model.to(DEVICE)
    model.eval()
    return model


def predict_behavior(model, face_bgr: np.ndarray):
    """Return (label, score). Safe default: ('normal', 0.0). Prints probs for debug."""
    if face_bgr is None:
        return "normal", 0.0

    x = preprocess_face_crop(face_bgr)
    if x is None:
        return "normal", 0.0

    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
        # debug: uncomment to inspect model outputs
        # print("BEHAV PROBS:", probs)

        idx = int(probs.argmax())
        label = IDX_TO_LABEL_BEHAV.get(idx, "normal")
        score = float(probs[idx])

    return label, score
