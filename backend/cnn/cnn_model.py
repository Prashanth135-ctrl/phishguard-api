# ============================================================
# PhishGuard AI - cnn/cnn_model.py
# ResNet50 visual classifier for phishing detection.
# Downloads ~100MB pretrained weights on first run (ImageNet).
#
# From architecture doc 3.1:
#   Architecture: ResNet50 (ImageNet pretrained, fine-tuned head)
#   Input:  224×224 screenshot
#   Output: P_cnn ∈ [0,1]
#   Weight: 0.20 in Tier 3 / 0.30 in Tier 4
#   Latency: ~100ms (frozen backbone, only head is active)
#
# Preprocessing pipeline (from doc 2.3):
#   Screenshot (bytes) → PIL.Image → Resize(224×224)
#   → ToTensor → Normalize(ImageNet μ,σ) → [1, 3, 224, 224]
# ============================================================

import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T
from PIL import Image
import io

NUM_CLASSES = 2  # 0 = legitimate, 1 = phishing

class PhishCNN(nn.Module):
    """
    ResNet50 with a custom classification head.
    Pre-trained on ImageNet (learns general visual features),
    then fine-tuned on phishing screenshots.
    """
    def __init__(self, freeze_backbone: bool = True):
        super().__init__()
        # Load pretrained ResNet50
        self.backbone = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)

        # Freeze backbone — only train the final classifier head
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

        # Replace the final layer with our binary classifier
        in_features = self.backbone.fc.in_features  # 2048
        self.backbone.fc = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, NUM_CLASSES)
        )

    def forward(self, x):
        return self.backbone(x)

    def predict_proba(self, x) -> float:
        """Return P_cnn ∈ [0,1] — probability that the image is a phishing page."""
        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            probs  = torch.softmax(logits, dim=1)
            return probs[0, 1].item()  # phishing probability

    def unfreeze_last_block(self):
        """Unfreeze the last block of the ResNet backbone (layer4) for fine-tuning."""
        for param in self.backbone.layer4.parameters():
            param.requires_grad = True


# Image preprocessing — must match ImageNet normalization (doc 2.3)
TRANSFORM = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(
        mean=[0.485, 0.456, 0.406],  # ImageNet mean
        std= [0.229, 0.224, 0.225]   # ImageNet std
    )
])


def preprocess_screenshot(screenshot_bytes: bytes) -> torch.Tensor:
    """Convert raw screenshot bytes into a model-ready tensor [1, 3, 224, 224]."""
    img = Image.open(io.BytesIO(screenshot_bytes)).convert('RGB')
    return TRANSFORM(img).unsqueeze(0)  # shape: (1, 3, 224, 224)


def load_cnn(weights_path: str = None) -> PhishCNN:
    """Load CNN model with optional trained weights."""
    model = PhishCNN(freeze_backbone=True)

    if weights_path:
        try:
            state = torch.load(weights_path, map_location='cpu', weights_only=True)
            model.load_state_dict(state)
            print(f"[PhishGuard] CNN weights loaded from {weights_path}")
        except Exception as e:
            print(f"[PhishGuard] Could not load CNN weights: {e}")
            print("[PhishGuard] Using ImageNet features only (baseline detection)")

    model.eval()
    return model
