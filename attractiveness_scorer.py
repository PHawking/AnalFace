"""ML beauty prediction using ResNet18 trained on SCUT-FBP5500."""

import os

import cv2
import numpy as np

import config

# Lazy imports for torch (may not be installed)
_torch = None
_torchvision_transforms = None
_models = None


def _import_torch():
    """Lazy import torch and torchvision."""
    global _torch, _torchvision_transforms, _models
    if _torch is not None:
        return True
    try:
        import torch
        import torchvision.transforms as transforms
        import torchvision.models as models
        _torch = torch
        _torchvision_transforms = transforms
        _models = models
        return True
    except ImportError:
        return False


class AttractivenessScorer:
    """Predicts attractiveness using a ResNet18 model."""

    def __init__(self):
        self.model = None
        self.available = False
        self.transform = None
        self._frame_count = 0
        self._cached_score = None
        self._load_model()

    def _load_model(self):
        """Load the beauty prediction model."""
        if not os.path.exists(config.BEAUTY_MODEL):
            print("ML beauty model not found. Using symmetry+proportions only.")
            return

        if not _import_torch():
            print("PyTorch not installed. ML beauty prediction disabled.")
            return

        try:
            # Build ResNet18 with single output
            self.model = _models.resnet18(weights=None)
            self.model.fc = _torch.nn.Linear(self.model.fc.in_features, 1)

            # Load trained weights
            state_dict = _torch.load(
                config.BEAUTY_MODEL,
                map_location=_torch.device("cpu"),
                weights_only=True,
            )
            self.model.load_state_dict(state_dict)
            self.model.eval()

            self.transform = _torchvision_transforms.Compose([
                _torchvision_transforms.ToPILImage(),
                _torchvision_transforms.Resize(config.BEAUTY_INPUT_SIZE),
                _torchvision_transforms.ToTensor(),
                _torchvision_transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ])

            self.available = True
            print("ML beauty model loaded.")

        except Exception as e:
            print(f"Failed to load beauty model: {e}")
            self.model = None

    def predict(self, face_crop):
        """Predict attractiveness score from a face crop.

        Only runs every BEAUTY_PREDICT_INTERVAL frames for performance.

        Args:
            face_crop: BGR face image.

        Returns:
            float from 0.0 to 1.0 (normalized from model's 1-5 scale),
            or None if unavailable.
        """
        if not self.available or face_crop is None or face_crop.size == 0:
            return self._cached_score

        self._frame_count += 1
        if self._frame_count % config.BEAUTY_PREDICT_INTERVAL != 1 and self._cached_score is not None:
            return self._cached_score

        try:
            # Convert BGR to RGB
            rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
            tensor = self.transform(rgb).unsqueeze(0)

            with _torch.no_grad():
                score = self.model(tensor).item()

            # Clamp to 1-5 range, normalize to 0-1
            score = max(1.0, min(5.0, score))
            normalized = (score - 1.0) / 4.0

            self._cached_score = normalized
            return normalized

        except Exception as e:
            print(f"Beauty prediction error: {e}")
            return self._cached_score

    def reset(self):
        """Reset cached score."""
        self._cached_score = None
        self._frame_count = 0
