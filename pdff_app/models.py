from hashlib import file_digest
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchvision.models import convnext_tiny


MODEL_FILES = {
    "bmode": "convBase-NS.pth",
    "qus": "conv2QUS-NS.pth",
}


class ConvPDFF(nn.Module):
    """Inference layout for the existing one-channel BaseConv and MultiModalConv weights."""

    def __init__(self, mode: str):
        super().__init__()
        self.mode = mode
        backbone = convnext_tiny(weights=None)
        backbone.features[0][0] = nn.Conv2d(1, 96, kernel_size=4, stride=4, bias=True)
        image_features = backbone.classifier[2].in_features
        backbone.classifier[2] = nn.Identity()
        self.image_extractor = backbone
        if mode == "qus":
            self.scalar_norm = nn.BatchNorm1d(2)
        self.fc_features = nn.Sequential(
            nn.Linear(image_features + (2 if mode == "qus" else 0), 384),
            nn.BatchNorm1d(384), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(384, 64), nn.BatchNorm1d(64), nn.GELU(), nn.Dropout(0.1),
        )
        self.fc_decision = nn.Linear(64, 1)

    def forward(self, images, qus=None):
        features = self.image_extractor(images)
        if self.mode == "qus":
            features = torch.cat((features, self.scalar_norm(qus)), dim=1)
        return self.fc_decision(self.fc_features(features))


class Predictor:
    def __init__(self, directory: Path, mode: str, device: str = "cpu"):
        path = directory / MODEL_FILES[mode]
        if not path.is_file():
            raise ValueError(f"模型資料夾缺少 {path.name}。")
        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("目前的執行環境沒有可用的 CUDA。")
        self.device = torch.device(device)
        with path.open("rb") as stream:
            self.checksum = file_digest(stream, "sha256").hexdigest()
            stream.seek(0)
            state = torch.load(stream, map_location="cpu", weights_only=True)
        self.mode = mode
        self.model = ConvPDFF(mode)
        self.model.load_state_dict(state, strict=True)
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def predict(self, arrays: list[np.ndarray], qus: tuple[float, float] | None) -> np.ndarray:
        batch = torch.from_numpy(np.stack(arrays)).to(self.device)
        values = None
        if self.mode == "qus":
            if qus is None:
                raise ValueError("選用的預測模式需要 TAI 與 TSI。")
            values = torch.tensor(qus, device=self.device, dtype=torch.float32).repeat(len(arrays), 1)
        results = self.model(batch, values).flatten().cpu().numpy()
        if not np.isfinite(results).all():
            raise ValueError("模型產生了無效的數值。")
        return results
