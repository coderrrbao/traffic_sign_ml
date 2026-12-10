from pathlib import Path

import torch
import torch.nn as nn


class CustomCNN(nn.Module):
    def __init__(self, num_classes: int = 43) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),  
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def load_custom_cnn(
    checkpoint_path: Path,
    device: torch.device,
    num_classes: int = 43,
    input_size: int = 32,
) -> CustomCNN:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f'Không tìm thấy checkpoint CNN: {checkpoint_path}')
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )
    if (
        checkpoint.get('num_classes') != num_classes
        or checkpoint.get('input_size') != input_size
        or 'state_dict' not in checkpoint
    ):
        raise ValueError(f'Checkpoint CNN không đúng cấu hình: {checkpoint_path}')
    model = CustomCNN(num_classes=num_classes).to(device)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    return model
