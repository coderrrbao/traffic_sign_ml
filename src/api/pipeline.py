from pathlib import Path

import cv2
import numpy as np
import torch

from src.dataset.labels import CLASS_NAMES_VI
from src.detection.yolo_detector import (
    load_yolo_model,
    predict_yolo_boxes,
    resolve_yolo_device,
)
from src.preprocessing.cnn import preprocess_cnn_crop
from src.preprocessing.common import crop_roi
from src.model.custom_cnn import load_custom_cnn


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CNN_PATH = (
    PROJECT_ROOT
    / 'models'
    / 'model_v4_yolo_cnn_rtx3050.pt'
)
DEFAULT_DETECTOR_PATH = (
    PROJECT_ROOT
    / 'models'
    / 'yolo_v4_multiscene.pt'
)
INPUT_SIZE = 32
NUM_CLASSES = 43
MIN_CNN_CONFIDENCE = 0.95


def decode_image(image_bytes: bytes) -> np.ndarray:
    if not image_bytes:
        raise ValueError('Ảnh đầu vào rỗng.')
    image = cv2.imdecode(
        np.frombuffer(image_bytes, dtype=np.uint8),
        cv2.IMREAD_COLOR,
    )
    if image is None:
        raise ValueError('Không thể giải mã ảnh đầu vào.')
    return image


class TrafficSignPipeline:
    def __init__(
        self,
        cnn_path: Path = DEFAULT_CNN_PATH,
        detector_path: Path = DEFAULT_DETECTOR_PATH,
        device: str = 'cpu',
        confidence: float = 0.25,
        image_size: int = 640,
    ) -> None:
        if not 0 <= confidence <= 1:
            raise ValueError('confidence phải nằm trong [0, 1].')
        if image_size < INPUT_SIZE:
            raise ValueError(f'image_size phải >= {INPUT_SIZE}.')

        resolved_device = resolve_yolo_device(device)
        self.device = (
            torch.device(f'cuda:{resolved_device}')
            if isinstance(resolved_device, int)
            else torch.device('cpu')
        )
        self.yolo_device = str(resolved_device)
        self.confidence = confidence
        self.image_size = image_size
        self.cnn = load_custom_cnn(
            cnn_path,
            self.device,
            NUM_CLASSES,
            INPUT_SIZE,
        )
        self.detector = load_yolo_model(detector_path)

    def predict(
        self,
        image_bytes: bytes,
        confidence: float | None = None,
    ) -> list[dict[str, object]]:
        detection_confidence_threshold = (
            self.confidence if confidence is None else confidence
        )
        if not 0 <= detection_confidence_threshold <= 1:
            raise ValueError('confidence phải nằm trong [0, 1].')

        image = decode_image(image_bytes)
        detections = predict_yolo_boxes(
            self.detector,
            image,
            confidence=detection_confidence_threshold,
            image_size=self.image_size,
            device=self.yolo_device,
        )
        predictions = []
        for box, detection_confidence in detections:
            crop = crop_roi(image, box)
            inputs = (
                preprocess_cnn_crop(crop, INPUT_SIZE)
                .unsqueeze(0)
                .to(self.device)
            )
            with torch.inference_mode():
                probabilities = torch.softmax(self.cnn(inputs), dim=1)[0]
            class_id = int(probabilities.argmax().item())
            class_confidence = float(probabilities[class_id].item())
            if class_confidence < MIN_CNN_CONFIDENCE:
                continue
            predictions.append(
                {
                    'bbox': list(box),
                    'class_id': class_id,
                    'class_name': CLASS_NAMES_VI[class_id],
                    'confidence': class_confidence,
                    'detection_confidence': detection_confidence,
                }
            )
        return predictions
