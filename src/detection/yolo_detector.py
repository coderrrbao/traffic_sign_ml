from pathlib import Path
import shutil
from typing import List, Tuple, Union

import cv2
import numpy as np


BoundingBox = Tuple[int, int, int, int]


def resolve_yolo_device(device: Union[str, int]):
    if isinstance(device, int):
        try:
            import torch
        except ImportError as error:
            raise ImportError(
                'Thiếu PyTorch; cài dependency từ requirements.txt trước.'
            ) from error
        if not torch.cuda.is_available():
            raise RuntimeError(
                'Đã yêu cầu GPU nhưng PyTorch/CUDA hiện không khả dụng. '
                'Cài bản PyTorch hỗ trợ CUDA tương thích driver NVIDIA.'
            )
        if device < 0 or device >= torch.cuda.device_count():
            raise ValueError(f'Không tồn tại CUDA device {device}.')
        return device
    if device == 'auto':
        try:
            import torch
        except ImportError as error:
            raise ImportError(
                'Thiếu PyTorch; cài dependency từ requirements.txt trước.'
            ) from error
        return 0 if torch.cuda.is_available() else 'cpu'
    if device.isdigit():
        try:
            import torch
        except ImportError as error:
            raise ImportError(
                'Thiếu PyTorch; cài dependency từ requirements.txt trước.'
            ) from error
        if not torch.cuda.is_available():
            raise RuntimeError(
                'Đã yêu cầu GPU nhưng PyTorch/CUDA hiện không khả dụng. '
                'Cài bản PyTorch hỗ trợ CUDA tương thích driver NVIDIA.'
            )
        return int(device)
    if device != 'cpu':
        raise ValueError("device phải là 'auto', 'cpu' hoặc chỉ số GPU như '0'.")
    return 'cpu'


def load_yolo_model(weights_path: Path):
    if not weights_path.is_file():
        raise FileNotFoundError(f'Không tìm thấy trọng số YOLO: {weights_path}')
    try:
        from ultralytics import YOLO
    except ImportError as error:
        raise ImportError(
            'Thiếu Ultralytics. Cài dependency từ requirements.txt trước.'
        ) from error
    return YOLO(str(weights_path))


def train_yolo_detector(
    dataset_yaml: Path,
    weights_path: Path,
    run_dir: Path,
    epochs: int = 10,
    image_size: int = 256,
    batch_size: int = 2,
    device: str = '0',
) -> Path:
    if epochs < 1 or image_size < 32 or batch_size < 1:
        raise ValueError('epochs, image_size hoặc batch_size không hợp lệ.')
    try:
        from ultralytics import YOLO
    except ImportError as error:
        raise ImportError(
            'Thiếu Ultralytics. Cài dependency từ requirements.txt trước.'
        ) from error

    model = YOLO('yolo11n.pt')
    model.train(
        data=str(dataset_yaml),
        epochs=epochs,
        imgsz=image_size,
        batch=batch_size,
        device=resolve_yolo_device(device),
        workers=0,
        cache=False,
        amp=True,
        project=str(run_dir.parent),
        name=run_dir.name,
        exist_ok=True,
        patience=max(3, min(8, epochs // 2)),
        seed=42,
        verbose=True,
    )
    best_weights = Path(model.trainer.best)
    if not best_weights.is_file():
        raise FileNotFoundError(
            f'YOLO kết thúc nhưng không tìm thấy trọng số tốt nhất: {best_weights}'
        )
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_weights, weights_path)
    return weights_path


def predict_yolo_boxes(
    detector,
    image: np.ndarray,
    confidence: float = 0.25,
    image_size: int = 640,
    device: Union[str, int] = 'cpu',
) -> List[Tuple[BoundingBox, float]]:
    if image is None or image.size == 0:
        raise ValueError('Ảnh đầu vào YOLO không hợp lệ hoặc rỗng.')
    results = detector.predict(
        source=image,
        imgsz=image_size,
        conf=confidence,
        device=resolve_yolo_device(device),
        workers=0,
        verbose=False,
    )
    if not results:
        return []

    return yolo_result_boxes(results[0], image.shape)


def yolo_result_boxes(
    result,
    image_shape: Tuple[int, ...],
) -> List[Tuple[BoundingBox, float]]:
    if result.boxes is None:
        return []

    boxes = result.boxes.xyxy.cpu().numpy()
    scores = result.boxes.conf.cpu().numpy()
    image_height, image_width = image_shape[:2]
    detections = []
    for raw_box, score in zip(boxes, scores):
        x1, y1, x2, y2 = (int(round(value)) for value in raw_box)
        box = (
            max(0, min(image_width, x1)),
            max(0, min(image_height, y1)),
            max(0, min(image_width, x2)),
            max(0, min(image_height, y2)),
        )
        if box[2] > box[0] and box[3] > box[1]:
            detections.append((box, float(score)))
    return detections
