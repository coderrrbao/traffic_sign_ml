import argparse
from pathlib import Path
import sys

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
import torch

from src.dataset.labels import CLASS_NAMES_VI
from src.detection.yolo_detector import (
    load_yolo_model,
    predict_yolo_boxes,
)
from src.preprocessing.cnn import preprocess_cnn_crop
from src.preprocessing.common import crop_roi
from src.model.custom_cnn import CustomCNN, load_custom_cnn
from src.dataset.gtsrb import INPUT_SIZE, NUM_CLASSES, resolve_torch_device

DEFAULT_MODEL_PATH = (
    PROJECT_ROOT
    / 'models'
    / 'model_v4_yolo_cnn_rtx3050.pt'
)
DEFAULT_MULTISCENE_DETECTOR_PATH = (
    PROJECT_ROOT
    / 'models'
    / 'yolo_v4_multiscene.pt'
)


def gradcam_overlay(
    model: CustomCNN,
    crop: np.ndarray,
    device: torch.device,
) -> tuple[np.ndarray, int, float]:
    tensor = preprocess_cnn_crop(crop, 32).unsqueeze(0).to(device)
    activations = []
    gradients = []

    def capture_activation(*hook_args):
        output = hook_args[-1]
        activations.append(output)
        output.register_hook(lambda gradient: gradients.append(gradient))

    handle = model.features[10].register_forward_hook(capture_activation)
    try:
        model.zero_grad(set_to_none=True)
        logits = model(tensor)
        probabilities = torch.softmax(logits, dim=1)
        class_id = int(logits.argmax(dim=1).item())
        confidence = float(probabilities[0, class_id].item())
        logits[0, class_id].backward()
    finally:
        handle.remove()

    if not activations or not gradients:
        raise RuntimeError('Không thu được activation/gradient cho Grad-CAM.')
    activation = activations[0].detach()
    gradient = gradients[0].detach()
    channel_weights = gradient.mean(dim=(2, 3), keepdim=True)
    heatmap = torch.relu((channel_weights * activation).sum(dim=1))[0]
    heatmap = heatmap - heatmap.min()
    maximum = heatmap.max()
    if maximum > 0:
        heatmap = heatmap / maximum
    heatmap_array = (
        heatmap.cpu().numpy() * 255
    ).astype(np.uint8)
    heatmap_array = cv2.resize(
        heatmap_array,
        (crop.shape[1], crop.shape[0]),
        interpolation=cv2.INTER_LINEAR,
    )
    color_map = cv2.applyColorMap(heatmap_array, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(crop, 0.55, color_map, 0.45, 0)
    return overlay, class_id, confidence


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            'V4 dùng YOLO đa cảnh phát hiện biển, custom CNN phân loại và Grad-CAM '
            'trực quan hóa vùng ảnh ảnh hưởng đến quyết định.'
        )
    )
    parser.add_argument('--image', required=True, help='Ảnh toàn cảnh đầu vào.')
    parser.add_argument(
        '--cnn',
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help='Checkpoint custom CNN đã train.',
    )
    parser.add_argument(
        '--detector',
        type=Path,
        default=DEFAULT_MULTISCENE_DETECTOR_PATH,
        help='Checkpoint YOLO đa cảnh V4 đã train.',
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=(
            PROJECT_ROOT
            / 'src'
            / 'experiments'
            / 'Experiment_4'
            / 'results'
            / 'predictions'
            / 'v4_gradcam.png'
        ),
        help='Ảnh đầu ra có box, nhãn CNN và heatmap Grad-CAM.',
    )
    parser.add_argument('--confidence', type=float, default=0.25)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument(
        '--device',
        choices=('auto', 'cpu', '0'),
        default='0',
    )
    args = parser.parse_args()
    if not 0 <= args.confidence <= 1:
        parser.error('--confidence phải nằm trong [0, 1].')
    if args.imgsz < 32:
        parser.error('--imgsz phải >= 32.')
    image_path = Path(args.image)
    for path in (image_path, args.cnn, args.detector):
        if not path.is_file():
            raise FileNotFoundError(f'Không tìm thấy file: {path}')

    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f'OpenCV không đọc được ảnh: {image_path}')
    device = resolve_torch_device(args.device)
    model = load_custom_cnn(args.cnn, device, NUM_CLASSES, INPUT_SIZE)
    detector = load_yolo_model(args.detector)
    detections = predict_yolo_boxes(
        detector,
        image,
        confidence=args.confidence,
        image_size=args.imgsz,
        device=args.device,
    )

    output = image.copy()
    for box, detection_confidence in detections:
        x1, y1, x2, y2 = box
        crop = crop_roi(image, box)
        if crop.size == 0:
            continue
        overlay, class_id, class_confidence = gradcam_overlay(
            model,
            crop,
            device,
        )
        output[y1:y2, x1:x2] = overlay
        cv2.rectangle(output, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = (
            f'Class {class_id} cnn={class_confidence:.2f} '
            f'yolo={detection_confidence:.2f}'
        )
        cv2.putText(
            output,
            label,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
        print(
            f'ROI={box} -> ClassId={class_id} '
            f'({CLASS_NAMES_VI[class_id]}), '
            f'CNN={class_confidence:.3f}, YOLO={detection_confidence:.3f}'
        )

    if not detections:
        print('[WARNING] YOLO không phát hiện ROI nào.')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), output):
        raise OSError(f'Không lưu được ảnh Grad-CAM: {args.output}')
    print(f'[SUCCESS] Đã lưu V4 YOLO + CNN + Grad-CAM: {args.output.resolve()}')


if __name__ == '__main__':
    main()
