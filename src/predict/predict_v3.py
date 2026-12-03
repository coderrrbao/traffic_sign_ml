import argparse
from pathlib import Path
import sys
from typing import List, Tuple

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import joblib
import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from src.preprocessing.common import crop_roi, resize_image
from src.preprocessing.hog import extract_hog_feature
from src.dataset.labels import CLASS_NAMES_VI
from src.detection.hsv_detector import BoundingBox, detect_traffic_sign_rois
from src.detection.yolo_detector import (
    load_yolo_model,
    predict_yolo_boxes,
    resolve_yolo_device,
)


DEFAULT_MODEL_PATH = (
    PROJECT_ROOT
    / 'models'
    / 'model_v3_hog_svm.pkl'
)
DEFAULT_DETECTOR_PATH = (
    PROJECT_ROOT
    / 'models'
    / 'yolo_v3_sign.pt'
)


def detect_and_classify(
    image: np.ndarray,
    model,
    min_area: int = 300,
    detector=None,
    confidence: float = 0.25,
    image_size: int = 640,
    device: str = 'cpu',
) -> Tuple[np.ndarray, List[Tuple[BoundingBox, int]]]:
    if detector is None:
        candidate_boxes = [
            (box, 1.0)
            for box in detect_traffic_sign_rois(image, min_area=min_area)
        ]
    else:
        candidate_boxes = predict_yolo_boxes(
            detector,
            image,
            confidence=confidence,
            image_size=image_size,
            device=device,
        )
    annotated = image.copy()
    rgb_image = Image.fromarray(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
    drawer = ImageDraw.Draw(rgb_image)
    font_size = max(14, round(min(image.shape[:2]) / 25))
    font = ImageFont.truetype(font_manager.findfont('DejaVu Sans'), font_size)
    line_width = max(2, round(min(image.shape[:2]) / 300))
    classified_detections = []

    for box, score in candidate_boxes:
        crop = crop_roi(image, box)
        image_32 = resize_image(crop, (32, 32))
        features = extract_hog_feature(image_32).reshape(1, -1)
        class_id = int(model.predict(features)[0])
        classified_detections.append((box, class_id))

        label = f'{class_id}: {CLASS_NAMES_VI[class_id]}'
        if detector is not None:
            label = f'{label} ({score:.2f})'
        drawer.rectangle(
            (x1, y1, x2, y2),
            outline=(0, 255, 0),
            width=line_width,
        )
        text_y = max(0, y1 - font_size - 4)
        drawer.text(
            (x1, text_y),
            label,
            font=font,
            fill=(0, 255, 0),
            stroke_width=1,
            stroke_fill=(0, 0, 0),
        )

    annotated = cv2.cvtColor(np.asarray(rgb_image), cv2.COLOR_RGB2BGR)
    return annotated, classified_detections


def main() -> None:
    parser = argparse.ArgumentParser(
        description='V3: YOLO phát hiện ROI, HOG + SVM phân loại biển báo.'
    )
    parser.add_argument('--image', required=True, help='Ảnh đầu vào cần nhận dạng.')
    parser.add_argument(
        '--model',
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help='Model HOG + SVM V3 đã huấn luyện.',
    )
    parser.add_argument(
        '--detector',
        type=Path,
        default=DEFAULT_DETECTOR_PATH,
        help='Trọng số YOLO V3 phát hiện biển báo.',
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=(
            PROJECT_ROOT
            / 'src'
            / 'experiments'
            / 'Experiment_3'
            / 'results'
            / 'predictions'
            / 'v3_prediction.png'
        ),
        help='Đường dẫn lưu ảnh có vẽ bounding box và nhãn.',
    )
    parser.add_argument(
        '--min-area',
        type=int,
        default=300,
        help='Diện tích bounding box tối thiểu tính bằng pixel.',
    )
    parser.add_argument(
        '--confidence',
        type=float,
        default=0.25,
        help='Ngưỡng confidence YOLO tối thiểu.',
    )
    parser.add_argument(
        '--imgsz',
        type=int,
        default=640,
        help='Kích thước ảnh YOLO khi dự đoán.',
    )
    parser.add_argument(
        '--device',
        choices=('auto', 'cpu', '0'),
        default='auto',
        help='Thiết bị YOLO: tự chọn, CPU hoặc GPU 0.',
    )
    args = parser.parse_args()
    if args.min_area < 1:
        parser.error('--min-area phải lớn hơn 0.')
    if not 0 <= args.confidence <= 1:
        parser.error('--confidence phải nằm trong [0, 1].')
    if args.imgsz < 32:
        parser.error('--imgsz phải lớn hơn hoặc bằng 32.')
    if not args.model.is_file():
        raise FileNotFoundError(
            f'Không tìm thấy model: {args.model}. '
            'Hãy chạy notebook experiments/Experiment_3/experiments_v3.ipynb '
            'để huấn luyện V3 trước.'
        )
    if not args.detector.is_file():
        raise FileNotFoundError(
            f'Không tìm thấy detector: {args.detector}. '
            'Hãy chạy notebook experiments/Experiment_3/experiments_v3.ipynb '
            'để huấn luyện YOLO V3.'
        )

    image_path = Path(args.image)
    if not image_path.is_file():
        raise FileNotFoundError(f'Không tìm thấy ảnh: {image_path}')
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f'OpenCV không đọc được ảnh: {image_path}')

    model = joblib.load(args.model)
    detector = load_yolo_model(args.detector)
    device = resolve_yolo_device(args.device)
    print(f'[INFO] YOLO device: {device}')
    annotated, detections = detect_and_classify(
        image,
        model,
        min_area=args.min_area,
        detector=detector,
        confidence=args.confidence,
        image_size=args.imgsz,
        device=args.device,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), annotated):
        raise OSError(f'Không lưu được ảnh kết quả: {args.output}')

    if not detections:
        print('[WARNING] Không tìm thấy ROI ứng viên theo detector hiện tại.')
    else:
        for box, class_id in detections:
            print(
                f'ROI={box} -> ClassId={class_id} '
                f'({CLASS_NAMES_VI[class_id]})'
            )
    print(f'Đã lưu ảnh kết quả: {args.output.resolve()}')


if __name__ == '__main__':
    main()
