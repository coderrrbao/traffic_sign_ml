import argparse
from pathlib import Path
import sys

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import pandas as pd

from src.detection.yolo_detector import load_yolo_model, resolve_yolo_device
from src.evaluate.v3_pipeline import (
    DEFAULT_DETECTOR_PATH,
    DEFAULT_MODEL_PATH,
    TEST_CSV_PATH,
    evaluate_yolo_hog_svm,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Đánh giá V3 YOLO → HOG → SVM trên Test, không train lại.'
    )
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
        help='Trọng số YOLO V3 đã huấn luyện.',
    )
    parser.add_argument(
        '--imgsz',
        type=int,
        default=256,
        help='Kích thước ảnh YOLO; dùng 256 để giảm tải bộ nhớ.',
    )
    parser.add_argument(
        '--confidence',
        type=float,
        default=0.25,
        help='Confidence tối thiểu của YOLO.',
    )
    parser.add_argument(
        '--device',
        choices=('auto', 'cpu', '0'),
        default='0',
        help='Thiết bị YOLO: mặc định GPU 0; chọn cpu nếu cần.',
    )
    args = parser.parse_args()

    if not args.model.is_file():
        raise FileNotFoundError(f'Không tìm thấy model SVM: {args.model}')
    if not args.detector.is_file():
        raise FileNotFoundError(f'Không tìm thấy model YOLO: {args.detector}')
    if not TEST_CSV_PATH.is_file():
        raise FileNotFoundError(f'Không tìm thấy Test.csv: {TEST_CSV_PATH}')
    if args.imgsz < 32:
        parser.error('--imgsz phải lớn hơn hoặc bằng 32.')
    if not 0 <= args.confidence <= 1:
        parser.error('--confidence phải nằm trong [0, 1].')

    device = resolve_yolo_device(args.device)
    print(f'[INFO] Đánh giá-only; YOLO device={device}, imgsz={args.imgsz}.')
    classifier = joblib.load(args.model)
    detector = load_yolo_model(args.detector)
    test_metadata = pd.read_csv(TEST_CSV_PATH)
    evaluate_yolo_hog_svm(
        classifier,
        detector,
        test_metadata,
        detector_image_size=args.imgsz,
        confidence=args.confidence,
        device=args.device,
    )


if __name__ == '__main__':
    main()
