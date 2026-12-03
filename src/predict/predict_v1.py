import argparse
import csv
import os
import sys
from pathlib import Path

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

import cv2
import joblib
import tkinter as tk
from tkinter import filedialog

from src.preprocessing.common import crop_roi, resize_image
from src.preprocessing.hog import extract_hog_feature
from src.preprocessing.pixels import extract_gray_pixel_feature
from src.dataset.labels import CLASS_NAMES_VI


DEFAULT_MODELS = {
    'v1': (
        Path(PROJECT_ROOT)
        / 'models'
        / 'model_v1_pixel_best.pkl'
    ),
    'v2': (
        Path(PROJECT_ROOT)
        / 'models'
        / 'model_v2_hog_svm.pkl'
    ),
}


def load_test_rois():
    csv_path = Path(PROJECT_ROOT) / 'data' / 'raw' / 'Test.csv'
    if not csv_path.is_file():
        return {}

    rois = {}
    with csv_path.open(newline='', encoding='utf-8-sig') as file:
        for row in csv.DictReader(file):
            rois[Path(row['Path']).name] = (
                int(row['Roi.X1']),
                int(row['Roi.Y1']),
                int(row['Roi.X2']),
                int(row['Roi.Y2']),
            )
    return rois


def predict_image(model, image_path, roi=None, version='v1'):
    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"Không tìm thấy ảnh: {image_path}")

    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Không thể đọc ảnh: {image_path}")

    if roi is not None:
        image = crop_roi(image, roi)

    if version == 'v1':
        feature = extract_gray_pixel_feature(image)
    elif version == 'v2':
        image_32 = resize_image(image, (32, 32))
        feature = extract_hog_feature(image_32)
    else:
        raise ValueError(f'Phiên bản classifier không được hỗ trợ: {version}')
    features = feature.reshape(1, -1)

    class_id = int(model.predict(features)[0])

    confidence = None
    if hasattr(model, 'predict_proba'):
        probabilities = model.predict_proba(features)[0]
        confidence = float(max(probabilities))

    return class_id, confidence


def main(default_version='v1'):
    parser = argparse.ArgumentParser(
        description='Dự đoán biển báo bằng mô hình V1 pixel được chọn hoặc V2 HOG+SVM.'
    )
    parser.add_argument(
        '--version',
        choices=('v1', 'v2'),
        default=default_version,
        help='V1 dùng pixel thô; V2 dùng đặc trưng HOG.',
    )
    parser.add_argument('--image', help='Đường dẫn một ảnh cần dự đoán')
    parser.add_argument('--folder', help='Đường dẫn thư mục chứa ảnh')
    parser.add_argument(
        '--model',
        type=Path,
        help='Đường dẫn model .pkl; mặc định theo --version.',
    )
    parser.add_argument(
        '--roi',
        nargs=4,
        type=int,
        metavar=('X1', 'Y1', 'X2', 'Y2'),
        help='Crop thủ công theo bounding box trước khi dự đoán',
    )
    args = parser.parse_args()

    model_path = args.model or DEFAULT_MODELS[args.version]
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy mô hình: {model_path}. "
            f"Hãy huấn luyện {args.version.upper()} trước."
        )
    model = joblib.load(model_path)
    expected_features = 1024 if args.version == 'v1' else 324
    if getattr(model, 'n_features_in_', None) != expected_features:
        raise ValueError(
            f'Model {model_path} không tương thích với {args.version.upper()}: '
            f'cần {expected_features} đặc trưng.'
        )
    test_rois = load_test_rois()

    image_folder = args.folder
    image_paths = []

    if args.image:
        image_paths = [args.image]
    else:
        if not image_folder:
            root = tk.Tk()
            root.withdraw()
            root.attributes('-topmost', True)
            image_folder = filedialog.askdirectory(title='Chọn thư mục ảnh')
            root.destroy()

        if not image_folder:
            print("[INFO] Chưa chọn thư mục ảnh.")
            raise SystemExit(0)

        folder = Path(image_folder)
        if not folder.is_dir():
            raise NotADirectoryError(f"Không tìm thấy thư mục: {image_folder}")

        extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
        image_paths = [
            str(path)
            for path in folder.rglob('*')
            if path.is_file() and path.suffix.lower() in extensions
        ]
        image_paths.sort()

    if not image_paths:
        print("[INFO] Không tìm thấy ảnh trong thư mục đã chọn.")
        raise SystemExit(0)

    for image_path in image_paths:
        roi = tuple(args.roi) if args.roi else test_rois.get(Path(image_path).name)
        predicted_class, confidence = predict_image(
            model,
            image_path,
            roi,
            version=args.version,
        )
        class_name = CLASS_NAMES_VI[predicted_class]
        if confidence is None:
            print(
                f"{image_path} -> ClassId: {predicted_class} "
                f"({class_name})"
            )
        else:
            print(
                f"{image_path} -> ClassId: {predicted_class} "
                f"({class_name}), "
                f"confidence: {confidence:.2%}"
            )


if __name__ == '__main__':
    main()
