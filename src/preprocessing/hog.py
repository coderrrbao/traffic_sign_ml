from pathlib import Path
from typing import Union

import cv2
import numpy as np
import pandas as pd
from skimage.feature import hog

from src.preprocessing.common import crop_roi, read_bgr_image, resize_image


HOG_INPUT_SIZE = 32
HOG_FEATURE_COUNT = 324
COLOR_HOG_FEATURE_COUNT = HOG_FEATURE_COUNT * 3


def extract_hog_feature(image: np.ndarray) -> np.ndarray:
    if image is None or image.size == 0:
        raise ValueError('Ảnh đầu vào không hợp lệ hoặc rỗng.')

    if image.ndim == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif image.ndim == 2:
        gray = image
    else:
        raise ValueError(f'Ảnh cần 2 hoặc 3 chiều, nhận được shape={image.shape}.')

    return hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm='L2-Hys',
        visualize=False,
    )


def extract_color_hog_feature(image: np.ndarray) -> np.ndarray:
    if image is None or image.size == 0:
        raise ValueError('Ảnh đầu vào không hợp lệ hoặc rỗng.')
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(
            f'Color-HOG cần ảnh BGR 3 kênh, nhận được shape={image.shape}.'
        )

    return np.concatenate(
        [
            hog(
                image[:, :, channel],
                orientations=9,
                pixels_per_cell=(8, 8),
                cells_per_block=(2, 2),
                block_norm='L2-Hys',
                visualize=False,
            )
            for channel in range(3)
        ]
    )


def convert_dataset_to_npy(
    csv_file: Union[str, Path],
    raw_data_dir: Union[str, Path],
    output_feature_path: Union[str, Path],
    output_label_path: Union[str, Path],
) -> None:
    csv_path = Path(csv_file)
    raw_data_dir = Path(raw_data_dir)
    feature_path = Path(output_feature_path)
    label_path = Path(output_label_path)
    if not csv_path.is_file():
        raise FileNotFoundError(f'Không tìm thấy CSV: {csv_path}')

    dataframe = pd.read_csv(csv_path)
    required_columns = {'Path', 'ClassId'}
    missing_columns = required_columns.difference(dataframe.columns)
    if missing_columns:
        raise ValueError(
            f'{csv_path.name} thiếu cột cần thiết: {sorted(missing_columns)}'
        )
    roi_columns = ('Roi.X1', 'Roi.Y1', 'Roi.X2', 'Roi.Y2')
    has_roi = [column in dataframe.columns for column in roi_columns]
    if any(has_roi) and not all(has_roi):
        raise ValueError(f'{csv_path.name} chỉ có một phần cột ROI.')
    if dataframe.empty:
        raise ValueError(f'{csv_path.name} không có ảnh để trích xuất.')

    features = []
    labels = []
    print(
        f'[INFO] Đang chuyển đổi {len(dataframe):,} ảnh từ {csv_path} '
        'sang đặc trưng HOG...'
    )

    columns = ['Path', 'ClassId']
    if all(has_roi):
        columns.extend(roi_columns)
    for values in dataframe.loc[:, columns].itertuples(
        index=False,
        name=None,
    ):
        relative_path, class_id = values[:2]
        relative_path = Path(str(relative_path).replace('\\', '/'))
        image = read_bgr_image(raw_data_dir / relative_path)
        if all(has_roi):
            roi = tuple(int(value) for value in values[2:])
            image = crop_roi(image, roi)
        image_32x32 = resize_image(
            image,
            (HOG_INPUT_SIZE, HOG_INPUT_SIZE),
        )
        features.append(extract_hog_feature(image_32x32))
        labels.append(int(class_id))

    feature_path.parent.mkdir(parents=True, exist_ok=True)
    label_path.parent.mkdir(parents=True, exist_ok=True)
    X_data = np.asarray(features, dtype=np.float32)
    y_data = np.asarray(labels, dtype=np.int64)
    np.save(feature_path, X_data)
    np.save(label_path, y_data)
    print(
        f'[SUCCESS] HOG features: {feature_path} (Shape: {X_data.shape})\n'
        f'[SUCCESS] Labels: {label_path} (Shape: {y_data.shape})'
    )
