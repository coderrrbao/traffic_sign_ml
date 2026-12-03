from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import pandas as pd

from src.preprocessing.common import crop_roi, read_bgr_image, resize_image


PIXEL_SIZE = 32
PIXEL_FEATURE_COUNT = PIXEL_SIZE * PIXEL_SIZE
ROI = Tuple[int, int, int, int]


def extract_gray_pixel_feature(
    image: np.ndarray,
    roi: Optional[ROI] = None,
) -> np.ndarray:
    if image is None or image.size == 0:
        raise ValueError('Ảnh đầu vào không hợp lệ hoặc rỗng.')

    if roi is not None:
        image = crop_roi(image, roi)

    if image.ndim == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif image.ndim == 2:
        gray = image
    else:
        raise ValueError(f'Ảnh cần 2 hoặc 3 chiều, nhận được shape={image.shape}.')

    resized = resize_image(gray, (PIXEL_SIZE, PIXEL_SIZE))
    return resized.reshape(-1).astype(np.float32) / 255.0


def extract_dataset_gray_pixel_features(
    metadata: pd.DataFrame,
    raw_data_dir: Path,
    progress_label: str = 'Dataset',
) -> np.ndarray:
    required_columns = (
        'Path',
        'Roi.X1',
        'Roi.Y1',
        'Roi.X2',
        'Roi.Y2',
    )
    missing_columns = set(required_columns).difference(metadata.columns)
    if missing_columns:
        raise ValueError(
            f'Metadata thiếu các cột ROI/pixel: {sorted(missing_columns)}'
        )
    if metadata.empty:
        raise ValueError('Metadata không có ảnh để trích xuất.')

    features = np.empty(
        (len(metadata), PIXEL_FEATURE_COUNT),
        dtype=np.float32,
    )
    for index, row in enumerate(
        metadata.loc[:, list(required_columns)].itertuples(index=False, name=None)
    ):
        relative_path, x1, y1, x2, y2 = row
        image_path = Path(raw_data_dir) / Path(
            str(relative_path).replace('\\', '/')
        )
        image = read_bgr_image(image_path)
        features[index] = extract_gray_pixel_feature(
            image,
            roi=(int(x1), int(y1), int(x2), int(y2)),
        )
        if (index + 1) % 5000 == 0:
            print(
                f'[{progress_label}] Đã xử lý {index + 1:,}/{len(metadata):,} ảnh.',
                flush=True,
            )
    return features
