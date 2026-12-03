from pathlib import Path
from typing import Tuple

import cv2
import numpy as np


ROI = Tuple[int, int, int, int]
ImageSize = Tuple[int, int]


def read_bgr_image(image_path: Path) -> np.ndarray:
    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(f'Không tìm thấy ảnh: {image_path}')
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f'Không đọc được ảnh: {image_path}')
    return image


def validate_roi(roi: ROI, image_shape: Tuple[int, ...]) -> ROI:
    if len(image_shape) < 2:
        raise ValueError(f'Shape ảnh không hợp lệ: {image_shape}')
    height, width = image_shape[:2]
    x1, y1, x2, y2 = (int(value) for value in roi)
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError(f'ROI không hợp lệ cho ảnh {width}x{height}: {roi}')
    return x1, y1, x2, y2


def crop_roi(image: np.ndarray, roi: ROI) -> np.ndarray:
    if image is None or image.size == 0:
        raise ValueError('Ảnh đầu vào không hợp lệ hoặc rỗng.')
    x1, y1, x2, y2 = validate_roi(roi, image.shape)
    return image[y1:y2, x1:x2]


def resize_image(image: np.ndarray, size: ImageSize) -> np.ndarray:
    if image is None or image.size == 0:
        raise ValueError('Ảnh đầu vào không hợp lệ hoặc rỗng.')
    width, height = (int(value) for value in size)
    if width < 1 or height < 1:
        raise ValueError(f'Kích thước ảnh không hợp lệ: {size}')
    return cv2.resize(
        image,
        (width, height),
        interpolation=cv2.INTER_AREA,
    )
