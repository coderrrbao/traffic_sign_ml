import cv2
import numpy as np
import torch

from src.preprocessing.common import resize_image


CNN_INPUT_SIZE = 32


def preprocess_cnn_crop(
    crop: np.ndarray,
    input_size: int = CNN_INPUT_SIZE,
) -> torch.Tensor:
    if crop is None or crop.size == 0:
        raise ValueError('Vùng ảnh cần phân loại rỗng.')
    if crop.ndim != 3 or crop.shape[2] != 3:
        raise ValueError(f'Vùng ảnh CNN phải có 3 kênh BGR, shape={crop.shape}.')

    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    resized = resize_image(rgb, (input_size, input_size))
    array = np.ascontiguousarray(resized.transpose(2, 0, 1))
    return torch.from_numpy(array).float().div_(255.0)
