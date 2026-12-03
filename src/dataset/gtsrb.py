import ctypes
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.preprocessing.cnn import preprocess_cnn_crop
from src.preprocessing.common import crop_roi, read_bgr_image


INPUT_SIZE = 32
NUM_CLASSES = 43
DATA_DIR = Path(__file__).resolve().parents[2] / 'data' / 'raw'


class GTSRBCropDataset(Dataset):
    def __init__(self, csv_path: Path, indices=None) -> None:
        if not csv_path.is_file():
            raise FileNotFoundError(f'Không tìm thấy annotation: {csv_path}')
        metadata = pd.read_csv(csv_path)
        required = {
            'Path', 'ClassId', 'Roi.X1', 'Roi.Y1', 'Roi.X2', 'Roi.Y2',
        }
        if not required.issubset(metadata.columns):
            raise ValueError(f'{csv_path.name} thiếu cột ảnh, nhãn hoặc ROI.')
        if metadata.empty:
            raise ValueError(f'{csv_path.name} không có ảnh.')
        labels = metadata['ClassId'].to_numpy(dtype=np.int64)
        if np.any(labels < 0) or np.any(labels >= NUM_CLASSES):
            raise ValueError(f'{csv_path.name} có ClassId ngoài [0, 42].')
        self.metadata = (
            metadata.reset_index(drop=True)
            if indices is None
            else metadata.iloc[np.asarray(indices)].reset_index(drop=True)
        )

    def __len__(self) -> int:
        return len(self.metadata)

    def __getitem__(self, index: int):
        row = self.metadata.iloc[index]
        image_path = DATA_DIR / str(row['Path']).replace('/', '\\')
        image = read_bgr_image(image_path)
        crop = crop_roi(
            image,
            (
                int(row['Roi.X1']),
                int(row['Roi.Y1']),
                int(row['Roi.X2']),
                int(row['Roi.Y2']),
            ),
        )
        return preprocess_cnn_crop(crop, INPUT_SIZE), int(row['ClassId'])


def resolve_torch_device(device: str) -> torch.device:
    if device == 'cpu':
        return torch.device('cpu')
    if device == 'auto':
        return torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    if not device.isdigit():
        raise ValueError("device phải là 'auto', 'cpu' hoặc chỉ số GPU.")
    if not torch.cuda.is_available():
        raise RuntimeError(
            'Đã yêu cầu GPU nhưng CUDA không khả dụng trong PyTorch.'
        )
    index = int(device)
    if index >= torch.cuda.device_count():
        raise ValueError(f'Không tồn tại CUDA device {index}.')
    return torch.device(f'cuda:{index}')


def available_ram_gib() -> float:
    if os.name == 'nt':
        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ('dwLength', ctypes.c_ulong),
                ('dwMemoryLoad', ctypes.c_ulong),
                ('ullTotalPhys', ctypes.c_ulonglong),
                ('ullAvailPhys', ctypes.c_ulonglong),
                ('ullTotalPageFile', ctypes.c_ulonglong),
                ('ullAvailPageFile', ctypes.c_ulonglong),
                ('ullTotalVirtual', ctypes.c_ulonglong),
                ('ullAvailVirtual', ctypes.c_ulonglong),
                ('ullAvailExtendedVirtual', ctypes.c_ulonglong),
            ]

        status = MemoryStatus()
        status.dwLength = ctypes.sizeof(MemoryStatus)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(
            ctypes.byref(status)
        ):
            raise OSError('Không đọc được bộ nhớ trống của Windows.')
        return status.ullAvailPhys / (1024 ** 3)

    page_size = os.sysconf('SC_PAGE_SIZE')
    available_pages = os.sysconf('SC_AVPHYS_PAGES')
    return page_size * available_pages / (1024 ** 3)
