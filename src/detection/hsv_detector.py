from typing import List, Tuple

import cv2
import numpy as np


BoundingBox = Tuple[int, int, int, int]


def _intersection_over_union(first: BoundingBox, second: BoundingBox) -> float:
    x1 = max(first[0], second[0])
    y1 = max(first[1], second[1])
    x2 = min(first[2], second[2])
    y2 = min(first[3], second[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    if intersection == 0:
        return 0.0
    area_first = (first[2] - first[0]) * (first[3] - first[1])
    area_second = (second[2] - second[0]) * (second[3] - second[1])
    return intersection / float(area_first + area_second - intersection)


def _suppress_overlapping_boxes(
    boxes: List[BoundingBox],
    threshold: float,
) -> List[BoundingBox]:
    candidates = sorted(
        boxes,
        key=lambda box: (box[2] - box[0]) * (box[3] - box[1]),
        reverse=True,
    )
    kept = []
    for candidate in candidates:
        if all(
            _intersection_over_union(candidate, existing) <= threshold
            for existing in kept
        ):
            kept.append(candidate)
    return sorted(kept, key=lambda box: (box[1], box[0]))


def detect_traffic_sign_rois(
    image: np.ndarray,
    min_area: int = 300,
    min_aspect_ratio: float = 0.75,
    max_aspect_ratio: float = 1.3,
    min_saturation: int = 60,
    min_value: int = 40,
    nms_threshold: float = 0.5,
) -> List[BoundingBox]:
    if image is None or image.size == 0:
        raise ValueError('Ảnh đầu vào không hợp lệ hoặc rỗng.')
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError('Ảnh đầu vào phải có 3 kênh màu BGR.')
    if min_area < 1:
        raise ValueError('min_area phải lớn hơn 0.')
    if not 0 < min_aspect_ratio <= max_aspect_ratio:
        raise ValueError('Khoảng aspect ratio không hợp lệ.')

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    red_low = cv2.inRange(
        hsv,
        np.array([0, min_saturation, min_value], dtype=np.uint8),
        np.array([10, 255, 255], dtype=np.uint8),
    )
    red_high = cv2.inRange(
        hsv,
        np.array([160, min_saturation, min_value], dtype=np.uint8),
        np.array([179, 255, 255], dtype=np.uint8),
    )
    blue = cv2.inRange(
        hsv,
        np.array([100, min_saturation, min_value], dtype=np.uint8),
        np.array([140, 255, 255], dtype=np.uint8),
    )
    color_mask = cv2.bitwise_or(cv2.bitwise_or(red_low, red_high), blue)

    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_CLOSE, close_kernel)
    color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_OPEN, open_kernel)

    contours = cv2.findContours(
        color_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )[-2]
    height, width = image.shape[:2]
    candidates = []
    for contour in contours:
        x, y, box_width, box_height = cv2.boundingRect(contour)
        box_area = box_width * box_height
        aspect_ratio = box_width / float(box_height) if box_height else 0
        if (
            box_area >= min_area
            and min_aspect_ratio <= aspect_ratio <= max_aspect_ratio
        ):
            candidates.append(
                (
                    max(0, x),
                    max(0, y),
                    min(width, x + box_width),
                    min(height, y + box_height),
                )
            )

    return _suppress_overlapping_boxes(candidates, nms_threshold)
