from pathlib import Path

import cv2
import joblib
import numpy as np

from src.dataset.labels import CLASS_NAMES_VI
from src.detection.yolo_detector import (
    load_yolo_model,
    predict_yolo_boxes,
    resolve_yolo_device,
)
from src.preprocessing.common import crop_roi, resize_image
from src.preprocessing.hog import (
    COLOR_HOG_FEATURE_COUNT,
    HOG_INPUT_SIZE,
    extract_color_hog_feature,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SVM_PATH = (
    PROJECT_ROOT
    / 'experiments'
    / 'Experiment_4'
    / 'models'
    / 'model_v4_color_hog_svm.pkl'
)
DEFAULT_DETECTOR_PATH = (
    PROJECT_ROOT
    / 'experiments'
    / 'Experiment_4'
    / 'models'
    / 'yolo_v4_multiscene.pt'
)
NUM_CLASSES = 43


def decode_image(image_bytes: bytes) -> np.ndarray:
    if not image_bytes:
        raise ValueError('Ảnh đầu vào rỗng.')
    image = cv2.imdecode(
        np.frombuffer(image_bytes, dtype=np.uint8),
        cv2.IMREAD_COLOR,
    )
    if image is None:
        raise ValueError('Không thể giải mã ảnh đầu vào.')
    return image


class TrafficSignPipeline:
    def __init__(
        self,
        svm_path: Path = DEFAULT_SVM_PATH,
        detector_path: Path = DEFAULT_DETECTOR_PATH,
        device: str = 'cpu',
        confidence: float = 0.25,
        image_size: int = 640,
    ) -> None:
        if not 0 <= confidence <= 1:
            raise ValueError('confidence phải nằm trong [0, 1].')
        if image_size < HOG_INPUT_SIZE:
            raise ValueError(f'image_size phải >= {HOG_INPUT_SIZE}.')
        if not svm_path.is_file():
            raise FileNotFoundError(f'Không tìm thấy model V4 SVM: {svm_path}')
        if not detector_path.is_file():
            raise FileNotFoundError(
                f'Không tìm thấy detector V4 YOLO: {detector_path}'
            )

        resolved_device = resolve_yolo_device(device)
        self.yolo_device = str(resolved_device)
        self.confidence = confidence
        self.image_size = image_size
        self.classifier = joblib.load(svm_path)
        feature_count = getattr(
            self.classifier,
            'n_features_in_',
            COLOR_HOG_FEATURE_COUNT,
        )
        if int(feature_count) != COLOR_HOG_FEATURE_COUNT:
            raise ValueError(
                f'Model V4 SVM phải nhận {COLOR_HOG_FEATURE_COUNT} '
                f'đặc trưng Color-HOG, nhận được {feature_count}.'
            )
        self.detector = load_yolo_model(detector_path)

    @staticmethod
    def _margin_confidence(decision_scores: np.ndarray, class_id: int) -> float:
        scores = np.asarray(decision_scores, dtype=np.float64).reshape(-1)
        if scores.size != NUM_CLASSES:
            return 1.0
        scores = scores - np.max(scores)
        probabilities = np.exp(scores)
        probabilities /= probabilities.sum()
        return float(probabilities[class_id])

    def predict(
        self,
        image_bytes: bytes,
        confidence: float | None = None,
    ) -> list[dict[str, object]]:
        detection_confidence_threshold = (
            self.confidence if confidence is None else confidence
        )
        if not 0 <= detection_confidence_threshold <= 1:
            raise ValueError('confidence phải nằm trong [0, 1].')

        image = decode_image(image_bytes)
        detections = predict_yolo_boxes(
            self.detector,
            image,
            confidence=detection_confidence_threshold,
            image_size=self.image_size,
            device=self.yolo_device,
        )
        predictions = []
        for box, detection_confidence in detections:
            crop = crop_roi(image, box)
            roi = resize_image(
                crop,
                (HOG_INPUT_SIZE, HOG_INPUT_SIZE),
            )
            features = extract_color_hog_feature(roi).reshape(1, -1)
            class_id = int(self.classifier.predict(features)[0])
            decision_scores = None
            if hasattr(self.classifier, 'decision_function'):
                raw_scores = self.classifier.decision_function(features)
                if np.asarray(raw_scores).ndim == 2:
                    decision_scores = np.asarray(raw_scores)[0]
            class_confidence = (
                self._margin_confidence(decision_scores, class_id)
                if decision_scores is not None
                else 1.0
            )
            predictions.append(
                {
                    'bbox': list(box),
                    'class_id': class_id,
                    'class_name': CLASS_NAMES_VI[class_id],
                    'confidence': class_confidence,
                    'detection_confidence': detection_confidence,
                }
            )
        return predictions
