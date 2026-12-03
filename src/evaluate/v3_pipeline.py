import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, recall_score

from src.detection.yolo_detector import resolve_yolo_device, yolo_result_boxes
from src.preprocessing.common import crop_roi, resize_image
from src.preprocessing.hog import extract_hog_feature


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / 'data' / 'raw'
TEST_CSV_PATH = DATA_DIR / 'Test.csv'
TEST_FEATURES_PATH = PROJECT_ROOT / 'data' / 'processed' / 'test_hog.npy'
TEST_LABELS_PATH = PROJECT_ROOT / 'data' / 'processed' / 'test_labels.npy'
EXPERIMENT_DIR = PROJECT_ROOT / 'experiments' / 'Experiment_3'
DEFAULT_MODEL_PATH = PROJECT_ROOT / 'models' / 'model_v3_hog_svm.pkl'
DEFAULT_DETECTOR_PATH = PROJECT_ROOT / 'models' / 'yolo_v3_sign.pt'
EVALUATION_DIR = EXPERIMENT_DIR / 'results' / 'evaluation'
CLASS_IDS = np.arange(43)


def calculate_class_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        'Accuracy': accuracy_score(y_true, y_pred),
        'Macro Recall': recall_score(
            y_true,
            y_pred,
            labels=CLASS_IDS,
            average='macro',
            zero_division=0,
        ),
    }


def evaluate_yolo_hog_svm(
    classifier,
    detector,
    test_metadata: pd.DataFrame,
    detector_image_size: int,
    confidence: float,
    device: str,
) -> None:
    image_paths = [
        str(DATA_DIR / str(path).replace('/', os.sep))
        for path in test_metadata['Path']
    ]
    for image_path in image_paths:
        if not Path(image_path).is_file():
            raise FileNotFoundError(f'Không tìm thấy ảnh Test: {image_path}')

    y_true = test_metadata['ClassId'].to_numpy(dtype=np.int64)
    y_end_to_end = np.full(len(y_true), -1, dtype=np.int64)
    true_positives = 0
    false_positives = 0
    matched_total = 0
    class_ids = []
    class_recalls = []
    matched_features = []
    matched_indices = []
    if not len(test_metadata):
        raise ValueError('Test.csv không có ảnh để đánh giá.')

    print(
        f'[INFO] Đánh giá YOLO → ROI → HOG → SVM trên '
        f'{len(test_metadata):,} ảnh Test...'
    )
    inference_batch_size = 2

    def predict_in_batches():
        for start in range(0, len(image_paths), inference_batch_size):
            batch_paths = image_paths[start : start + inference_batch_size]
            yield from detector.predict(
                source=batch_paths,
                stream=True,
                imgsz=detector_image_size,
                conf=confidence,
                device=resolve_yolo_device(device),
                batch=inference_batch_size,
                workers=0,
                verbose=False,
            )

    processed_count = 0
    for index, result in enumerate(predict_in_batches()):
        if processed_count >= len(test_metadata):
            raise ValueError('YOLO trả về nhiều kết quả hơn số dòng Test.csv.')
        processed_count += 1
        row = test_metadata.iloc[index]
        image = result.orig_img
        detections = yolo_result_boxes(result, image.shape)
        gt_box = (
            int(row['Roi.X1']),
            int(row['Roi.Y1']),
            int(row['Roi.X2']),
            int(row['Roi.Y2']),
        )

        def iou(box):
            x1 = max(box[0], gt_box[0])
            y1 = max(box[1], gt_box[1])
            x2 = min(box[2], gt_box[2])
            y2 = min(box[3], gt_box[3])
            intersection = max(0, x2 - x1) * max(0, y2 - y1)
            area_box = (box[2] - box[0]) * (box[3] - box[1])
            area_gt = (gt_box[2] - gt_box[0]) * (
                gt_box[3] - gt_box[1]
            )
            union = area_box + area_gt - intersection
            return intersection / union if union else 0.0

        best_detection = max(
            detections,
            key=lambda item: iou(item[0]),
            default=None,
        )
        if best_detection is not None and iou(best_detection[0]) >= 0.5:
            true_positives += 1
            false_positives += len(detections) - 1
            matched_total += 1
            crop = crop_roi(image, best_detection[0])
            crop_32 = resize_image(crop, (32, 32))
            feature = extract_hog_feature(crop_32).reshape(1, -1)
            matched_features.append(feature[0])
            matched_indices.append(index)
        else:
            false_positives += len(detections)

        if (index + 1) % 2000 == 0:
            print(
                f'[INFO] Đã đánh giá {index + 1:,}/'
                f'{len(test_metadata):,} ảnh.'
            )

    if processed_count != len(test_metadata):
        raise ValueError(
            f'YOLO chỉ trả về {processed_count} kết quả cho '
            f'{len(test_metadata)} ảnh Test.'
        )
    if matched_features:
        matched_predictions = classifier.predict(
            np.asarray(matched_features, dtype=np.float32)
        )
        y_end_to_end[np.asarray(matched_indices)] = matched_predictions
        matched_correct = int(
            np.count_nonzero(
                matched_predictions == y_true[np.asarray(matched_indices)]
            )
        )
    else:
        matched_correct = 0

    detection_recall = true_positives / len(y_true)
    detection_precision = (
        true_positives / (true_positives + false_positives)
        if true_positives + false_positives
        else 0.0
    )
    end_to_end = calculate_class_metrics(y_true, y_end_to_end)
    matched_accuracy = matched_correct / matched_total if matched_total else 0.0
    per_class_recall = recall_score(
        y_true,
        y_end_to_end,
        labels=CLASS_IDS,
        average=None,
        zero_division=0,
    )
    for class_id, class_recall in zip(CLASS_IDS, per_class_recall):
        class_ids.append(int(class_id))
        class_recalls.append(float(class_recall))

    test_hog = np.load(TEST_FEATURES_PATH)
    test_hog_labels = np.load(TEST_LABELS_PATH).astype(np.int64)
    if (
        test_hog.ndim != 2
        or test_hog.shape[1] != 324
        or len(test_hog) != len(test_hog_labels)
        or not np.array_equal(test_hog_labels, y_true)
    ):
        raise ValueError('Test HOG không khớp thứ tự nhãn trong Test.csv.')
    ground_truth_predictions = classifier.predict(test_hog)
    ground_truth_metrics = calculate_class_metrics(
        y_true,
        ground_truth_predictions,
    )

    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                'Pipeline': 'V2 HOG + SVM (ground-truth ROI)',
                'Detection Precision IoU50': np.nan,
                'Detection Recall IoU50': np.nan,
                'Classifier Accuracy on matched boxes': ground_truth_metrics[
                    'Accuracy'
                ],
                'End-to-end Accuracy': ground_truth_metrics['Accuracy'],
                'End-to-end Macro Recall': ground_truth_metrics['Macro Recall'],
                'Matched detections': len(y_true),
            },
            {
                'Pipeline': 'V3 YOLO + HOG + SVM (predicted ROI)',
                'Detection Precision IoU50': detection_precision,
                'Detection Recall IoU50': detection_recall,
                'Classifier Accuracy on matched boxes': matched_accuracy,
                'End-to-end Accuracy': end_to_end['Accuracy'],
                'End-to-end Macro Recall': end_to_end['Macro Recall'],
                'Matched detections': matched_total,
            },
        ]
    ).to_csv(EVALUATION_DIR / 'metrics_v3_yolo_test.csv', index=False)
    pd.DataFrame(
        {'ClassId': class_ids, 'End-to-end Recall': class_recalls}
    ).to_csv(
        EVALUATION_DIR / 'recall_per_class_v3_yolo_test.csv',
        index=False,
    )

    print(
        f'[TEST YOLO] Detection precision@IoU0.5={detection_precision:.4f}, '
        f'recall@IoU0.5={detection_recall:.4f}'
    )
    print(
        f'[TEST PIPELINE] Matched-box accuracy={matched_accuracy:.4f}; '
        f'end-to-end accuracy={end_to_end["Accuracy"]:.4f}, '
        f'macro recall={end_to_end["Macro Recall"]:.4f}'
    )
    print(
        f'[BASELINE GT ROI] accuracy={ground_truth_metrics["Accuracy"]:.4f}, '
        f'macro recall={ground_truth_metrics["Macro Recall"]:.4f}'
    )
