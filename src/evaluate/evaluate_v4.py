import argparse
from pathlib import Path
import sys

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score,
)
from torch.utils.data import DataLoader

from src.preprocessing.cnn import preprocess_cnn_crop
from src.preprocessing.common import crop_roi, resize_image
from src.preprocessing.hog import convert_dataset_to_npy, extract_hog_feature
from src.detection.yolo_detector import (
    load_yolo_model,
    resolve_yolo_device,
    yolo_result_boxes,
)
from src.model.custom_cnn import CustomCNN, load_custom_cnn
from src.dataset.gtsrb import (
    DATA_DIR,
    GTSRBCropDataset,
    INPUT_SIZE,
    NUM_CLASSES,
    resolve_torch_device,
)

DEFAULT_DETECTOR_PATH = (
    PROJECT_ROOT
    / 'models'
    / 'yolo_v3_sign.pt'
)
RESULTS_DIR = (
    PROJECT_ROOT
    / 'experiments'
    / 'Experiment_4'
    / 'results'
    / 'evaluation'
)


TEST_CSV_PATH = DATA_DIR / 'Test.csv'
TEST_FEATURES_PATH = PROJECT_ROOT / 'data' / 'processed' / 'test_hog.npy'
TEST_LABELS_PATH = PROJECT_ROOT / 'data' / 'processed' / 'test_labels.npy'
DEFAULT_CNN_PATH = (
    PROJECT_ROOT
    / 'models'
    / 'model_v4_yolo_cnn_rtx3050.pt'
)
DEFAULT_V2_SVM_PATH = (
    PROJECT_ROOT
    / 'models'
    / 'model_v2_hog_svm.pkl'
)
DEFAULT_V3_SVM_PATH = (
    PROJECT_ROOT
    / 'models'
    / 'model_v3_hog_svm_full_rtx3050.pkl'
)


def calculate_metrics(
    labels: np.ndarray,
    predictions: np.ndarray,
) -> dict[str, float]:
    return {
        'Accuracy': accuracy_score(labels, predictions),
        'Macro Recall': recall_score(
            labels,
            predictions,
            labels=np.arange(NUM_CLASSES),
            average='macro',
            zero_division=0,
        ),
        'Macro F1': f1_score(
            labels,
            predictions,
            labels=np.arange(NUM_CLASSES),
            average='macro',
            zero_division=0,
        ),
    }


def ensure_test_hog() -> tuple[np.ndarray, np.ndarray]:
    if not TEST_FEATURES_PATH.is_file() or not TEST_LABELS_PATH.is_file():
        convert_dataset_to_npy(
            str(TEST_CSV_PATH),
            str(DATA_DIR),
            str(TEST_FEATURES_PATH),
            str(TEST_LABELS_PATH),
        )
    features = np.load(TEST_FEATURES_PATH)
    labels = np.load(TEST_LABELS_PATH).astype(np.int64)
    metadata_labels = pd.read_csv(TEST_CSV_PATH)['ClassId'].to_numpy(
        dtype=np.int64
    )
    if (
        features.ndim != 2
        or features.shape[1] != 324
        or len(features) != len(labels)
        or not np.array_equal(labels, metadata_labels)
    ):
        raise ValueError('HOG Test không khớp thứ tự nhãn trong Test.csv.')
    return features, labels


def roi_cnn_predictions(
    model: CustomCNN,
    device: torch.device,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    dataset = GTSRBCropDataset(TEST_CSV_PATH)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )
    labels = []
    predictions = []
    with torch.inference_mode():
        for images, batch_labels in loader:
            logits = model(images.to(device))
            predictions.extend(logits.argmax(dim=1).cpu().numpy())
            labels.extend(batch_labels.numpy())
    return (
        np.asarray(labels, dtype=np.int64),
        np.asarray(predictions, dtype=np.int64),
    )


def iou(box, ground_truth) -> float:
    x1 = max(box[0], ground_truth[0])
    y1 = max(box[1], ground_truth[1])
    x2 = min(box[2], ground_truth[2])
    y2 = min(box[3], ground_truth[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    box_area = (box[2] - box[0]) * (box[3] - box[1])
    gt_area = (ground_truth[2] - ground_truth[0]) * (
        ground_truth[3] - ground_truth[1]
    )
    union = box_area + gt_area - intersection
    return intersection / union if union else 0.0


def evaluate_yolo_pipelines(
    detector,
    cnn: CustomCNN,
    v3_svm,
    metadata: pd.DataFrame,
    device: torch.device,
    detector_device: str,
    image_size: int,
    confidence: float,
) -> tuple[dict[str, dict[str, float]], float, float, int]:
    image_paths = [
        str(DATA_DIR / str(path).replace('/', '\\'))
        for path in metadata['Path']
    ]
    for image_path in image_paths:
        if not Path(image_path).is_file():
            raise FileNotFoundError(f'Không tìm thấy ảnh Test: {image_path}')

    labels = metadata['ClassId'].to_numpy(dtype=np.int64)
    cnn_predictions = np.full(len(labels), -1, dtype=np.int64)
    svm_predictions = np.full(len(labels), -1, dtype=np.int64)
    true_positives = 0
    false_positives = 0
    matched_indices = []
    matched_crops = []
    matched_hog = []

    print(
        f'[INFO] Đánh giá YOLO → CNN và YOLO → HOG → SVM trên '
        f'{len(metadata):,} ảnh Test...'
    )
    inference_batch_size = 2
    for start in range(0, len(image_paths), inference_batch_size):
        batch_paths = image_paths[start : start + inference_batch_size]
        results = detector.predict(
            source=batch_paths,
            stream=True,
            imgsz=image_size,
            conf=confidence,
            device=resolve_yolo_device(detector_device),
            batch=inference_batch_size,
            workers=0,
            verbose=False,
        )
        batch_results = list(results)
        if len(batch_results) != len(batch_paths):
            raise ValueError(
                f'YOLO trả về {len(batch_results)} kết quả cho '
                f'{len(batch_paths)} ảnh.'
            )

        for offset, result in enumerate(batch_results):
            index = start + offset
            row = metadata.iloc[index]
            image = result.orig_img
            detections = yolo_result_boxes(result, image.shape)
            gt_box = (
                int(row['Roi.X1']),
                int(row['Roi.Y1']),
                int(row['Roi.X2']),
                int(row['Roi.Y2']),
            )
            detection_ious = [
                (box, iou(box, gt_box)) for box, _ in detections
            ]
            best_box, best_iou = max(
                detection_ious,
                key=lambda item: item[1],
                default=(None, 0.0),
            )
            if best_box is not None and best_iou >= 0.5:
                true_positives += 1
                false_positives += len(detections) - 1
                x1, y1, x2, y2 = best_box
                crop = crop_roi(image, (x1, y1, x2, y2))
                matched_indices.append(index)
                matched_crops.append(
                    preprocess_cnn_crop(crop, INPUT_SIZE)
                )
                crop_32 = resize_image(crop, (INPUT_SIZE, INPUT_SIZE))
                matched_hog.append(extract_hog_feature(crop_32))
            else:
                false_positives += len(detections)

        processed = start + len(batch_paths)
        if processed % 2000 < inference_batch_size or processed == len(labels):
            print(f'[INFO] Đã đánh giá {processed:,}/{len(labels):,} ảnh.')

    if matched_crops:
        cnn_outputs = []
        with torch.inference_mode():
            for start in range(0, len(matched_crops), 128):
                crops = torch.stack(
                    matched_crops[start : start + 128]
                ).to(device)
                cnn_outputs.extend(
                    cnn(crops).argmax(dim=1).cpu().numpy()
                )
        cnn_predictions[np.asarray(matched_indices)] = np.asarray(
            cnn_outputs,
            dtype=np.int64,
        )
        svm_predictions[np.asarray(matched_indices)] = v3_svm.predict(
            np.asarray(matched_hog, dtype=np.float32)
        )

    total = len(labels)
    detection_precision = (
        true_positives / (true_positives + false_positives)
        if true_positives + false_positives
        else 0.0
    )
    detection_recall = true_positives / total if total else 0.0
    matched_total = len(matched_indices)
    matched_index_array = np.asarray(matched_indices, dtype=np.int64)
    results = {}
    for name, predictions in (
        ('V3 YOLO + HOG + SVM', svm_predictions),
        ('V4 YOLO V3 + Custom CNN', cnn_predictions),
    ):
        matched_predictions = predictions[matched_index_array]
        matched_accuracy = (
            accuracy_score(labels[matched_index_array], matched_predictions)
            if matched_total
            else 0.0
        )
        results[name] = {
            **calculate_metrics(labels, predictions),
            'Matched-box accuracy': matched_accuracy,
        }
    return results, detection_precision, detection_recall, matched_total


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            'So sánh CNN ROI và V4 YOLO V3 + CNN với các baseline HOG-SVM.'
        )
    )
    parser.add_argument('--cnn', type=Path, default=DEFAULT_CNN_PATH)
    parser.add_argument('--detector', type=Path, default=DEFAULT_DETECTOR_PATH)
    parser.add_argument('--v2-svm', type=Path, default=DEFAULT_V2_SVM_PATH)
    parser.add_argument('--v3-svm', type=Path, default=DEFAULT_V3_SVM_PATH)
    parser.add_argument('--imgsz', type=int, default=256)
    parser.add_argument('--confidence', type=float, default=0.25)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument(
        '--device',
        choices=('auto', 'cpu', '0'),
        default='0',
        help='Thiết bị CNN và YOLO.',
    )
    args = parser.parse_args()
    if args.imgsz < 32 or args.batch_size < 1:
        parser.error('--imgsz phải >=32 và --batch-size phải >0.')
    if not 0 <= args.confidence <= 1:
        parser.error('--confidence phải nằm trong [0, 1].')
    for path in (args.detector, args.v2_svm, args.v3_svm, TEST_CSV_PATH):
        if not path.is_file():
            raise FileNotFoundError(f'Không tìm thấy artifact hoặc dữ liệu: {path}')
    if not args.cnn.is_file():
        raise FileNotFoundError(f'Không tìm thấy checkpoint CNN: {args.cnn}')

    device = resolve_torch_device(args.device)
    detector_device = args.device
    cnn = load_custom_cnn(args.cnn, device, NUM_CLASSES, INPUT_SIZE)
    detector = load_yolo_model(args.detector)
    v2_svm = joblib.load(args.v2_svm)
    v3_svm = joblib.load(args.v3_svm)
    metadata = pd.read_csv(TEST_CSV_PATH)
    test_hog, hog_labels = ensure_test_hog()

    roi_labels, cnn_roi_predictions = roi_cnn_predictions(
        cnn,
        device,
        args.batch_size,
    )
    if not np.array_equal(roi_labels, hog_labels):
        raise ValueError('Thứ tự Test ROI CNN không khớp nhãn HOG.')
    v2_metrics = calculate_metrics(hog_labels, v2_svm.predict(test_hog))
    cnn_roi_metrics = calculate_metrics(hog_labels, cnn_roi_predictions)

    yolo_metrics, detection_precision, detection_recall, matched_total = (
        evaluate_yolo_pipelines(
            detector,
            cnn,
            v3_svm,
            metadata,
            device,
            detector_device,
            args.imgsz,
            args.confidence,
        )
    )
    classifier_only_fields = {
        'Detection precision IoU50': np.nan,
        'Detection recall IoU50': np.nan,
        'Matched detections': len(hog_labels),
    }
    rows = [
        {
            'Pipeline': 'V2 HOG + SVM (ground-truth ROI)',
            **classifier_only_fields,
            'Matched-box accuracy': v2_metrics['Accuracy'],
            'End-to-end accuracy': v2_metrics['Accuracy'],
            'End-to-end macro recall': v2_metrics['Macro Recall'],
            'End-to-end macro F1': v2_metrics['Macro F1'],
        },
        {
            'Pipeline': 'Custom CNN (ground-truth ROI)',
            **classifier_only_fields,
            'Matched-box accuracy': cnn_roi_metrics['Accuracy'],
            'End-to-end accuracy': cnn_roi_metrics['Accuracy'],
            'End-to-end macro recall': cnn_roi_metrics['Macro Recall'],
            'End-to-end macro F1': cnn_roi_metrics['Macro F1'],
        },
    ]
    for pipeline, metrics in yolo_metrics.items():
        rows.append(
            {
                'Pipeline': pipeline,
                'Detection precision IoU50': detection_precision,
                'Detection recall IoU50': detection_recall,
                'Matched detections': matched_total,
                'Matched-box accuracy': metrics['Matched-box accuracy'],
                'End-to-end accuracy': metrics['Accuracy'],
                'End-to-end macro recall': metrics['Macro Recall'],
                'End-to-end macro F1': metrics['Macro F1'],
            }
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_path = RESULTS_DIR / 'metrics_v4_yolo_cnn_test.csv'
    pd.DataFrame(rows).to_csv(metrics_path, index=False)
    cnn_recalls = recall_score(
        hog_labels,
        cnn_roi_predictions,
        labels=np.arange(NUM_CLASSES),
        average=None,
        zero_division=0,
    )
    pd.DataFrame(
        {'ClassId': np.arange(NUM_CLASSES), 'CNN ROI Recall': cnn_recalls}
    ).to_csv(RESULTS_DIR / 'recall_per_class_v4_cnn_test.csv', index=False)

    for row in rows:
        print(
            f"[TEST] {row['Pipeline']}: "
            f"accuracy={row['End-to-end accuracy']:.4f}, "
            f"macro_recall={row['End-to-end macro recall']:.4f}, "
            f"macro_f1={row['End-to-end macro F1']:.4f}"
        )
    print(
        f'[TEST YOLO] precision@IoU0.5={detection_precision:.4f}, '
        f'recall@IoU0.5={detection_recall:.4f}, '
        f'matched={matched_total:,}/{len(metadata):,}'
    )
    print(f'[SUCCESS] Metrics saved to {metrics_path.resolve()}')


if __name__ == '__main__':
    main()
