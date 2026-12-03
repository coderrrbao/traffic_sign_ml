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
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)

from src.preprocessing.hog import convert_dataset_to_npy


DATA_DIR = PROJECT_ROOT / 'data' / 'raw'
TEST_CSV_PATH = DATA_DIR / 'Test.csv'
TEST_FEATURES_PATH = PROJECT_ROOT / 'data' / 'processed' / 'test_hog.npy'
TEST_LABELS_PATH = PROJECT_ROOT / 'data' / 'processed' / 'test_labels.npy'
DEFAULT_MODEL_PATH = (
    PROJECT_ROOT
    / 'models'
    / 'model_v2_hog_svm.pkl'
)
RESULTS_DIR = (
    PROJECT_ROOT
    / 'src'
    / 'experiments'
    / 'Experiment_2'
    / 'results'
    / 'evaluation'
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Đánh giá classifier V2 HOG + SVM trên Test với ROI chuẩn.'
    )
    parser.add_argument(
        '--model',
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help='Model HOG + SVM V2.',
    )
    args = parser.parse_args()
    if not args.model.is_file():
        raise FileNotFoundError(f'Không tìm thấy model V2: {args.model}')
    if not TEST_CSV_PATH.is_file():
        raise FileNotFoundError(f'Không tìm thấy Test.csv: {TEST_CSV_PATH}')

    metadata = pd.read_csv(TEST_CSV_PATH)
    if not TEST_FEATURES_PATH.is_file() or not TEST_LABELS_PATH.is_file():
        convert_dataset_to_npy(
            str(TEST_CSV_PATH),
            str(DATA_DIR),
            str(TEST_FEATURES_PATH),
            str(TEST_LABELS_PATH),
        )
    features = np.load(TEST_FEATURES_PATH)
    labels = np.load(TEST_LABELS_PATH).astype(np.int64)
    expected_labels = metadata['ClassId'].to_numpy(dtype=np.int64)
    if (
        features.ndim != 2
        or features.shape[1] != 324
        or len(features) != len(labels)
        or not np.array_equal(labels, expected_labels)
    ):
        raise ValueError('HOG Test không khớp thứ tự ảnh/nhãn trong Test.csv.')

    model = joblib.load(args.model)
    predictions = model.predict(features)
    metrics = {
        'Model': 'V2 HOG + SVM RBF',
        'Accuracy': accuracy_score(labels, predictions),
        'Macro Precision': precision_score(
            labels, predictions, average='macro', zero_division=0
        ),
        'Macro Recall': recall_score(
            labels, predictions, average='macro', zero_division=0
        ),
        'Macro F1': f1_score(
            labels, predictions, average='macro', zero_division=0
        ),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([metrics]).to_csv(
        RESULTS_DIR / 'metrics_v2_test.csv',
        index=False,
    )
    per_class_recall = recall_score(
        labels,
        predictions,
        labels=np.arange(43),
        average=None,
        zero_division=0,
    )
    pd.DataFrame(
        {'ClassId': np.arange(43), 'Recall': per_class_recall}
    ).to_csv(RESULTS_DIR / 'recall_per_class_v2_test.csv', index=False)
    print(
        f"[TEST V2] Accuracy={metrics['Accuracy']:.4f}, "
        f"Macro Recall={metrics['Macro Recall']:.4f}, "
        f"Macro F1={metrics['Macro F1']:.4f}"
    )


if __name__ == '__main__':
    main()
