import argparse
from collections import Counter, deque
from pathlib import Path
import sys
from typing import Deque, Dict, Optional, Union

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import joblib
import numpy as np

from src.preprocessing.common import crop_roi, resize_image
from src.preprocessing.hog import extract_hog_feature
from src.dataset.labels import CLASS_NAMES_VI
from src.detection.yolo_detector import (
    load_yolo_model,
    resolve_yolo_device,
)


DEFAULT_MODEL_PATH = (
    PROJECT_ROOT
    / 'models'
    / 'model_v3_hog_svm.pkl'
)
DEFAULT_DETECTOR_PATH = (
    PROJECT_ROOT
    / 'models'
    / 'yolo_v3_sign.pt'
)


def temporal_majority(
    history: Deque[int],
    current_class_id: int,
    window: int,
) -> int:
    if window < 1:
        raise ValueError('window phải lớn hơn 0.')
    history.append(current_class_id)
    while len(history) > window:
        history.popleft()
    counts = Counter(history)
    largest_count = max(counts.values())
    return next(
        class_id
        for class_id in reversed(history)
        if counts[class_id] == largest_count
    )


def resolve_source(source: str) -> Union[int, str]:
    if source.isdigit():
        return int(source)
    source_path = Path(source)
    if not source_path.is_file():
        raise FileNotFoundError(f'Không tìm thấy video: {source_path}')
    return str(source_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            'V3 video: YOLO tracking → HOG → SVM, đọc từng frame và '
            'làm mượt nhãn theo track.'
        )
    )
    parser.add_argument(
        '--source',
        required=True,
        help='Đường dẫn video hoặc chỉ số webcam (ví dụ 0).',
    )
    parser.add_argument(
        '--model',
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help='Model HOG + SVM V3.',
    )
    parser.add_argument(
        '--detector',
        type=Path,
        default=DEFAULT_DETECTOR_PATH,
        help='Trọng số YOLO V3.',
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=(
            PROJECT_ROOT
            / 'src'
            / 'experiments'
            / 'Experiment_3'
            / 'results'
            / 'predictions'
            / 'v3_video.mp4'
        ),
        help='Đường dẫn lưu video kết quả.',
    )
    parser.add_argument(
        '--confidence',
        type=float,
        default=0.25,
        help='Confidence tối thiểu YOLO.',
    )
    parser.add_argument(
        '--imgsz',
        type=int,
        default=640,
        help='Kích thước ảnh YOLO.',
    )
    parser.add_argument(
        '--smooth-window',
        type=int,
        default=5,
        help='Số dự đoán gần nhất để vote cho mỗi track.',
    )
    parser.add_argument(
        '--device',
        choices=('auto', 'cpu', '0'),
        default='auto',
        help='Thiết bị YOLO: tự chọn, CPU hoặc GPU 0.',
    )
    parser.add_argument(
        '--show',
        action='store_true',
        help='Hiển thị cửa sổ preview trong khi xử lý.',
    )
    args = parser.parse_args()

    if not 0 <= args.confidence <= 1:
        parser.error('--confidence phải nằm trong [0, 1].')
    if args.imgsz < 32 or args.smooth_window < 1:
        parser.error('--imgsz phải >= 32 và --smooth-window phải > 0.')
    if not args.model.is_file():
        raise FileNotFoundError(f'Không tìm thấy model V3: {args.model}')
    if not args.detector.is_file():
        raise FileNotFoundError(f'Không tìm thấy detector V3: {args.detector}')

    classifier = joblib.load(args.model)
    if getattr(classifier, 'n_features_in_', None) != 324:
        raise ValueError('Model V3 phải nhận vector HOG 324 chiều.')
    source = resolve_source(args.source)
    if isinstance(source, str) and Path(source).resolve() == args.output.resolve():
        parser.error('Video output must not overwrite the input source.')

    detector = load_yolo_model(args.detector)
    device = resolve_yolo_device(args.device)
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        capture.release()
        raise OSError(f'Không mở được nguồn video: {args.source}')

    writer = None
    histories: Dict[int, Deque[int]] = {}
    last_seen: Dict[int, int] = {}
    frame_index = 0
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            fps = 30.0
        args.output.parent.mkdir(parents=True, exist_ok=True)

        while True:
            read_ok, frame = capture.read()
            if not read_ok:
                break

            results = detector.track(
                source=frame,
                persist=True,
                tracker='bytetrack.yaml',
                imgsz=args.imgsz,
                conf=args.confidence,
                device=device,
                verbose=False,
            )
            annotated = frame.copy()
            if results and results[0].boxes is not None:
                result = results[0]
                raw_boxes = result.boxes.xyxy.cpu().numpy()
                scores = result.boxes.conf.cpu().numpy()
                raw_ids: Optional[np.ndarray] = None
                if result.boxes.id is not None:
                    raw_ids = result.boxes.id.int().cpu().numpy()

                frame_height, frame_width = frame.shape[:2]
                for detection_index, (raw_box, confidence) in enumerate(
                    zip(raw_boxes, scores)
                ):
                    x1, y1, x2, y2 = (
                        int(round(value)) for value in raw_box
                    )
                    x1 = max(0, min(frame_width, x1))
                    x2 = max(0, min(frame_width, x2))
                    y1 = max(0, min(frame_height, y1))
                    y2 = max(0, min(frame_height, y2))
                    if x2 <= x1 or y2 <= y1:
                        continue
                    crop = crop_roi(frame, (x1, y1, x2, y2))
                    crop_32 = resize_image(crop, (32, 32))
                    feature = extract_hog_feature(crop_32).reshape(1, -1)
                    class_id = int(classifier.predict(feature)[0])

                    track_id = None
                    if raw_ids is not None and detection_index < len(raw_ids):
                        track_id = int(raw_ids[detection_index])
                    if track_id is not None:
                        history = histories.setdefault(
                            track_id,
                            deque(maxlen=args.smooth_window),
                        )
                        class_id = temporal_majority(
                            history,
                            class_id,
                            args.smooth_window,
                        )
                        last_seen[track_id] = frame_index

                    label = f'{CLASS_NAMES_VI[class_id]} {confidence:.2f}'
                    if track_id is not None:
                        label = f'#{track_id} {label}'
                    cv2.rectangle(
                        annotated,
                        (x1, y1),
                        (x2, y2),
                        (0, 255, 0),
                        2,
                    )
                    cv2.putText(
                        annotated,
                        label,
                        (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 255, 0),
                        2,
                        cv2.LINE_AA,
                    )

            if writer is None:
                height, width = annotated.shape[:2]
                writer = cv2.VideoWriter(
                    str(args.output),
                    cv2.VideoWriter_fourcc(*'mp4v'),
                    fps,
                    (width, height),
                )
                if not writer.isOpened():
                    raise OSError(f'Không tạo được video đầu ra: {args.output}')
            writer.write(annotated)

            stale_ids = [
                track_id
                for track_id, seen_frame in last_seen.items()
                if frame_index - seen_frame > 60
            ]
            for track_id in stale_ids:
                histories.pop(track_id, None)
                last_seen.pop(track_id, None)

            frame_index += 1
            if args.show:
                cv2.imshow('V3 YOLO + HOG + SVM', annotated)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            if frame_index % 100 == 0:
                print(f'[INFO] Đã xử lý {frame_index:,} frame.')

        if frame_index == 0:
            raise ValueError('Nguồn video không chứa frame đọc được.')
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()

    print(
        f'[SUCCESS] Đã xử lý {frame_index:,} frame theo luồng và lưu: '
        f'{args.output.resolve()}'
    )


if __name__ == '__main__':
    main()