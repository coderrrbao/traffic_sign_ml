from pathlib import Path
import shutil
from typing import Union

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from src.preprocessing.common import validate_roi


def prepare_yolo_dataset(
    csv_path: Path,
    raw_data_dir: Path,
    output_dir: Path,
    validation_fraction: float = 0.1,
    train_fraction: float = 1.0,
    random_state: int = 42,
) -> Path:
    if not 0 < validation_fraction < 1:
        raise ValueError('validation_fraction phải nằm trong khoảng (0, 1).')
    if not 0 < train_fraction <= 1:
        raise ValueError('train_fraction phải nằm trong khoảng (0, 1].')
    if not csv_path.is_file():
        raise FileNotFoundError(f'Không tìm thấy CSV annotation: {csv_path}')

    dataframe = pd.read_csv(csv_path)
    required_columns = {
        'Width', 'Height', 'Roi.X1', 'Roi.Y1', 'Roi.X2', 'Roi.Y2', 'Path',
    }
    if not required_columns.issubset(dataframe.columns):
        raise ValueError(f'{csv_path.name} thiếu cột ROI cần cho YOLO.')
    if dataframe.empty:
        raise ValueError(f'{csv_path.name} không có annotation.')

    groups = dataframe['Path'].map(
        lambda value: str(Path(str(value)).with_suffix('')).rsplit('_', 1)[0]
    )
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=validation_fraction,
        random_state=random_state,
    )
    train_positions, validation_positions = next(
        splitter.split(dataframe, groups=groups)
    )
    if train_fraction < 1:
        rng = np.random.default_rng(random_state)
        train_groups = groups.iloc[train_positions].unique()
        selected_group_count = max(
            1,
            int(np.ceil(len(train_groups) * train_fraction)),
        )
        selected_groups = set(
            rng.choice(train_groups, size=selected_group_count, replace=False)
        )
        train_positions = np.asarray(
            [
                position
                for position in train_positions
                if groups.iloc[position] in selected_groups
            ],
            dtype=np.int64,
        )
    split_by_position = {
        **{int(position): 'train' for position in train_positions},
        **{int(position): 'val' for position in validation_positions},
    }

    for split_name in ('train', 'val'):
        (output_dir / 'images' / split_name).mkdir(parents=True, exist_ok=True)
        (output_dir / 'labels' / split_name).mkdir(parents=True, exist_ok=True)

    selected_positions = np.concatenate((train_positions, validation_positions))
    for position in selected_positions:
        row = dataframe.iloc[int(position)]
        position = int(position)
        split_name = split_by_position[position]
        relative_image = Path(str(row['Path']).replace('\\', '/'))
        source_image = raw_data_dir / relative_image
        if not source_image.is_file():
            raise FileNotFoundError(f'Không tìm thấy ảnh Train: {source_image}')

        image_name = f'{position:05d}_{source_image.name}'
        target_image = output_dir / 'images' / split_name / image_name
        if not target_image.exists():
            try:
                target_image.hardlink_to(source_image)
            except OSError:
                shutil.copy2(source_image, target_image)

        width = int(row['Width'])
        height = int(row['Height'])
        x1, y1, x2, y2 = validate_roi(
            (
                int(row['Roi.X1']),
                int(row['Roi.Y1']),
                int(row['Roi.X2']),
                int(row['Roi.Y2']),
            ),
            (height, width, 3),
        )
        center_x = ((x1 + x2) / 2) / width
        center_y = ((y1 + y2) / 2) / height
        box_width = (x2 - x1) / width
        box_height = (y2 - y1) / height
        label_path = (
            output_dir / 'labels' / split_name / f'{target_image.stem}.txt'
        )
        label_path.write_text(
            f'0 {center_x:.8f} {center_y:.8f} '
            f'{box_width:.8f} {box_height:.8f}\n',
            encoding='utf-8',
        )

    yaml_path = output_dir / 'dataset.yaml'
    yaml_path.write_text(
        f"path: '{output_dir.resolve().as_posix()}'\n"
        'train: images/train\n'
        'val: images/val\n'
        'names:\n'
        '  0: traffic_sign\n',
        encoding='utf-8',
    )
    print(
        f'[INFO] YOLO dataset: {len(train_positions):,} train, '
        f'{len(validation_positions):,} validation images.'
    )
    return yaml_path


def prepare_multiscene_yolo_dataset(
    scene_dataset_dir: Path,
    gtsrb_csv_path: Path,
    gtsrb_raw_data_dir: Path,
    output_dir: Path,
    validation_fraction: float = 0.1,
    closeups_per_class: int = 12,
    random_state: int = 42,
) -> Path:
    if not 0 < validation_fraction < 1:
        raise ValueError('validation_fraction phải nằm trong khoảng (0, 1).')
    if closeups_per_class < 0:
        raise ValueError('closeups_per_class không được âm.')
    if not gtsrb_csv_path.is_file():
        raise FileNotFoundError(f'Không tìm thấy GTSRB Train.csv: {gtsrb_csv_path}')

    scene_train_images = sorted(
        path
        for path in (scene_dataset_dir / 'Train' / 'images').iterdir()
        if path.is_file() and path.suffix.lower() in {'.jpg', '.jpeg', '.png'}
    )
    scene_test_images = sorted(
        path
        for path in (scene_dataset_dir / 'Test' / 'images').iterdir()
        if path.is_file() and path.suffix.lower() in {'.jpg', '.jpeg', '.png'}
    )
    if len(scene_train_images) < 2 or not scene_test_images:
        raise ValueError('GTSDB cần ít nhất 2 ảnh Train và 1 ảnh Test.')

    rng = np.random.default_rng(random_state)
    validation_count = max(
        1,
        int(np.ceil(len(scene_train_images) * validation_fraction)),
    )
    validation_indices = set(
        rng.choice(
            len(scene_train_images),
            size=validation_count,
            replace=False,
        ).tolist()
    )

    def link_image(source: Path, target: Path) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            return
        try:
            target.hardlink_to(source)
        except OSError:
            shutil.copy2(source, target)

    def copy_scene_image(source: Path, split_name: str) -> None:
        image_name = f'scene_{source.stem}{source.suffix.lower()}'
        target_image = output_dir / 'images' / split_name / image_name
        link_image(source, target_image)

        source_label = (
            scene_dataset_dir
            / split_name.replace('val', 'Train').replace('train', 'Train').replace('test', 'Test')
            / 'labels'
            / f'{source.stem}.txt'
        )
        if not source_label.is_file():
            return

        output_label = output_dir / 'labels' / split_name / f'{target_image.stem}.txt'
        output_label.parent.mkdir(parents=True, exist_ok=True)
        converted_rows = []
        for line_number, line in enumerate(
            source_label.read_text(encoding='utf-8-sig').splitlines(),
            start=1,
        ):
            parts = line.split()
            if not parts:
                continue
            if len(parts) != 5:
                raise ValueError(
                    f'Nhãn YOLO không hợp lệ: {source_label}:{line_number}'
                )
            try:
                int(parts[0])
                x_center, y_center, width, height = map(float, parts[1:])
            except ValueError as error:
                raise ValueError(
                    f'Nhãn YOLO không hợp lệ: {source_label}:{line_number}'
                ) from error
            if (
                not np.isfinite([x_center, y_center, width, height]).all()
                or not 0 <= x_center <= 1
                or not 0 <= y_center <= 1
                or not 0 < width <= 1
                or not 0 < height <= 1
                or x_center - width / 2 < 0
                or y_center - height / 2 < 0
                or x_center + width / 2 > 1
                or y_center + height / 2 > 1
            ):
                raise ValueError(
                    f'Tọa độ box YOLO ngoài phạm vi: {source_label}:{line_number}'
                )
            converted_rows.append(
                f'0 {x_center:.8f} {y_center:.8f} {width:.8f} {height:.8f}'
            )
        output_label.write_text(
            '\n'.join(converted_rows) + ('\n' if converted_rows else ''),
            encoding='utf-8',
        )

    for image_index, image_path in enumerate(scene_train_images):
        split_name = 'val' if image_index in validation_indices else 'train'
        copy_scene_image(image_path, split_name)
    for image_path in scene_test_images:
        copy_scene_image(image_path, 'test')

    train_metadata = pd.read_csv(gtsrb_csv_path)
    required_columns = {
        'ClassId', 'Path', 'Width', 'Height',
        'Roi.X1', 'Roi.Y1', 'Roi.X2', 'Roi.Y2',
    }
    if not required_columns.issubset(train_metadata.columns):
        raise ValueError('Train.csv thiếu cột cần để tạo nhãn YOLO.')
    closeup_count = 0
    if closeups_per_class:
        sampled_groups = [
            group.sample(
                n=min(closeups_per_class, len(group)),
                random_state=random_state + int(class_id),
            )
            for class_id, group in train_metadata.groupby('ClassId', sort=True)
        ]
        sampled_rows = pd.concat(sampled_groups).sort_index()
        for row_index, row in sampled_rows.iterrows():
            relative_image = Path(str(row['Path']).replace('\\', '/'))
            source_image = gtsrb_raw_data_dir / relative_image
            if not source_image.is_file():
                raise FileNotFoundError(
                    f'Không tìm thấy ảnh GTSRB: {source_image}'
                )
            image_name = (
                f'closeup_{int(row["ClassId"]):02d}_{int(row_index):05d}'
                f'{source_image.suffix.lower()}'
            )
            target_image = output_dir / 'images' / 'train' / image_name
            link_image(source_image, target_image)
            width = int(row['Width'])
            height = int(row['Height'])
            x1, y1, x2, y2 = validate_roi(
                (
                    int(row['Roi.X1']),
                    int(row['Roi.Y1']),
                    int(row['Roi.X2']),
                    int(row['Roi.Y2']),
                ),
                (height, width, 3),
            )
            center_x = ((x1 + x2) / 2) / width
            center_y = ((y1 + y2) / 2) / height
            box_width = (x2 - x1) / width
            box_height = (y2 - y1) / height
            label_path = (
                output_dir / 'labels' / 'train' / f'{target_image.stem}.txt'
            )
            label_path.parent.mkdir(parents=True, exist_ok=True)
            label_path.write_text(
                f'0 {center_x:.8f} {center_y:.8f} '
                f'{box_width:.8f} {box_height:.8f}\n',
                encoding='utf-8',
            )
            closeup_count += 1

    output_dir.mkdir(parents=True, exist_ok=True)
    yaml_path = output_dir / 'dataset.yaml'
    yaml_path.write_text(
        f"path: '{output_dir.resolve().as_posix()}'\n"
        'train: images/train\n'
        'val: images/val\n'
        'test: images/test\n'
        'names:\n'
        '  0: traffic_sign\n',
        encoding='utf-8',
    )
    print(
        f'[INFO] GTSDB scenes: {len(scene_train_images) - validation_count:,} train, '
        f'{validation_count:,} validation, {len(scene_test_images):,} test; '
        f'GTSRB close-ups: {closeup_count:,} train.'
    )
    return yaml_path
