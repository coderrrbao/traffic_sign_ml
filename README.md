# GTSRB Traffic Sign Recognition

Project for training and evaluating traffic-sign classifiers on GTSRB, with a
progression from raw pixels to HOG features and YOLO-based localization.

## Version map

| Version | Pipeline | Default artifacts |
| --- | --- | --- |
| V1 | Grayscale 32×32 raw pixels (1,024 values) + selected Random Forest | `models/model_v1_pixel_best.pkl` |
| V2 | HOG (324 values) + balanced RBF-SVM, using the supplied ROI | `models/model_v2_hog_svm.pkl` |
| V3 | YOLO detects the sign, then HOG + SVM classifies the crop | `models/yolo_v3_sign.pt`, `models/model_v3_hog_svm.pkl` |
| V4 | Multi-scene YOLO detects signs; custom CNN classifies each detected crop | `models/yolo_v4_multiscene.pt`, `models/model_v4_yolo_cnn_rtx3050.pt` |

V1 and V2 classify a provided sign crop; they do not locate signs in a full
scene. V3 adds localization. Its video mode uses YOLO tracking and a short
majority-vote history per track to reduce label flicker, while processing one
frame at a time to keep memory bounded.

Experiment notebooks, generated models, and results are under
`experiments/Experiment_1/` through `experiments/Experiment_4/`;
runnable prediction and evaluation scripts live in `src/`.
V4 trains a multi-scene YOLO detector on GTSDB road scenes plus a balanced
sample of GTSRB close-up crops, then uses the custom CNN to classify detected
sign crops. V3 retains its own detector and HOG-SVM classifier.

## Project layout

- `src/` contains reusable preprocessing, dataset, detection, model, API,
  prediction, and evaluation code.
- `src/preprocessing/common.py` provides shared image loading, ROI validation/cropping,
  and resizing used across the experiment pipelines.
- `src/preprocessing/pixels.py`, `hog.py`, `cnn.py`, and `yolo.py` keep
  algorithm-specific feature extraction and YOLO annotation preparation separate.
- `src/api/` contains the FastAPI server and the V4 image preprocessing/inference pipeline.
- `src/predict/` contains the V1–V4 image/video prediction entry points.
- `src/evaluate/` contains the V2–V4 evaluation entry points and V3 evaluation pipeline.
- `experiments/Experiment_1/` through `Experiment_4/` contain notebooks,
  `models/`, and `results/`; training workflows are run from their notebooks.
- The shared V1/V2 classifier is in `src/predict/predict_v1.py`.
- Project-wide EDA is in `experiments/Experiment_0_EDA/experiments_0_eda.ipynb`;
  it covers GTSRB close-up/ROI data and GTSDB wide-road scenes in the same
  notebook, with outputs saved under `experiments/Experiment_0_EDA/results/`.
- `docs/.gitkeep` preserves the documentation folder until project docs are added.

## EDA

Open and run `experiments/Experiment_0_EDA/experiments_0_eda.ipynb` to audit
GTSRB close-up data and GTSDB wide-road scenes in one workflow. It reviews the
data dictionary, missing values, class imbalance, ROI/image distributions,
correlations, wide-scene box coverage, and preprocessing needs for V1–V4. EDA
reads `data/raw/` and `data/external/GTSDB_Train_and_Test/` without modifying
raw data; generated tables and plots are saved under
`experiments/Experiment_0_EDA/results/`.

Dataset references:

- GTSRB close-up classification dataset: [Kaggle GTSRB dataset](https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign/data), [Zenodo record](https://zenodo.org/records/11526387), and [original paper](https://ieeexplore.ieee.org/abstract/document/6033395).
- GTSDB wide-scene detection dataset: [Kaggle GTSDB dataset](https://www.kaggle.com/datasets/icebearogo/german-traffic-sign-detection-gtsdb-dataset) and [official benchmark page](https://benchmark.ini.rub.de/gtsdb_dataset.html).

These are dataset reference/distribution links; they do not prove which mirror
was used for the local copies in `data/`.

## Training

Run the training cells in the corresponding experiment notebook:

- V1 pixels + classifier: `experiments/Experiment_1/experiments_v1.ipynb`
- V2 HOG + SVM: `experiments/Experiment_2/experiments_v2.ipynb`
- V3 YOLO localization: `experiments/Experiment_3/experiments_v3.ipynb`
- V4 CNN and multi-scene YOLO: `experiments/Experiment_4/experiments_v4.ipynb`

The V4 notebook exposes `train_v4_cnn(...)` and
`train_v4_multiscene_detector(...)`. Set `RUN_CNN_TRAINING` or
`RUN_MULTISCENE_TRAINING` to `True` in the matching cell to train; both default
to `False` so running the notebook does not start a long GPU job.

The first V1 run extracts pixel features for all Train images and caches them in
`data/processed/`. The experiment measured about 12.5 minutes for extraction and
5 minutes for LinearSVC fitting on this machine. V2/V3 use the 324-dimensional
HOG cache. V3 training only fits YOLO on the full GTSRB `Train.csv` dataset of
cropped sign images, with a 10% track-grouped validation split; it does not
retrain the saved HOG-SVM classifier or run Test. YOLO uses batch size 2,
zero dataloader workers, and no image cache to limit peak memory. Reduce batch
to 1 if CUDA runs out of memory. Run the separate V3 evaluation command below
whenever you want to test saved artifacts.
V4 trains a separate multi-scene detector and a CNN on 32×32 RGB crops; both
checkpoints are saved under `models/` and mirrored under
`experiments/Experiment_4/models/`. The detector
training notebook cell reports localization metrics on the held-out GTSDB Test split.
The V4 evaluator continues to compare the GTSRB ROI classifiers and the V3
detector baseline. CNN training requires at least 5.5 GiB
of currently available RAM by default and checks available RAM every 50 training
batches, stopping if it falls below 4 GiB.
The multiscene detector training cell reads
`data/external/GTSDB_Train_and_Test/`, reserves 10% of its Train images for
validation, evaluates on its official Test split, and adds 12 balanced close-up
GTSRB samples per class to the detector's training set. It saves a new detector
checkpoint separately from the existing V3 detector.
The Grad-CAM command writes its annotated image to
`experiments/Experiment_4/results/predictions/v4_gradcam.png` by default.
On Windows, install a CUDA-enabled PyTorch build in the project environment
before V3 training; the generic `requirements.txt` does not select a CUDA wheel:

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade torch==2.14.1+cu130 torchvision==0.29.1+cu130 --index-url https://download.pytorch.org/whl/cu130
```

Verify that `.venv` sees the RTX before training:

```powershell
.\.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable')"
```

To evaluate the classifiers using the ground-truth Test ROIs:

```powershell
.\.venv\Scripts\python.exe -m src.evaluate.evaluate_v2
```

V3 evaluation is separate from training and loads the saved classifier and
detector without retraining:

```powershell
.\.venv\Scripts\python.exe -m src.evaluate.evaluate_v3 --imgsz 256 --device cpu
```

Evaluate V4 using the saved CNN and detector:

```powershell
.\.venv\Scripts\python.exe -m src.evaluate.evaluate_v4 --device 0 --imgsz 256
```

For full-data YOLO training on Colab, open
`experiments/Experiment_3/train_v3_yolo_full_colab.ipynb`. It expects `Train/`, `Test/`,
`Train.csv`, and `Test.csv` directly under `MyDrive/ml`; it copies the existing
`Train/` folder without ZIP extraction and requires a GPU (it stops before
mounting Drive or copying data if none is available). The full-data detector
checkpoint is saved separately to
`MyDrive/ml/models/yolo_v3_sign_full.pt`, while keeping the experiment copy
under `MyDrive/ml/experiments/Experiment_3/models/yolo_v3_sign_full.pt`; this leaves the
existing V3 detector unchanged.

## Prediction

V1 full-image/raw-pixel classification:

```powershell
.\.venv\Scripts\python.exe -m src.predict.predict_v1 --version v1 --image test\sign.jpg
```

V2 HOG + SVM classification:

```powershell
.\.venv\Scripts\python.exe -m src.predict.predict_v2 --image data\raw\Test\00000.png
```

V3 detection and classification on one image:

```powershell
.\.venv\Scripts\python.exe -m src.predict.predict_v3 --image test\street.jpg
```

V3 video/webcam inference with tracking and temporal smoothing:

```powershell
.\.venv\Scripts\python.exe -m src.predict.predict_video --source video.mp4 --output experiments\Experiment_3\results\predictions\v3_video.mp4 --device 0
```

V4 full-scene detection, CNN classification, and Grad-CAM:

```powershell
.\.venv\Scripts\python.exe -m src.predict.predict_v4 --image test\street.jpg --device 0
```

Use `--source 0` for the default webcam and add `--show` for a live preview.
The video loop does not load an entire video into memory. Actual throughput
depends on the video resolution, YOLO image size, and CPU/GPU.

## Experiments and results

- `experiments/Experiment_1/experiments_v1.ipynb` compares classifier baselines, evaluates V2
  with/without ROI, and records the V1 raw-pixel experiment.
- `experiments/Experiment_2/experiments_v2.ipynb` compares V1 raw pixels with V2 HOG + SVM on
  the same Test images.
- `experiments/Experiment_3/experiments_v3.ipynb` includes optional YOLO training on cropped
  GTSRB images, compares V1–V3, and evaluates the pipeline on one labeled wide-scene GTSDB image.
- `experiments/Experiment_4/experiments_v4.ipynb` includes optional CNN and
  multi-scene YOLO training, evaluates the detector on GTSDB and the CNN on
  GTSRB, then demonstrates the combined pipeline.
- Test/evaluation cells in V1–V4 load saved checkpoints and prepare their own evaluation inputs;
  run them independently without executing model-training cells.
- Metrics and per-class reports are saved under the corresponding experiment's
  `results/evaluation/` directory.

## API demo

Install the API dependencies from `requirements.txt`, then start the server
from the project root:

```powershell
.\.venv\Scripts\python.exe -m uvicorn src.api.app:app --reload
```

Open `http://127.0.0.1:8000/` to choose an image for a single prediction or a
video for continuous detection. Image uploads use `POST /predict`; video frames
are sent sequentially as JPEG binary messages over `/ws/predict`, with
detections drawn over the playing video. Video inference uses a 0.30 YOLO
confidence threshold and draws each completed frame prediction immediately.
Both image and video results are returned and drawn only when the CNN's top
class softmax score is at least 0.95. Image prediction retains its 0.25 YOLO
threshold. The API automatically uses CUDA
when available and otherwise falls back to CPU; it processes at most one video
frame at a time and skips frames while inference is busy to avoid a growing
queue. The API uses YOLO image size 640 to improve localization of smaller
signs. The V4 YOLO + CNN pipeline loads both default checkpoints from
`models/` at startup.
`POST /predict/json` also accepts JSON in the form
`{"image_base64":"<base64-encoded-image>"}`. Interactive API docs are at
`http://127.0.0.1:8000/docs`.
