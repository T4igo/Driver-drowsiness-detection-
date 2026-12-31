# Driver Drowsiness Detection

A real-time, computer-vision prototype that estimates eye closure from facial landmarks and optionally combines it with a two-class EfficientNet-B0 image classifier.

[Browser demo](https://t4igo.github.io/Driver-drowsiness-detection-/) · [Model configuration](models/model_config.json) · [MIT license](LICENSE)

## Architecture

```mermaid
flowchart LR
  A[Camera frame] --> B[MediaPipe FaceMesh]
  B --> C[Eye aspect ratio]
  C --> D[Personal calibration and time threshold]
  A --> E[Optional EfficientNet-B0]
  E --> D
  D --> F[Visual and audio alert]
```

The browser demo uses MediaPipe and geometric eye measurements only. The desktop implementations can additionally use the trained classifier if its checkpoint is available.

## Installation

Use Python 3.10 or 3.11 with a working webcam.

```bash
git clone https://github.com/T4igo/Driver-drowsiness-detection-.git
cd Driver-drowsiness-detection-
python -m venv .venv
source .venv/bin/activate
# Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

## Run

```bash
python src/drowsiness_demo.py
python src/drowsiness_inference_v3.py --source 0 --ear_threshold 0.22 --alert 1.5
```

Use `--source 1` for another camera, `--model_threshold 0.40` to adjust the image classifier, and `--no_calibration` to skip calibration.

For dual-mode inference, place your compatible trained checkpoint at `models/drowsiness_model.pth`. The checkpoint is not included. Both scripts use EAR-only mode without it. The model configuration defines the expected input size and class order.

## Evaluation artifacts

The repository contains existing experiment plots. The model configuration records a best validation F1 of 0.8858. These artifacts are **not independently reproducible from this repository yet**: the training script, dataset splits and checkpoint are not included.

| Confusion matrix | Training curves |
| --- | --- |
| ![Confusion matrix](outputs/confusion_matrix.png) | ![Training curves](outputs/training_curves.png) |

[Grad-CAM visualization](outputs/gradcam.png)

## Tests

```bash
python -m unittest discover -s tests -v
```

The tests verify the geometric EAR calculation without requiring a camera or trained checkpoint.

## Repository layout

- `src/`: desktop dashboard, inference and shared geometry.
- `models/`: inference configuration and checkpoint location.
- `outputs/`: existing experiment plots.
- `tests/`: geometric unit tests.
- `index.html`: browser-based demo.

## Limitations

Lighting, occlusions, camera placement and individual eye geometry can affect performance. This is an engineering prototype, not a certified driver-monitoring or safety system. It must not be relied on to prevent accidents.

## License

MIT. See [LICENSE](LICENSE).
