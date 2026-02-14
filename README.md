# AnalFace

Real-time webcam-based facial attractiveness analyzer. Detects a face, classifies gender, analyzes facial symmetry and proportions, and displays a 1-10 attractiveness rating with a live overlay.

## How It Works

AnalFace uses a multi-stage pipeline that runs in real time on your webcam feed:

1. **Face Detection** - MediaPipe FaceLandmarker (468-point mesh) locates the face and extracts landmark coordinates
2. **Gender Classification** - OpenCV DNN with a Caffe model classifies gender (rolling vote smoothing over 15 frames)
3. **Symmetry Analysis** - Compares weighted left/right landmark pairs against the facial midline
4. **Proportions Analysis** - Scores 10 facial ratios (e.g. facial thirds, eye spacing, jaw-to-cheekbone) against gender-specific ideals
5. **ML Beauty Prediction** *(optional)* - ResNet18 trained on SCUT-FBP5500 provides an additional beauty score
6. **Rating Engine** - Combines all scores with gender-weighted factors, applies sigmoid mapping, and smooths over 20 frames to produce a final 1-10 rating

## Requirements

- Python 3.10+
- Webcam
- Windows, macOS, or Linux

## Installation

```bash
git clone https://github.com/PHawking/AnalFace.git
cd AnalFace
pip install -r requirements.txt
```

Required models (face landmarker + gender classifier) are **downloaded automatically** on first run.

## Usage

```bash
python main.py
```

### Options

| Flag | Description |
|------|-------------|
| `--camera N` / `-c N` | Camera index (default: 0) |

### Keyboard Controls

| Key | Action |
|-----|--------|
| `q` | Quit |
| `h` | Toggle help overlay |
| `l` | Toggle landmark display |
| `s` | Save screenshot |
| `c` | Switch camera |

## Optional: ML Beauty Model

For improved accuracy, you can train a ResNet18 beauty model on the [SCUT-FBP5500](https://github.com/HCIILAB/SCUT-FBP5500-Database-Release) dataset:

1. Download the SCUT-FBP5500 dataset and place the archive as `archive.zip` in the project root
2. Run the training script:
   ```bash
   python train_beauty.py
   ```
3. The trained weights are saved to `models/resnet18_beauty.pth` and will be picked up automatically on the next run

Without the ML model, the rating uses a 50/50 blend of symmetry and proportions. With it, the weights shift to include the ML score (e.g. 30/30/40 for female, 35/35/30 for male).

## Project Structure

```
AnalFace/
├── main.py                  # Entry point, webcam loop, keyboard controls
├── config.py                # All constants, landmarks, ideals, weights
├── model_downloader.py      # Auto-downloads required models on first run
├── face_detector.py         # MediaPipe FaceLandmarker (Tasks API)
├── gender_classifier.py     # OpenCV DNN Caffe gender classifier
├── symmetry_analyzer.py     # Weighted landmark pair symmetry scoring
├── proportions_analyzer.py  # Facial ratio analysis with gender-specific ideals
├── attractiveness_scorer.py # ResNet18 beauty model (optional)
├── rating_engine.py         # Score combination, sigmoid mapping, smoothing
├── overlay_renderer.py      # Drawing: bbox, landmarks, scores, bars
├── train_beauty.py          # Training script for the ML beauty model
└── requirements.txt
```

## License

Apache License 2.0 - see [LICENSE](LICENSE) for details.
