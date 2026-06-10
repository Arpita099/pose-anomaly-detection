# Self-Supervised Transformer for Human Pose/Sensor Sequence Reconstruction and Anomaly Detection

A self-supervised Transformer pipeline that learns normal motion patterns from time-series data (pose keypoints or sensor signals) and identifies unusual movement through reconstruction error — **without requiring labeled data**.

## Pipeline

```
Dataset (Video / UCI HAR / Pose Keypoints)
            │
            ▼
  Data Conversion (convert_ucihar.py / extract_poses.py)
            │
            ▼
  Sequence Windowing + Random Masking (dataset.py)
            │
            ▼
  Transformer Encoder Network (model.py)
            │
            ▼
  Reconstruction Head — Predict Masked Values
            │
            ▼
  Self-Supervised Training on Normal Data (train.py)
            │
            ▼
  Anomaly Detection via Reconstruction Error (detect.py)
            │
            ▼
  Visualization & Interpretation (visualize.py)
```

## Supported Data Modes

| Mode | Input | Features |
|------|-------|----------|
| **UCI HAR** | Smartphone sensor signals (`.txt`) | 9 channels × 128 timesteps |
| **Pose** | Video files (`.mp4`) | 33 MediaPipe keypoints × 3 |

## Setup

### Install dependencies

```bash
conda create -n pose_anomaly python=3.10
conda activate pose_anomaly
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install opencv-python numpy matplotlib mediapipe tqdm
```

### With UCI HAR Dataset

```bash
# Step 1: Convert UCI HAR to .npy format
python convert_ucihar.py --input "path/to/UCI HAR Dataset/" --normal 1

# Step 2: Train on normal data (WALKING)
python train.py --data data/poses/train_normal.npy --epochs 50

# Step 3: Detect anomalies on test data
python detect.py --npy data/poses/test_all.npy --checkpoint checkpoints/best_model.pt

# Step 4: Visualize results
python visualize.py --anomalies output/test_all_anomalies.npy --npy data/poses/test_all.npy
```

### With Video Data

```bash
# Step 1: Extract poses from videos
python extract_poses.py --input data/videos/

# Step 2-4: Same as above (set DATA_MODE="pose" in config.py)
```

## Configuration

Edit `config.py` to customize:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `DATA_MODE` | `"ucihar"` | `"ucihar"` or `"pose"` |
| `D_MODEL` | 128 | Transformer embedding dimension |
| `NHEAD` | 8 | Attention heads |
| `NUM_LAYERS` | 4 | Transformer encoder layers |
| `MASK_RATIO` | 0.20 | Fraction of coordinates masked |
| `EPOCHS` | 50 | Training epochs |
| `ANOMALY_K` | 2.0 | Threshold = mean + K × std |

## Results (UCI HAR)

Trained on **WALKING** (activity 1) only:

| Activity | Mean Error | Flagged |
|----------|-----------|---------|
| WALKING (normal) | 0.0143 | 0% |
| WALKING_UPSTAIRS | 0.0179 | 0% |
| WALKING_DOWNSTAIRS | 0.0248 | 0% |
| SITTING | 0.0025 | 0% |
| STANDING | 0.0016 | 0% |
| **LAYING** | **0.0947** | **71.7%** |

## Project Structure

```
pose_anomaly/
├── config.py              # Configuration & hyperparameters
├── convert_ucihar.py      # UCI HAR dataset converter
├── extract_poses.py       # Video → MediaPipe pose extraction
├── dataset.py             # PyTorch dataset with windowing + masking
├── model.py               # Transformer encoder + reconstruction head
├── train.py               # Self-supervised training loop
├── detect.py              # Anomaly detection
├── visualize.py           # Error plots, activity breakdown, heatmaps
├── utils.py               # Shared helper functions
└── README.md
```

## License

MIT
