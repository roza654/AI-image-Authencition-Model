# Deepfake Image Detection

A machine learning project to detect fake/deepfake images using MobileNetV2 with transfer learning.

## Project Structure

```
imagedetect/
├── train.py          # Training script
├── predict.py        # Prediction script
├── Dataset/          # Dataset directory
│   ├── Train/        # Training images (Fake/ and Real/)
│   ├── Validation/   # Validation images
│   └── Test/         # Test images
├── deepfake_model.keras    # Trained model
└── README.md         # This file
```

## Setup

### Prerequisites
- Python 3.8+
- pip or conda

### Installation

1. Clone the repository:
```bash
git clone <your-repo-url>
cd imagedetect
```

2. Create and activate virtual environment:
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install tensorflow numpy scikit-learn
```

## Usage

### Training
```bash
python train.py
```
This will train the model on the images in `Dataset/Train/` and save the model as `deepfake_model.keras`.

### Prediction
```bash
python predict.py
```
This will evaluate the model on the test set and provide accuracy metrics.

## Model Details

- **Base Model**: MobileNetV2 (pre-trained on ImageNet)
- **Input Size**: 128x128 RGB images
- **Architecture**: Fine-tuned MobileNetV2 + custom Dense layers
- **Output**: Binary classification (Fake=0, Real=1)

## Dataset Structure

Ensure your dataset is organized as follows:

```
Dataset/
├── Train/
│   ├── Fake/
│   └── Real/
├── Validation/
│   ├── Fake/
│   └── Real/
└── Test/
    ├── Fake/
    └── Real/
```

## Results

The model achieves high accuracy in distinguishing between real and fake images using transfer learning and data augmentation techniques.

---

**Note**: Large model files and dataset folders are excluded from version control. Download them separately after cloning.
