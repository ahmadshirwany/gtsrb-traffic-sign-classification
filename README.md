# GTSRB Traffic-Sign Classification (PyTorch)

Image-classification models for the German Traffic Sign Recognition Benchmark
(GTSRB), implemented in PyTorch. The repository compares a fully-connected
baseline against a small convolutional network on the same data, with a single
configurable training script.

This is a cleaned-up, reproducible version of work I originally did for my MSc
*Advanced Machine Learning* coursework at Tampere University. The exercise
scripts were consolidated into a small package, the convolutional feature size
is now inferred automatically, and the data loader reads the public GTSRB
dataset rather than a course-provided bundle.

## Models

| Name     | Description                                                        |
|----------|--------------------------------------------------------------------|
| `mlp`    | Flatten → 100 → 100 → classes, ReLU activations                    |
| `mlp_bn` | Same MLP with batch normalisation after each hidden layer          |
| `cnn`    | Conv(3→10, k3, s2) → pool → Conv(10→10, k3, s2) → pool → linear head |

All models take 64×64 RGB images by default and output class logits (softmax is
applied inside `CrossEntropyLoss`).

## Project structure

```
gtsrb-traffic-sign-classification/
├── README.md
├── requirements.txt
├── data/              # dataset goes here (git-ignored); see data/README.md
└── src/
    ├── data.py        # ImageFolder loader + train/val split
    ├── models.py      # MLP, MLP+BatchNorm, CNN
    └── train.py       # CLI training and evaluation
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # optional
pip install -r requirements.txt
```

Then download GTSRB and arrange it as described in [`data/README.md`](data/README.md).

## Usage

```bash
# Train the CNN for 10 epochs
python src/train.py --model cnn --data-dir data --epochs 10

# Train the batch-norm MLP with a different learning rate
python src/train.py --model mlp_bn --epochs 15 --lr 0.01

# Save the trained weights
python src/train.py --model cnn --epochs 10 --save cnn.pth
```

Run `python src/train.py --help` for all options (image size, batch size,
validation split, seed).

## Results

Fill in after running on your dataset split:

| Model    | Validation accuracy |
|----------|---------------------|
| `mlp`    | 73.25%              |
| `mlp_bn` | 79.83%              |
| `cnn`    | 56.70%              |

## Notes

- The dataset is **not** included; only the public GTSRB benchmark is used.
- Random seed is fixed (`--seed`, default 42) for reproducible splits.
- CPU and GPU are both supported; the script selects CUDA automatically when
  available.
