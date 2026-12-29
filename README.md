# DigitSense

A handwritten digit recognition project built using a neural network implemented from scratch with NumPy.

## Overview

DigitSense recognizes handwritten digits (0–9) using the Scikit-learn digits dataset, containing 8×8 grayscale images.

The neural network performs forward propagation, calculates cross-entropy loss, applies backpropagation and updates parameters using gradient descent.

## Architecture

**64 → 32 → 16 → 10**

- Input layer: 64 features
- Hidden layers: 32 and 16 neurons with ReLU activation
- Output layer: 10 neurons with Softmax activation

## Results

| Metric     | Accuracy |
| Training   | 97.45%   |
| Validation | 94.44%   |
| Test       | 96.30%   |

## Technologies

- Python
- NumPy
- Matplotlib
- Scikit-learn

## Project Structure

- `main.py` — Neural network implementation and evaluation.
- `working.md` — Concepts and implementation explanation.
- `analysis.md` — Results and performance analysis.
- `report.md` — Formal project report.
- `results/` — Training loss, confusion matrix and sample predictions.

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the project:

```bash
python main.py
```

## Key Learning

This project demonstrates how a basic neural network works internally, including initialization, forward propagation, activation functions, loss calculation, backpropagation and gradient descent.