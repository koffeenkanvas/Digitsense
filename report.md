# DigitSense: Handwritten Digit Recognition Using a Neural Network

## 1. Abstract

DigitSense is a handwritten digit recognition project that uses a neural network implemented from scratch using NumPy. The model is trained on the Scikit-learn digits dataset, which contains 8×8 grayscale images representing digits from 0 to 9.

The project demonstrates forward propagation, activation functions, loss calculation, backpropagation and gradient descent.

## 2. Objectives

- Understand the working of a neural network.
- Implement a neural network using NumPy.
- Recognize handwritten digits from image data.
- Understand backpropagation and gradient descent.
- Evaluate model performance using accuracy and a confusion matrix.

## 3. Dataset

The project uses the Scikit-learn handwritten digits dataset.

- Total images: 1797
- Image dimensions: 8×8 pixels
- Input features: 64
- Classes: 10 (digits 0–9)
- Pixel values: 0–16

The data is normalized to the range 0–1 and divided into training, validation and test sets.

## 4. Methodology

The neural network uses the architecture:

**64 → 32 → 16 → 10**

ReLU activation is used in the hidden layers, while Softmax is used in the output layer.

The model performs forward propagation to generate predictions and uses categorical cross-entropy to calculate loss.

Backpropagation calculates gradients using the chain rule. Gradient descent then updates weights and biases to reduce the loss.

Training and validation loss are monitored across 500 epochs.

## 5. Implementation

The network is implemented using Python and NumPy without using high-level deep learning frameworks.

Matplotlib is used for visualizations, while Scikit-learn provides the dataset, data splitting and evaluation metrics.

## 6. Results

| Dataset    | Accuracy |
| Training   | 97.45%   |
| Validation | 94.44%   |
| Test       | 96.30%   |

The model correctly classified 260 out of 270 test images.

The confusion matrix shows that most predictions were correct, with some misclassifications involving visually similar handwritten digits.

## 7. Limitations

- The model uses small 8×8 grayscale images.
- It uses a basic fully connected neural network rather than a convolutional neural network.
- Performance may vary with different handwriting styles and datasets.

## 8. Conclusion and Future Scope

DigitSense successfully demonstrates handwritten digit recognition using a neural network built from scratch.

The project provides practical understanding of neural network architecture, forward propagation, backpropagation and gradient descent.

Future improvements could include testing different architectures, experimenting with hyperparameters and using larger image datasets.