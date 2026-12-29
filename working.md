# Working and Concepts

## 1. Libraries

- **NumPy:** Used for numerical operations, arrays, matrix multiplication and mathematical calculations.
- **Matplotlib:** Used for plotting graphs and visualizing images and results.
- **sklearn.datasets:** Provides the prebuilt handwritten digits dataset.
- **sklearn.model_selection:** Provides `train_test_split` to divide the dataset into training, validation and test sets.
- **sklearn.metrics:** Provides tools such as `confusion_matrix` and `ConfusionMatrixDisplay` to evaluate model predictions.

## 2. Dataset Loading and Exploration

We load the handwritten digits dataset using `load_digits()` and store it in `digits`.

- `X = digits.data` contains the flattened image data. Each image has 64 pixel values (8 × 8).
- `y = digits.target` contains the actual digit labels, ranging from 0 to 9.
- Pixel values range from 0 to 16, representing different brightness levels.

We also visualize an example image using Matplotlib to understand the dataset.

### Normalization

We divide X by 16:

\[
X = \frac{X}{16}
\]

This scales pixel values from 0–16 to 0–1, making the input values more manageable for neural network training.

## 3. Training, Validation and Test Split

We divide the dataset into three parts:

- 70% training data
- 15% validation data
- 15% test data

Since `train_test_split` splits data into two parts at a time, we first divide it into 70% training and 30% temporary data. We then split the remaining 30% equally into validation and test sets.

We use:
- `stratify` to maintain approximately the same class distribution in each set.
- `random_state` to make the split reproducible.

## 4. Weight and Bias Initialization

Weights and biases are the trainable parameters of our neural network.

Weights are initialized using `np.random.randn()`, which generates random values from a standard normal distribution.

We scale the weights using square-root factors to control their initial variance and help maintain reasonable activation and gradient scales.

For hidden layers, we use He initialization:

\[
W = randn \times \sqrt{\frac{2}{n_{in}}}
\]

Biases are initialized to zero.

These parameters are updated during training through gradient descent.

## 5. Activation Functions

We use two activation functions:

- **ReLU:** Used in hidden layers. It introduces non-linearity, allowing the network to learn more complex patterns.

\[
ReLU(z)=\max(0,z)
\]

- **Softmax:** Used in the output layer. It converts the output scores into probabilities for the 10 digit classes, with probabilities summing to 1.

## 6. Forward Propagation

Forward propagation passes the input through the network to generate predictions.

For each layer:

\[
Z = A_{\text{previous}}W+b
\]

\[
A = Activation(Z)
\]

Here:
- Z is the weighted sum of inputs and bias.
- A is the activation output.

Our architecture is:

\[
64 \rightarrow 32 \rightarrow 16 \rightarrow 10
\]

The final output, A3, contains the predicted probabilities for each digit.

The function returns intermediate Z and A values along with the final output because they are required during backpropagation.

## 7. One-Hot Encoding

One-hot encoding represents each class using a vector of zeros and ones, where the position corresponding to the actual class is set to 1.

For example, digit 3:

\[
[0,0,0,1,0,0,0,0,0,0]
\]

We use it to represent actual labels in the same 10-class format as the network's output. It is required for the simplified output-layer gradient calculation during backpropagation.

## 8. Loss Calculation

We use categorical cross-entropy loss to measure how well the network's predicted probabilities match the actual labels.

For one example:

\[
L=-\log(p_{\text{correct}})
\]

The loss is averaged across all examples.

A low probability assigned to the correct class results in a high loss, while a high probability results in a low loss.

Loss provides the objective that the network tries to minimize during training and is used in calculating gradients.

## 9. Backpropagation

Backpropagation works backwards through the network using the chain rule to calculate gradients of the loss with respect to each weight and bias.

Gradients indicate how sensitive the loss is to changes in each parameter.

For our network, the output-layer gradient is:

\[
dZ_3=A_3-Y
\]

The weight and bias gradients are calculated as:

\[
dW=\frac{A_{\text{previous}}^T dZ}{m}
\]

\[
db=\frac{\sum dZ}{m}
\]

The process continues backwards through the hidden layers, applying the ReLU derivative where required.

These gradients are passed to the parameter update function.

## 10. Parameter Updates

We use gradient descent to update weights and biases using the calculated gradients.

\[
W=W-\alpha dW
\]

\[
b=b-\alpha db
\]

Here, alpha represents the learning rate, which controls the size of each update.

## 11. Training Loop

The main training loop repeats the following process for a fixed number of epochs:

1. Forward propagation to generate predictions.
2. Calculate training loss.
3. Calculate validation loss.
4. Backpropagation using training data to calculate gradients.
5. Update weights and biases using gradient descent.

Only training data is used for parameter updates. Validation data is used to monitor the model's performance during training.

An epoch represents one complete pass through the training dataset.

We plot training and validation loss to observe the training progress.

## 12. Accuracy Evaluation

Accuracy measures the percentage of correctly classified images.

\[
Accuracy=\frac{\text{Correct Predictions}}{\text{Total Predictions}}\times100
\]

We calculate accuracy on the training, validation and test datasets.

The test dataset is used for final evaluation after training.

## 13. Confusion Matrix

A confusion matrix shows how the model classifies each actual digit.

- Rows represent actual labels.
- Columns represent predicted labels.
- Diagonal values represent correct predictions.
- Off-diagonal values represent incorrect predictions.

For example, the value at row 8 and column 3 represents the number of actual digit 8 images that were predicted as digit 3.

It helps us identify which digits the model confuses with each other.