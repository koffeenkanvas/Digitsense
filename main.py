import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

digits = load_digits()

X = digits.data
y = digits.target

print("Shape of X:", X.shape)
print("Shape of y:", y.shape)

print("First image:", X[0])
print("First label:", y[0])

plt.imshow(digits.images[0], cmap="gray")
plt.title(f"Label: {y[0]}")
plt.colorbar()
plt.show()

X = X / 16.0 #so that x range between 0 n 1

print("Minimum value:", X.min())
print("Maximum value:", X.max())

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.30,
    random_state=42,
    stratify=y #to preserve class dist., like no of 1s or 7s and all are equally distributed 
)# train test splits int otwo, so first into 70 30 used x_temp forr that, 

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("Training set:", X_train.shape, y_train.shape)
print("Validation set:", X_val.shape, y_val.shape)
print("Testing set:", X_test.shape, y_test.shape)

#dividing neurons in layer, 32,16,10. 32 will take 64 input features 
# He initialization: suitable weight scale for ReLU layers.
np.random.seed(42)
W1 = np.random.randn(64, 32) * np.sqrt(2 / 64)# np.sqrt to scale.
b1 = np.zeros((1, 32))

W2 = np.random.randn(32, 16) * np.sqrt(2 / 32)
b2 = np.zeros((1, 16))

W3 = np.random.randn(16, 10) * np.sqrt(1 / 16)
b3 = np.zeros((1, 10))

print("W1:", W1.shape)
print("b1:", b1.shape)

print("W2:", W2.shape)
print("b2:", b2.shape)

print("W3:", W3.shape)
print("b3:", b3.shape)

# ReLU activation function
def relu(Z):
    return np.maximum(0, Z)


# Softmax activation function
def softmax(Z):
    Z = Z - np.max(Z, axis=1, keepdims=True)
    exp_Z = np.exp(Z)
    return exp_Z / np.sum(exp_Z, axis=1, keepdims=True)

def forward_propagation(X):

    # Layer 1
    Z1 = X @ W1 + b1
    A1 = relu(Z1)

    # Layer 2
    Z2 = A1 @ W2 + b2
    A2 = relu(Z2)

    # Output layer
    Z3 = A2 @ W3 + b3
    A3 = softmax(Z3)

    return Z1, A1, Z2, A2, Z3, A3

_, _, _, _, _, predictions = forward_propagation(X_train)

print("Predictions shape:", predictions.shape)
print("First prediction:", predictions[0])
print("Predicted digit:", np.argmax(predictions[0]))
print("Actual digit:", y_train[0])
print("Sum of probabilities:", np.sum(predictions[0]))

def one_hot_encode(y, num_classes=10): #One-hot encoding turns categorical values into separate binary (0 or 1) columns
    Y = np.zeros((y.shape[0], num_classes))
    Y[np.arange(y.shape[0]), y] = 1 #np.arange returns 1d evenly spaced array, so here it  will create 0 to 9 array n assign 1 where y has value
    return Y
Y_train = one_hot_encode(y_train)
Y_val = one_hot_encode(y_val)


def compute_loss(y_true, predictions):

    m = y_true.shape[0]

    correct_probs = predictions[np.arange(m), y_true] #to find out actual label/ value

    correct_probs = np.clip(correct_probs, 1e-12, 1.0) #to deal with log 0 case

    loss = -np.mean(np.log(correct_probs))

    return loss

_, _, _, _, _, predictions = forward_propagation(X_train) # _,_,_, for function with multiple return, u can go a,b,c to but u dont need em so just discard

loss = compute_loss(y_train, predictions)

print("Initial training loss:", loss)

def backward_propagation(X, Y, Z1, A1, Z2, A2, A3):

    m = X.shape[0]

    # Output layer
    # Softmax + cross-entropy gives this simplified output gradient
    dZ3 = A3 - Y
    dW3 = (A2.T @ dZ3) / m
    db3 = np.sum(dZ3, axis=0, keepdims=True) / m

    # Hidden layer 2
    dA2 = dZ3 @ W3.T
    dZ2 = dA2 * (Z2 > 0)
    dW2 = (A1.T @ dZ2) / m
    db2 = np.sum(dZ2, axis=0, keepdims=True) / m

    # Hidden layer 1
    dA1 = dZ2 @ W2.T
    dZ1 = dA1 * (Z1 > 0)
    dW1 = (X.T @ dZ1) / m
    db1 = np.sum(dZ1, axis=0, keepdims=True) / m

    return dW1,db1,dW2,db2,dW3,db3

def update_parameters(dW1, db1, dW2, db2, dW3, db3, learning_rate):

    global W1, b1, W2, b2, W3, b3

    W1 -= learning_rate * dW1
    b1 -= learning_rate * db1

    W2 -= learning_rate * dW2
    b2 -= learning_rate * db2

    W3 -= learning_rate * dW3
    b3 -= learning_rate * db3
    return W1,b1,W2,b2,W3,b3


learning_rate = 0.1
epochs = 500

train_losses = []
val_losses = []

for epoch in range(epochs):

    # 1. Forward propagation
    Z1, A1, Z2, A2, Z3, A3 = forward_propagation(X_train)

    # 2. Calculate training loss
    train_loss = compute_loss(y_train, A3)

    # 3. Calculate validation loss
    _, _, _, _, _, val_predictions = forward_propagation(X_val)
    val_loss = compute_loss(y_val, val_predictions)

    train_losses.append(train_loss)
    val_losses.append(val_loss)

    # 4. Backpropagation
    dW1, db1, dW2, db2, dW3, db3 = backward_propagation(
        X_train, Y_train, Z1, A1, Z2, A2, A3
    )

    # 5. Update parameters
    update_parameters(
        dW1, db1, dW2, db2, dW3, db3, learning_rate
    )



    if epoch % 50 == 0:
        print(
            f"Epoch {epoch}: "
            f"Train Loss = {train_loss:.4f}, "
            f"Validation Loss = {val_loss:.4f}"

        )
plt.plot(train_losses, label="Training Loss")
plt.plot(val_losses, label="Validation Loss")

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("DigitSense - Training Progress")

plt.legend()
plt.show()

def calculate_accuracy(X, y):

    _, _, _, _, _, predictions = forward_propagation(X)

    predicted_labels = np.argmax(predictions, axis=1) #np.argmax returns the index of largest value in an array

    accuracy = np.mean(predicted_labels == y)

    return accuracy * 100

train_accuracy = calculate_accuracy(X_train, y_train)
val_accuracy = calculate_accuracy(X_val, y_val)
test_accuracy = calculate_accuracy(X_test, y_test)

print(f"Training Accuracy: {train_accuracy:.2f}%")
print(f"Validation Accuracy: {val_accuracy:.2f}%")
print(f"Test Accuracy: {test_accuracy:.2f}%")

_, _, _, _, _, test_predictions = forward_propagation(X_test)

predicted_labels = np.argmax(test_predictions, axis=1)

cm = confusion_matrix(y_test, predicted_labels)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=np.arange(10)
)

display.plot(cmap="Blues")
plt.title("DigitSense - Confusion Matrix")
plt.show()