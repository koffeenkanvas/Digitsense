# Results and Analysis

## 1. Model Performance

The model was evaluated on training, validation and test datasets.

| Dataset    | Accuracy |
| Training   | 97.45%   |
| Validation | 94.44%   |
| Test       | 96.30%   |

The model achieved 96.30% accuracy on the test dataset, correctly classifying 260 out of 270 images.

## 2. Training and Validation Loss

The training and validation loss both decrease throughout training, indicating that the model is learning effectively.

Training loss remains slightly lower than validation loss, which is expected because the model is updated using training data.

The gap between the two curves remains relatively small, and validation loss does not increase towards the end. This suggests no obvious severe overfitting during the observed training period.

## 3. Confusion Matrix

The confusion matrix shows the actual and predicted digit classifications.

- Most predictions lie along the diagonal, indicating correct classifications.
- The model correctly classified all test examples of digits 2, 3, 5, 6 and 7.
- Some confusion occurred between digits 8 and 1, and between digits 9 and 7.
- Digit 8 had the highest number of misclassifications in this test set.

Overall, the confusion matrix indicates that the model performs well across most digit classes.

## 4. Conclusion

DigitSense achieved 96.30% test accuracy using a neural network implemented with NumPy.

The results show that the model successfully learned patterns from handwritten digit images and generalized reasonably well to unseen test examples.