# Assignment 8 — Handwritten Digit Recognition using ANN

## Objective
A postal service organization wants to automate the recognition of handwritten digits on postal codes. This project builds an Artificial Neural Network (ANN) using TensorFlow/Keras to classify handwritten digits (0–9) from the MNIST dataset.

## Dataset Link
[MNIST in CSV — Kaggle](https://www.kaggle.com/datasets/oddrationale/mnist-in-csv)

The dataset is **not** included in this repository (per assignment instructions). Download `mnist_train.csv` and `mnist_test.csv` from the Kaggle link above and place them in a `data/` folder in the project root before running the notebook.

## Libraries Used
- `pandas` — data loading and exploration
- `numpy` — numerical operations
- `matplotlib` / `seaborn` — visualization (sample digits, accuracy/loss curves, confusion matrix)
- `scikit-learn` — train/test split, confusion matrix, classification report
- `tensorflow` / `keras` — building and training the ANN

## Methodology
1. **Data Understanding** — Loaded the dataset with Pandas, inspected its shape and structure, identified the 784 pixel columns as input features and `label` as the target variable, and visualized a sample digit.
2. **Data Preprocessing** — Checked for missing values, separated features/target, normalized pixel values from `[0, 255]` to `[0, 1]`, split the training data into 80% train / 20% validation, and one-hot encoded the labels.
3. **Model Development** — Built a fully-connected ANN and trained it for 10 epochs, then generated predictions on the held-out test set.
4. **Model Evaluation** — Measured test accuracy, plotted the confusion matrix, generated a classification report, and plotted accuracy/loss vs. epoch curves.
5. **Conclusion** — Summarized findings, the role of hidden layers, an advantage of Deep Learning over traditional ML, and a limitation of ANNs.

## Model Architecture
| Layer | Units | Activation |
|---|---|---|
| Input | 784 (28×28 flattened pixels) | – |
| Hidden Layer 1 | 128 | ReLU |
| Hidden Layer 2 | 64 | ReLU |
| Output Layer | 10 | Softmax |

- **Optimizer:** Adam
- **Loss Function:** Categorical Crossentropy
- **Metric:** Accuracy
- **Epochs:** 10

## Results
- **Test Accuracy: 97.49%** (Test Loss: 0.1161) after 10 epochs.
- The classification report shows consistently high precision, recall, and F1-scores across all 10 digit classes.
- The accuracy vs. epoch graph shows fast convergence within the first 2–3 epochs.
- The loss vs. epoch graph shows a growing gap between training and validation loss after epoch 2–3, indicating mild overfitting.
- The confusion matrix shows minor misclassification, mainly between visually similar digit pairs like **2/8** (16 cases) and **4/9** (15 cases).
  
## Conclusion
This project demonstrates that a simple fully-connected ANN can achieve strong accuracy on the MNIST handwritten digit classification task. Hidden layers allow the network to learn increasingly abstract feature representations from raw pixel data, removing the need for manual feature engineering — a key advantage of Deep Learning over traditional Machine Learning. However, since ANNs treat each pixel independently and ignore spatial structure, they are generally outperformed by Convolutional Neural Networks (CNNs) on image-based tasks — one of the main limitations of this approach.

## How to Run
```bash
pip install pandas numpy matplotlib seaborn scikit-learn tensorflow
# Download mnist_train.csv and mnist_test.csv from Kaggle into a `data/` folder
jupyter notebook Assignment-8.ipynb
```
