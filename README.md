# Handwritten Digit Classification (MNIST)

## Overview

This project implements a complete deep learning pipeline for handwritten digit classification using the MNIST dataset. It explores and compares two architectures: a Multilayer Perceptron (MLP) and a Convolutional Neural Network (CNN), followed by systematic hyperparameter tuning using grid search.

## Objectives

* Build baseline models (MLP and CNN)
* Apply proper data preprocessing
* Perform hyperparameter optimization
* Compare model performance
* Select and train the best model

## Dataset

* Source: MNIST (via TensorFlow/Keras)
* Training samples: 60,000
* Test samples: 10,000
* Image size: 28x28 grayscale

## Technologies

* Python
* TensorFlow / Keras
* NumPy
* Pandas
* Matplotlib

## Project Structure

* `data/`: raw and processed data
* `src/`: source code (models, training, preprocessing, tuning)
* `notebooks/`: exploratory analysis
* `outputs/`: trained models and metrics

## Models

### MLP

* Dense layers with ReLU activation
* Dropout for regularization
* Accuracy: ~97%

### CNN

* Convolution + Pooling layers
* Better spatial feature extraction
* Accuracy: ~98.5%–99%

## Hyperparameter Tuning

### MLP Grid Search

| Neurons | Dropout | Accuracy |
| ------- | ------- | -------- |
| 128     | 0.2     | 97.39%   |

### CNN Grid Search

| Filters | Dropout | Accuracy |
| ------- | ------- | -------- |
| 64      | 0.25    | 98.71%   |

## Final Model

* Architecture: CNN
* Filters: 64
* Dropout: 0.25
* Test Accuracy: **98.57%**

## How to Run

```bash
python src/training/train.py
python src/tuning/grid_search.py
python src/training/final_model.py
```

## Key Learnings

* Importance of data preprocessing
* Impact of architecture choice (MLP vs CNN)
* Hyperparameter tuning improves performance
* CNNs outperform MLPs in image tasks

## Future Improvements

* Use data augmentation
* Apply cross-validation
* Test advanced architectures (ResNet, etc.)
/