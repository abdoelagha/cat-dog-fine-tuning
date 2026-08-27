Cat vs Dog Image Classification using Transfer Learning & Fine-Tuning

📌 Project Overview

This project demonstrates image classification using Transfer Learning and Fine-Tuning with a pretrained deep learning model.

The model is trained to classify images into two classes:

* 🐱 Cats
* 🐶 Dogs

Instead of training a Convolutional Neural Network from scratch, a pretrained MobileNetV2 model trained on ImageNet is used as the base model.

🧠 Approach

The project is divided into two main stages:

1. Transfer Learning

The pretrained MobileNetV2 layers are frozen, and a new classification head is added and trained for the Cat vs Dog classification task.

2. Fine-Tuning

After training the new classification layers, selected layers from the pretrained MobileNetV2 model are unfrozen and trained with a small learning rate to adapt the pretrained features to the new dataset.

🛠️ Technologies

* Python
* TensorFlow
* Keras
* NumPy
* Matplotlib
* MobileNetV2
* Transfer Learning
* Fine-Tuning
* Computer Vision

📂 Dataset

The project uses a small Cats vs Dogs dataset containing two classes:

cats_set/
dogs_set/

The dataset is not included in this repository.

🔄 Training Pipeline

Dataset
   ↓
Image Preprocessing
   ↓
MobileNetV2 Pretrained on ImageNet
   ↓
Freeze Base Model
   ↓
Train Classification Head
   ↓
Unfreeze Selected Layers
   ↓
Fine-Tuning
   ↓
Evaluate Model
   ↓
Predict New Images

🎯 Goal

The main goal of this project is to understand and implement the complete workflow of Transfer Learning and Fine-Tuning for Computer Vision.

👨‍💻 Author

Abdo Agha