# Alzheimer-s-_diseases_classification_cnn
Developed a CNN-based model using transfer learning to classify Alzheimer’s disease from MRI images. Applied preprocessing, normalization, and data augmentation to improve performance. Demonstrates effective use of deep learning for early diagnosis and medical image classification.
# Alzheimer’s Disease Classification using CNN Transfer Learning

## Description
Developed a deep learning-based system to classify Alzheimer’s disease from MRI brain images using multiple pre-trained CNN models. Leveraged transfer learning with architectures such as EfficientNetB0, MobileNetV2, ResNet50, and VGG16 to improve classification accuracy and performance.

## Motivation
Alzheimer’s is a progressive neurological disorder where early detection is critical. This project aims to assist in early diagnosis using automated deep learning techniques on MRI scans.

## Tech Stack
Python, TensorFlow, Keras, EfficientNetB0, MobileNetV2, ResNet50, VGG16, NumPy, Pandas, Matplotlib

## Features
- Transfer learning using multiple pre-trained models  
- Comparison of EfficientNet, MobileNet, ResNet, and VGG16  
- MRI image preprocessing and normalization  
- GlobalAveragePooling, Dense, and Dropout layers  
- Multi-class classification (4 categories)  

## Model Architecture (Example)
```python
from tensorflow.keras.applications import EfficientNetB0, MobileNetV2, ResNet50, VGG16
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout, Flatten
from tensorflow.keras.models import Model

# Example: EfficientNetB0
base_model = EfficientNetB0(weights='imagenet', include_top=False, input_shape=(224,224,3))

# Freeze layers
for layer in base_model.layers:
    layer.trainable = False

# Custom layers
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dropout(0.5)(x)
x = Dense(128, activation='relu')(x)
output = Dense(4, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=output)
