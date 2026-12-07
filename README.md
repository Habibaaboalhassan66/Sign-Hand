#  SignHand — Deep Learning for Sign Language Recognition

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Computer Vision](https://img.shields.io/badge/Computer%20Vision-Sign%20Language-blue)
![Deep Learning](https://img.shields.io/badge/Deep%20Learning-CNN%20%7C%20RNN%20%7C%20Transformer-orange)
![Federated Learning](https://img.shields.io/badge/Federated%20Learning-IID%20%7C%20Non--IID-green)
![Research](https://img.shields.io/badge/Research-Feature%20Learning-purple)

## 📌 Project Overview

**SignHand** is a research-oriented deep learning project designed to investigate and compare different feature learning architectures for American Sign Language (ASL) image recognition under Independent and Identically Distributed (IID) and Non-IID data distributions.

The project explores the evolution of feature learning across convolutional neural networks, recurrent neural networks, and vision transformers, examining their ability to extract meaningful visual representations and accurately classify hand gestures.

This work was conducted as part of undergraduate research at the **German University in Cairo (GUC)**, investigating feature learning in the context of federated learning systems.

## 🎯 Project Objectives

- Develop deep learning models for static sign language recognition.
- Investigate different visual feature extraction techniques.
- Compare CNN-based, RNN-based, and Transformer-based architectures.
- Simulate IID and Non-IID client data distributions.
- Investigate the impact of data heterogeneity on classification performance.
- Evaluate model performance using accuracy and confusion matrices.
- Identify suitable architectures for image-based feature learning in distributed environments.

## 📊 Dataset

The project utilizes the **Sign Language MNIST dataset**, a variant of the traditional MNIST dataset designed for American Sign Language recognition.

| Dataset Property | Description |
|---|---|
| Dataset | Sign Language MNIST |
| Training Samples | 27,455 |
| Testing Samples | 7,172 |
| Number of Classes | 24 |
| Image Dimensions | 28 × 28 pixels |
| Image Type | Grayscale |
| Number of Simulated Clients | 5 |
| Data Distribution | IID and Non-IID |
| Task | Multiclass Image Classification |

The dataset represents 24 letters of the American Sign Language alphabet. Letters **J** and **Z** are excluded because they require dynamic hand movements rather than static gestures.

## 🧠 Implemented Architectures

The project investigates multiple deep learning architectures belonging to three major feature learning categories.

### 1. Convolutional Neural Networks (CNNs)

| Architecture | Feature Learning Approach |
|---|---|
| ResNet18 | Residual learning and skip connections |
| MobileNetV2 | Lightweight depthwise separable convolutions and inverted residual blocks |
| ConvNeXt | Modern convolutional architecture inspired by Transformer design principles |

CNN-based models investigate the extraction of spatial features, including hand shapes, finger orientations, edges, and local visual patterns.

### 2. Recurrent Neural Networks (RNNs)

| Architecture | Feature Learning Approach |
|---|---|
| LSTM | Long-term dependencies using gated memory cells |
| GRU | Sequential feature learning using simplified gating mechanisms |

Recurrent architectures were investigated by representing image information as sequences to evaluate their effectiveness in static image classification.

### 3. Transformer-Based Architectures

| Architecture | Feature Learning Approach |
|---|---|
| Vision Transformer (ViT) | Image patch embeddings and global self-attention |
| Swin Transformer | Hierarchical feature learning and shifted-window attention |
| CLIP | Vision-language pretrained visual representations |

Transformer-based architectures investigate attention mechanisms and their ability to capture relationships between different image regions.

## ⚙️ System Methodology

```text
Sign Language MNIST Dataset
             │
             ▼
     Data Preprocessing
             │
             ▼
      Dataset Partitioning
        ┌────┴────┐
        ▼         ▼
       IID      Non-IID
        │         │
        ▼         ▼
   5 Clients   5 Clients
        │         │
        └────┬────┘
             ▼
   Deep Learning Architectures
             │
     ┌───────┼────────┐
     ▼       ▼        ▼
    CNN     RNN   Transformer
     │       │        │
     └───────┼────────┘
             ▼
      Feature Learning
             │
             ▼
    Gesture Classification
             │
             ▼
      Performance Evaluation
```

## 🔄 Data Distribution Strategies

### IID — Independent and Identically Distributed

Under the IID configuration, training samples are distributed among five simulated clients with approximately similar data distributions.

This configuration provides a controlled experimental environment for evaluating model performance under relatively homogeneous data conditions.

### Non-IID — Non-Independent and Identically Distributed

Under the Non-IID configuration, training samples are distributed heterogeneously across clients.

This configuration simulates realistic distributed learning environments where individual clients may possess different class distributions.

The comparison investigates the robustness of different feature learning architectures against data heterogeneity.

## 📈 Performance Evaluation

The implemented architectures were evaluated using:

- Classification accuracy.
- Confusion matrices.
- Training loss.
- Class-level classification performance.
- Comparative performance under IID and Non-IID configurations.

Confusion matrices were generated to analyze correctly classified gestures, misclassification patterns, and the ability of each architecture to distinguish visually similar hand gestures.

## 🔬 Key Research Findings

- CNN-based architectures provide an effective approach for extracting spatial features from static hand gesture images.
- Recurrent architectures, particularly GRU, demonstrated limitations when applied to static image recognition.
- Transformer-based architectures provide an alternative feature learning approach through attention mechanisms.
- Data heterogeneity is an important consideration when evaluating feature learning architectures for distributed systems.
- Model architecture selection should account for the nature of the input data and the feature relationships required for classification.

The experimental findings motivated further investigation of convolutional and Transformer-based architectures for image-based feature learning.

## 🛠️ Technologies and Tools

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning Framework | PyTorch |
| Computer Vision | Torchvision |
| Data Processing | NumPy, Pandas |
| Model Evaluation | Scikit-learn |
| Data Visualization | Matplotlib, Seaborn |
| Development Environment | Jupyter Notebook, Google Colab, Kaggle |
| Research Domain | Computer Vision, Deep Learning, Federated Learning |

## 🚀 Getting Started

### Prerequisites

Install the core dependencies:

```bash
pip install torch torchvision numpy pandas scikit-learn matplotlib seaborn jupyter
```

### Running the Experiments

1. Download the Sign Language MNIST dataset.
2. Open the notebook corresponding to the desired architecture.
3. Configure the dataset paths.
4. Select the IID or Non-IID experimental configuration.
5. Execute the preprocessing and model training cells.
6. Evaluate classification performance.
7. Generate and analyze the confusion matrices.

Additional dependencies may be required for specific Transformer-based architectures.

## 💡 Skills Demonstrated

- Deep Learning Model Development
- Computer Vision and Image Classification
- Feature Extraction and Representation Learning
- Transfer Learning
- Convolutional Neural Networks
- Recurrent Neural Networks
- Vision Transformers
- Distributed Dataset Partitioning
- IID and Non-IID Data Analysis
- Model Training and Evaluation
- Experimental Design
- Data Visualization
- Comparative Research and Technical Analysis

## 🔮 Future Work

- Extend the system to dynamic sign language recognition using video sequences.
- Investigate additional federated aggregation strategies.
- Evaluate robustness under more challenging Non-IID distributions.
- Investigate lightweight architectures for resource-constrained edge devices.
- Analyze model computational efficiency and communication overhead.
- Extend the dataset to include more realistic backgrounds, lighting conditions, and hand orientations.

## 🎓 Academic Context

This project was developed as part of undergraduate research at the **German University in Cairo (GUC)**.

**Research Focus:** The Evolution of Feature Learning in Federated Systems

The project contributes to understanding how different deep learning architectures learn meaningful representations and how their performance varies under heterogeneous data distributions.

## 🙏 Acknowledgments

Special thanks to the academic supervisors and research mentors at the German University in Cairo for their guidance, support, and valuable feedback throughout this research.

---

⭐ If you find this project useful, consider starring the repository.
