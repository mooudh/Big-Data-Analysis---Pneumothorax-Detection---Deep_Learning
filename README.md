# Pneumothorax Detection in Chest X-Ray Images

A comprehensive deep learning and machine learning project for detecting and segmenting pneumothorax in chest X-ray DICOM images using multiple approaches including classification, clustering, and semantic segmentation.

## 📋 Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Features](#features)
- [Methodology](#methodology)
- [Technologies Used](#technologies-used)
- [Installation](#installation)
- [Usage](#usage)
- [Results](#results)
- [Project Components](#project-components)
- [Future Work](#future-work)

## 🎯 Overview

This project implements a multi-faceted approach to pneumothorax detection in medical imaging, utilizing:
- **Feature extraction** using pre-trained deep learning models (ResNet50)
- **Classification** using traditional ML algorithms (Random Forest, XGBoost, Logistic Regression)
- **Unsupervised learning** via K-Means clustering
- **Semantic segmentation** using U-Net architecture

The project processes DICOM (Digital Imaging and Communications in Medicine) files from chest X-ray images to identify the presence and location of pneumothorax.

## 📊 Dataset

The dataset comes from **The Society for Imaging Informatics in Medicine (SIIM) and the American College of Radiology (ACR) Pneumothorax Imaging Challenge**.

- **Total Images**: 11,582 (in full dataset)
- **Project Subset**: 800 DICOM images
- **Pneumothorax Cases**: 3,286 (28.4% of full dataset)
- **Annotation Format**: Run-Length Encoding (RLE) for masks
- **Image Format**: DICOM (.dcm files)
- **Image Dimensions**: Variable (typically 1024×1024 pixels)

### Data Files Required

- `train-rle.csv`: Contains ImageId and EncodedPixels (RLE format)
- `dicom_files/`: Directory containing all DICOM image files

## 📁 Project Structure

```
.
├── pneumothorax_big_data.ipynb  # Main Jupyter notebook
├── train-rle.csv                # Dataset annotations (RLE format)
├── dicom_files/                 # Directory containing DICOM images
├── requirements.txt             # Python package dependencies
└── README.md                    # This file
```

## ✨ Features

### 1. **Data Processing & Extraction**
- DICOM metadata extraction (patient age, sex, image dimensions, pixel spacing)
- RLE (Run-Length Encoding) mask decoding
- Data merging and cleaning
- Pneumothorax area calculation

### 2. **Exploratory Data Analysis (EDA)**
- Distribution analysis (pneumothorax vs. healthy)
- Mask segmentation statistics
- Pixel count distribution
- Visualizations with mask overlays

### 3. **Feature Extraction**
- Pre-trained ResNet50 for deep feature extraction
- 2048-dimensional feature vectors per image
- Image preprocessing and normalization

### 4. **Classification Models**
- **Random Forest**: 80.63% accuracy
- **XGBoost**: 78.75% accuracy
- **Logistic Regression**: 75.62% accuracy

### 5. **Clustering Analysis**
- K-Means clustering (5 clusters)
- Cluster composition analysis
- Representative image visualization per cluster

### 6. **Semantic Segmentation**
- U-Net architecture implementation
- Binary segmentation (pneumothorax regions)
- PyTorch-based training pipeline
- Data augmentation using Albumentations

## 🔬 Methodology

### Part 1: Classification with Deep Features

1. **Feature Extraction**:
   - Load pre-trained ResNet50 (ImageNet weights)
   - Extract 2048-dimensional embeddings from each DICOM image
   - Preprocess images: resize to 224×224, convert grayscale to RGB

2. **Model Training**:
   - Combine embeddings with patient metadata (age, sex)
   - Train Random Forest and XGBoost classifiers
   - Evaluate using accuracy, precision, recall, F1-score

3. **Results**:
   - Random Forest achieved better balanced performance
   - Both models show high recall for healthy cases but lower recall for pneumothorax cases

### Part 2: Clustering & Classification

1. **Unsupervised Clustering**:
   - Extract features using ResNet50
   - Normalize features
   - Apply K-Means clustering (5 clusters)
   - Analyze cluster composition (healthy vs. pneumothorax)

2. **Cluster-based Classification**:
   - Create binary labels based on cluster membership
   - Train Logistic Regression classifier
   - Evaluate classification performance

### Part 3: Semantic Segmentation (U-Net)

1. **Data Preparation**:
   - Decode RLE masks to binary segmentation masks
   - Resize images and masks to 256×256
   - Apply data augmentation (horizontal/vertical flips)

2. **U-Net Architecture**:
   - Encoder-decoder structure with skip connections
   - Double convolution blocks with batch normalization
   - Sigmoid output for binary segmentation

3. **Training**:
   - Binary Cross-Entropy loss
   - Adam optimizer (learning rate: 1e-4)
   - Batch size: 8
   - 10 epochs

## 🛠 Technologies Used

### Python Libraries

- **Deep Learning**: 
  - TensorFlow/Keras (ResNet50)
  - PyTorch (U-Net implementation)

- **Medical Imaging**:
  - `pydicom`: DICOM file reading and processing

- **Machine Learning**:
  - `scikit-learn`: Random Forest, XGBoost, Logistic Regression, K-Means, train_test_split
  - `xgboost`: Gradient boosting classifier

- **Data Processing**:
  - `pandas`: Data manipulation and analysis
  - `numpy`: Numerical operations

- **Image Processing**:
  - `opencv-cv2`: Image resizing and manipulation
  - `albumentations`: Data augmentation
  - `scikit-image`: Contour detection for visualization

- **Visualization**:
  - `matplotlib`: Plotting and visualization
  - `seaborn`: Statistical visualizations

- **Utilities**:
  - `tqdm`: Progress bars
  - `glob`: File path operations

## 📦 Installation

### Prerequisites

- Python 3.7+
- Jupyter Notebook or JupyterLab
- Google Colab (recommended for GPU access) or local environment with CUDA support

### Setup

  ```bash
   pip install -r requirements.txt
   ```
   
   Or install individually if needed:
   ```bash
   pip install pydicom pandas numpy matplotlib seaborn scikit-learn tensorflow torch torchvision xgboost opencv-python albumentations scikit-image tqdm jupyter
   ```

3. **For Google Colab users**:
   - Mount Google Drive
   - Update the project directory path in Cell 4:
     ```python
     project_dir = "/content/drive/MyDrive/PneumothoraxProject"
     ```

4. **Prepare your data**:
   - Ensure `train-rle.csv` is in the project directory
   - Place all DICOM files in `dicom_files/` directory
   - Verify file structure matches the notebook expectations

## 🚀 Usage

### Running the Notebook

1. **Open the Jupyter Notebook**:
   ```bash
   jupyter notebook pneumothorax_big_data.ipynb
   ```

2. **Execute cells sequentially**:
   - The notebook is organized into three main parts
   - Execute cells in order to maintain data consistency
   - Note: Some cells may take several minutes to execute (especially feature extraction)

3. **Part 1 - Classification**:
   - Run cells 0-51 for classification analysis
   - Results include model comparison tables

4. **Part 2 - Clustering**:
   - Run cells 52-75 for clustering and logistic regression
   - Visualize cluster distributions and representative images

5. **Part 3 - Segmentation**:
   - Run cells 76-89 for U-Net segmentation
   - Train the model and visualize predictions

### Key Functions

#### DICOM Processing
```python
# Read DICOM file
dicom_image = dcmread("dicom_files/image_id.dcm")

# Extract pixel array
pixel_array = dicom_image.pixel_array

# Extract metadata
age = dicom_image.PatientAge
sex = dicom_image.PatientSex
```

#### RLE Decoding
```python
def rle2mask(rle, width, height):
    # Converts RLE string to binary mask
    # Returns numpy array of shape (height, width)
```

#### Feature Extraction
```python
embedding = extract_resnet_embedding(dicom_path)
# Returns 2048-dimensional feature vector
```

#### Visualization
```python
visualize_dicom_with_mask(image_id, df)
# Displays original image with pneumothorax mask overlay
```

## 📈 Results

### Classification Performance

| Model | Accuracy | Precision (Healthy) | Recall (Healthy) | F1-Score (Healthy) |
|-------|----------|-------------------|-----------------|-------------------|
| **Random Forest** | **80.63%** | 0.81 | 0.99 | 0.89 |
| **XGBoost** | 78.75% | 0.82 | 0.94 | 0.87 |
| **Logistic Regression** | 75.62% | 0.62 | 0.98 | 0.76 |

### Key Observations

1. **Random Forest** shows the best overall performance with balanced metrics
2. **XGBoost** has high precision but lower recall for pneumothorax cases
3. All models tend to have higher recall for healthy cases (class imbalance issue)

### Clustering Results

- **5 clusters** identified from 800 images
- **Cluster distribution**:
  - Cluster 0: 100 images
  - Cluster 1: 282 images
  - Cluster 2: 319 images (largest)
  - Cluster 3: 94 images
  - Cluster 4: 6 images (smallest)

### Segmentation Results

- **U-Net model** trained for 10 epochs
- Binary segmentation masks generated
- Model capable of pixel-level pneumothorax detection

## 📚 Project Components

### 1. Data Extraction & Processing (`Cells 0-17`)

- DICOM file loading and metadata extraction
- RLE mask processing
- Dataframe creation and merging
- Duplicate removal and data cleaning

### 2. Exploratory Data Analysis (`Cells 18-34`)

- Pneumothorax distribution analysis
- Mask segmentation statistics
- Image visualization with mask overlays
- RLE pixel count analysis

### 3. Deep Feature Extraction (`Cells 35-41`)

- ResNet50 model loading
- Feature vector extraction (2048-dim)
- Embedding dataframe creation
- Feature normalization

### 4. Classification - Part 1 (`Cells 42-51`)

- Random Forest classifier training
- XGBoost classifier training
- Model comparison and evaluation
- Performance metrics calculation

### 5. Clustering - Part 2 (`Cells 52-75`)

- K-Means clustering implementation
- Cluster visualization
- Cluster composition analysis
- Logistic Regression on cluster-based labels

### 6. Segmentation - Part 3 (`Cells 76-89`)

- U-Net architecture definition
- Custom PyTorch Dataset class
- Training and validation loops
- Prediction visualization

## 🔍 Key Insights

1. **Class Imbalance**: The dataset shows significant class imbalance (healthy vs. pneumothorax), affecting model recall for minority class

2. **Feature Quality**: ResNet50 features are effective for both classification and clustering tasks

3. **Clustering Patterns**: K-Means successfully identifies distinct image groups, though clusters don't perfectly align with pneumothorax labels

4. **Segmentation Challenge**: Pixel-level segmentation requires more training epochs and potentially more sophisticated architectures

## 🔮 Future Work

### Model Improvements

- **Address Class Imbalance**:
  - Implement SMOTE or other oversampling techniques
  - Use class weights in loss functions
  - Experiment with focal loss

- **Architecture Exploration**:
  - Try other pre-trained models (VGG16, InceptionV3, EfficientNet)
  - Implement attention mechanisms in U-Net
  - Explore transformer-based architectures

- **Hyperparameter Tuning**:
  - Grid search or Bayesian optimization
  - Learning rate scheduling
  - Early stopping strategies

### Data Enhancements

- **Data Augmentation**:
  - Rotation, scaling, elastic deformations
  - Intensity variations
  - Contrast enhancement

- **Multi-scale Analysis**:
  - Process images at multiple resolutions
  - Ensemble predictions across scales

### Evaluation Metrics

- **Segmentation Metrics**:
  - Dice coefficient
  - IoU (Intersection over Union)
  - Pixel accuracy

- **Clinical Metrics**:
  - Sensitivity and specificity
  - ROC-AUC curves
  - Confusion matrix analysis

### Advanced Techniques

- **Transfer Learning**:
  - Fine-tune ResNet50 on medical images
  - Domain adaptation techniques

- **Ensemble Methods**:
  - Combine multiple model predictions
  - Stack different architectures

- **Explainability**:
  - Grad-CAM visualization
  - Attention map analysis
  - Feature importance visualization

## 📝 Notes

- The notebook was originally designed for Google Colab environment
- GPU support is recommended for training U-Net model
- Feature extraction for 800 images may take 15-30 minutes
- Ensure sufficient RAM (8GB+) for processing large batches

## 🤝 Acknowledgments

- **Dataset**: SIIM-ACR Pneumothorax Segmentation Challenge
- **SIIM**: Society for Imaging Informatics in Medicine
- **ACR**: American College of Radiology

## 📄 License

This project is for educational and research purposes. Please refer to the original dataset license from SIIM-ACR for data usage terms.

---
