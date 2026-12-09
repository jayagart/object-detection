# Cat vs Dog vs Panda Classification using Transfer Learning (PyTorch)

This repository implements an end-to-end **PyTorch transfer learning** pipeline to classify images into three categories: **Cat**, **Dog**, and **Panda** using the Kaggle dataset [`gpiosenka/cats-dogs-pandas-images`](https://www.kaggle.com/datasets/gpiosenka/cats-dogs-pandas-images).

---

## Repository Structure

```text
.
├── notebooks/
│   └── cat_dog_panda_transfer_learning.ipynb
├── requirements.txt
└── README.md
```

* **`notebooks/cat_dog_panda_transfer_learning.ipynb`**: Complete notebook containing environment/CUDA checks, Kaggle dataset download and splitting, data augmentations, transfer learning model training (`ResNet18`), evaluation metrics, confusion matrix, and sample prediction visualizations.
* **`requirements.txt`**: Python dependencies required to run the project.
* **`README.md`**: Documentation covering setup instructions, dataset details, CUDA verification, and Kaggle usage.

---

## 1. Environment Setup (Local)

Ensure **Python 3.9+** is installed on your system, then install the required dependencies:

```bash
pip install -r requirements.txt
```

If you are using an NVIDIA GPU locally, make sure compatible **NVIDIA drivers** and the **CUDA Toolkit** are installed, and install the matching CUDA-enabled PyTorch build from the [official PyTorch installation guide](https://pytorch.org/get-started/locally/).

---

## 2. CUDA / GPU Verification

Before training, verify that PyTorch detects your GPU:

```python
import torch

print("CUDA available:", torch.cuda.is_available())
print("Device:", torch.device("cuda" if torch.cuda.is_available() else "cpu"))
```

If `CUDA available` returns `True`, training and inference will automatically run on your GPU.

---

## 3. Dataset Setup & Kaggle Usage

* **Dataset:** [Cats, Dogs & Pandas Images (`gpiosenka/cats-dogs-pandas-images`)](https://www.kaggle.com/datasets/gpiosenka/cats-dogs-pandas-images)

### Option A: Running Directly on Kaggle
1. Create or open a notebook on [Kaggle](https://www.kaggle.com/).
2. Enable GPU acceleration via **Settings → Accelerator → GPU**.
3. Add the `gpiosenka/cats-dogs-pandas-images` dataset to your notebook session (or configure your Kaggle API key) and run all cells in `notebooks/cat_dog_panda_transfer_learning.ipynb`.

### Option B: Downloading via Kaggle CLI (Local / Colab)
1. Place your `kaggle.json` API credentials in `~/.kaggle/kaggle.json` (`chmod 600 ~/.kaggle/kaggle.json`).
2. Download and unzip the dataset:
   ```bash
   kaggle datasets download -d gpiosenka/cats-dogs-pandas-images -p ./raw_data --unzip
   ```
3. The notebook automatically organizes the images into:
   ```text
   data/
     train/
       cat/
       dog/
       panda/
     val/
       cat/
       dog/
       panda/
     test/
       cat/
       dog/
       panda/
   ```

---

## 4. Model & Training Summary

* **Preprocessing & Augmentation:** Images are resized to `224x224` and normalized using ImageNet mean (`[0.485, 0.456, 0.406]`) and standard deviation (`[0.229, 0.224, 0.225]`). Training images include random resized cropping, horizontal flipping, and rotation.
* **Backbone:** Pre-trained `ResNet18` (`torchvision.models`) with all convolutional layers frozen.
* **Custom Classifier Head:**
  * `Linear(in_features, 256)`
  * `ReLU`
  * `Dropout(p=0.5)`
  * `Linear(256, 3)` (`cat`, `dog`, `panda`)
* **Training Configuration:** Fixed random seeds (`42`), `CrossEntropyLoss`, `Adam` optimizer (`lr=0.001`), trained for 12 epochs while saving the best checkpoint based on validation accuracy.
* **Evaluation:** Reports test loss, test accuracy, a classification report, a test confusion matrix, and a grid of sample predictions.