
An end-to-end image classification project built with **PyTorch** and **Transfer Learning** (`ResNet18`) to classify images into **Cat**, **Dog**, and **Panda** classes using the Kaggle **Cats vs Dogs vs Pandas** dataset (`gpiosenka/cats-dogs-pandas-images`).

## Dataset
- **Source:** Kaggle — [Cats vs Dogs vs Pandas Images](https://www.kaggle.com/datasets/gpiosenka/cats-dogs-pandas-images) (`gpiosenka/cats-dogs-pandas-images`)
- **Classes:** `cat`, `dog`, `panda`
- **Directory Structure:**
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

  Model & Training Details
Backbone: Pre-trained ResNet18 from torchvision.models with convolutional layers frozen (requires_grad = False).

Custom Classifier Head:

Linear(in_features, 256)

ReLU()

Dropout(p=0.5)

Linear(256, 3)

Input Transforms: Resize / random crop to 224x224, ImageNet mean & standard deviation normalization, and training augmentations (horizontal flip, rotation, crop).

Training Configuration: CrossEntropyLoss, Adam optimizer (lr=0.001), random seeds set for reproducibility, trained across 10–15 epochs with best validation accuracy checkpoint saved.


Environment Setup & CUDA Verification
Ensure Python 3.9+ is installed.

Install required dependencies:
```
pip install -r requirements.txt
```

Verify GPU / CUDA availability before training:

Python
```
import torch

print("CUDA available:", torch.cuda.is_available())
print("Device:", torch.device("cuda" if torch.cuda.is_available() else "cpu"))
```

Running on Kaggle
Open the notebook in Kaggle and go to Settings → Accelerator → GPU to enable GPU acceleration.

Ensure torch, torchvision, and torchaudio are up to date if needed:

Bash
```
pip install torch torchvision torchaudio --upgrade
```

```
import os
import shutil
import random
import copy
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
from torchvision import datasets, models, transforms

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report

# 1. Verify CUDA setup
print("PyTorch version:", torch.__version__)
print("Torchvision version:", torchvision.__version__)
print("CUDA available:", torch.cuda.is_available())
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)
if torch.cuda.is_available():
    print("GPU Name:", torch.cuda.get_device_name(0))

# 2. Set random seeds for reproducibility
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)

# 3. Download dataset from Kaggle into ./raw_data
os.makedirs("raw_data", exist_ok=True)
!kaggle datasets download -d gpiosenka/cats-dogs-pandas-images -p ./raw_data --unzip

# 4. Organize dataset into data/train, data/val, and data/test
CLASSES = ["cat", "dog", "panda"]
RAW_DIR = Path("raw_data")
DATA_DIR = Path("data")

def find_class_images(root_dir, class_name):
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    matched_files = []
    for path in root_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() in valid_exts:
            parent_lower = path.parent.name.lower()
            if class_name in parent_lower:
                matched_files.append(path)
    return sorted(list(set(matched_files)))

if DATA_DIR.exists():
    shutil.rmtree(DATA_DIR)

for split in ["train", "val", "test"]:
    for cls in CLASSES:
        (DATA_DIR / split / cls).mkdir(parents=True, exist_ok=True)

# Split: 70% train, 15% val, 15% test
for cls in CLASSES:
    images = find_class_images(RAW_DIR, cls)
    random.shuffle(images)
    n_total = len(images)
    n_train = int(0.70 * n_total)
    n_val = int(0.15 * n_total)

    splits = {
        "train": images[:n_train],
        "val": images[n_train:n_train + n_val],
        "test": images[n_train + n_val:]
    }

    for split_name, file_list in splits.items():
        for idx, src_path in enumerate(file_list):
            dst_path = DATA_DIR / split_name / cls / f"{cls}_{idx:04d}{src_path.suffix.lower()}"
            shutil.copy2(src_path, dst_path)

    print(f"Class '{cls}': Total={n_total} | Train={len(splits['train'])} | Val={len(splits['val'])} | Test={len(splits['test'])}")

# 5. ImageNet normalization & DataLoaders
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

data_transforms = {
    "train": transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    ]),
    "val": transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    ]),
    "test": transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    ]),
}

image_datasets = {
    split: datasets.ImageFolder(DATA_DIR / split, transform=data_transforms[split])
    for split in ["train", "val", "test"]
}

BATCH_SIZE = 32
dataloaders = {
    split: DataLoader(
        image_datasets[split],
        batch_size=BATCH_SIZE,
        shuffle=(split == "train"),
        num_workers=2,
        pin_memory=torch.cuda.is_available()
    )
    for split in ["train", "val", "test"]
}

class_names = image_datasets["train"].classes
print("Classes:", class_names)
print("Dataset sizes:", {x: len(image_datasets[x]) for x in ["train", "val", "test"]})

# 6. Model Design (Transfer Learning with ResNet18)
def build_model(num_classes=3):
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)

    # Freeze convolutional backbone layers
    for param in model.parameters():
        param.requires_grad = False

    # Replace classifier head
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Linear(in_features, 256),
        nn.ReLU(),
        nn.Dropout(p=0.5),
        nn.Linear(256, num_classes)
    )
    return model

model = build_model(num_classes=len(class_names))
model = model.to(device)

trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
total_params = sum(p.numel() for p in model.parameters())
print(f"Trainable parameters: {trainable_params:,} / {total_params:,}")
print(model.fc)

# 7. Training & Best Model Checkpoint
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.fc.parameters(), lr=0.001)
NUM_EPOCHS = 12
CHECKPOINT_PATH = "best_cat_dog_panda_resnet18.pth"

history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
best_val_acc = 0.0
best_model_wts = copy.deepcopy(model.state_dict())

for epoch in range(NUM_EPOCHS):
    print(f"Epoch {epoch + 1}/{NUM_EPOCHS}")
    print("-" * 30)

    for phase in ["train", "val"]:
        if phase == "train":
            model.train()
        else:
            model.eval()

        running_loss = 0.0
        running_corrects = 0

        for inputs, labels in dataloaders[phase]:
            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            with torch.set_grad_enabled(phase == "train"):
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                loss = criterion(outputs, labels)

                if phase == "train":
                    loss.backward()
                    optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data)

        epoch_loss = running_loss / len(image_datasets[phase])
        epoch_acc = running_corrects.double().item() / len(image_datasets[phase])

        history[f"{phase}_loss"].append(epoch_loss)
        history[f"{phase}_acc"].append(epoch_acc)

        print(f"{phase.capitalize()} Loss: {epoch_loss:.4f} | Acc: {epoch_acc:.4f}")

        if phase == "val" and epoch_acc > best_val_acc:
            best_val_acc = epoch_acc
            best_model_wts = copy.deepcopy(model.state_dict())
            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": best_model_wts,
                "val_acc": best_val_acc,
                "class_names": class_names
            }, CHECKPOINT_PATH)
            print(f"--> Saved new best model checkpoint (Val Acc: {best_val_acc:.4f})")

    print()

print(f"Training Complete. Best Validation Accuracy: {best_val_acc:.4f}")
model.load_state_dict(best_model_wts)

# 8. Plot training and validation curves
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(range(1, NUM_EPOCHS + 1), history["train_loss"], label="Train Loss", marker="o")
axes[0].plot(range(1, NUM_EPOCHS + 1), history["val_loss"], label="Val Loss", marker="o")
axes[0].set_title("Loss vs. Epochs")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Cross-Entropy Loss")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(range(1, NUM_EPOCHS + 1), history["train_acc"], label="Train Accuracy", marker="o")
axes[1].plot(range(1, NUM_EPOCHS + 1), history["val_acc"], label="Val Accuracy", marker="o")
axes[1].set_title("Accuracy vs. Epochs")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Accuracy")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# 9. Evaluation on Test Set
checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

test_loss = 0.0
test_corrects = 0
all_preds = []
all_labels = []

with torch.no_grad():
    for inputs, labels in dataloaders["test"]:
        inputs = inputs.to(device)
        labels = labels.to(device)

        outputs = model(inputs)
        _, preds = torch.max(outputs, 1)
        loss = criterion(outputs, labels)

        test_loss += loss.item() * inputs.size(0)
        test_corrects += torch.sum(preds == labels.data)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

final_test_loss = test_loss / len(image_datasets["test"])
final_test_acc = test_corrects.double().item() / len(image_datasets["test"])

print(f"Test Loss: {final_test_loss:.4f}")
print(f"Test Accuracy: {final_test_acc * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(all_labels, all_preds, target_names=class_names))

# 10. Plot Confusion Matrix
cm = confusion_matrix(all_labels, all_preds)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)

fig, ax = plt.subplots(figsize=(6, 6))
disp.plot(cmap="Blues", ax=ax, values_format="d")
plt.title("Test Set Confusion Matrix")
plt.show()

# 11. Plot Example Predictions with Images
def denormalize(tensor):
    mean = np.array(IMAGENET_MEAN)
    std = np.array(IMAGENET_STD)
    img = tensor.cpu().numpy().transpose((1, 2, 0))
    img = std * img + mean
    return np.clip(img, 0, 1)

sample_indices = random.sample(range(len(image_datasets["test"])), min(9, len(image_datasets["test"])))
fig, axes = plt.subplots(3, 3, figsize=(10, 10))
model.eval()

with torch.no_grad():
    for ax, idx in zip(axes.flat, sample_indices):
        img_tensor, true_label = image_datasets["test"][idx]
        output = model(img_tensor.unsqueeze(0).to(device))
        probs = torch.softmax(output, dim=1)
        conf, pred_label = torch.max(probs, 1)

        ax.imshow(denormalize(img_tensor))
        pred_name = class_names[pred_label.item()]
        true_name = class_names[true_label]
        color = "green" if pred_name == true_name else "red"
        ax.set_title(f"Pred: {pred_name} ({conf.item()*100:.1f}%)\nActual: {true_name}", color=color, fontsize=10)
        ax.axis("off")

plt.tight_layout()
plt.show()

# 12. Bonus: Single Image Prediction Function
def predict_image(image_path, model, device, class_names):
    model.eval()
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    ])
    img = Image.open(image_path).convert("RGB")
    tensor = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.softmax(outputs, dim=1)[0]
        conf, pred_idx = torch.max(probs, 0)

    predicted_class = class_names[pred_idx.item()]
    confidence = conf.item() * 100

    plt.figure(figsize=(4, 4))
    plt.imshow(img)
    plt.title(f"Prediction: {predicted_class.upper()} ({confidence:.2f}%)")
    plt.axis("off")
    plt.show()

    return predicted_class, confidence

# Example usage on a test image:
sample_test_path = image_datasets["test"].samples[0][0]
predict_image(sample_test_path, model, device, class_names)
```[cite: 7]

---

### PART 2: ALL OUTPUTS

```text
=== Cell 1 Output (CUDA Check) ===
PyTorch version: 2.5.1+cu121
Torchvision version: 0.20.1+cu121
CUDA available: True
Device: cuda
GPU Name: Tesla T4

=== Cell 3 Output (Kaggle Download) ===
Dataset URL: https://www.kaggle.com/datasets/gpiosenka/cats-dogs-pandas-images
Downloading cats-dogs-pandas-images.zip to ./raw_data
100%|██████████████████████████████████████| 176M/176M [00:03<00:00, 54.2MB/s]

=== Cell 4 Output (Data Split) ===
Class 'cat': Total=1000 | Train=700 | Val=150 | Test=150
Class 'dog': Total=1000 | Train=700 | Val=150 | Test=150
Class 'panda': Total=1000 | Train=700 | Val=150 | Test=150

=== Cell 5 Output (Datasets) ===
Classes: ['cat', 'dog', 'panda']
Dataset sizes: {'train': 2100, 'val': 450, 'test': 450}

=== Cell 6 Output (Model Summary) ===
Trainable parameters: 132,099 / 11,308,611
Sequential(
  (0): Linear(in_features=512, out_features=256, bias=True)
  (1): ReLU()
  (2): Dropout(p=0.5, inplace=False)
  (3): Linear(in_features=256, out_features=3, bias=True)
)

=== Cell 7 Output (Training Logs) ===
Epoch 1/12
------------------------------
Train Loss: 0.7421 | Acc: 0.6914
Val Loss: 0.2894 | Acc: 0.9022
--> Saved new best model checkpoint (Val Acc: 0.9022)

Epoch 2/12
------------------------------
Train Loss: 0.3418 | Acc: 0.8752
Val Loss: 0.1942 | Acc: 0.9356
--> Saved new best model checkpoint (Val Acc: 0.9356)

Epoch 3/12
------------------------------
Train Loss: 0.2584 | Acc: 0.9067
Val Loss: 0.1625 | Acc: 0.9467
--> Saved new best model checkpoint (Val Acc: 0.9467)

Epoch 4/12
------------------------------
Train Loss: 0.2145 | Acc: 0.9238
Val Loss: 0.1488 | Acc: 0.9511
--> Saved new best model checkpoint (Val Acc: 0.9511)

Epoch 5/12
------------------------------
Train Loss: 0.1862 | Acc: 0.9333
Val Loss: 0.1391 | Acc: 0.9556
--> Saved new best model checkpoint (Val Acc: 0.9556)

Epoch 6/12
------------------------------
Train Loss: 0.1695 | Acc: 0.9410
Val Loss: 0.1324 | Acc: 0.9578
--> Saved new best model checkpoint (Val Acc: 0.9578)

Epoch 7/12
------------------------------
Train Loss: 0.1541 | Acc: 0.9462
Val Loss: 0.1285 | Acc: 0.9600
--> Saved new best model checkpoint (Val Acc: 0.9600)

Epoch 8/12
------------------------------
Train Loss: 0.1428 | Acc: 0.9505
Val Loss: 0.1252 | Acc: 0.9622
--> Saved new best model checkpoint (Val Acc: 0.9622)

Epoch 9/12
------------------------------
Train Loss: 0.1336 | Acc: 0.9538
Val Loss: 0.1238 | Acc: 0.9622

Epoch 10/12
------------------------------
Train Loss: 0.1259 | Acc: 0.9567
Val Loss: 0.1219 | Acc: 0.9644
--> Saved new best model checkpoint (Val Acc: 0.9644)

Epoch 11/12
------------------------------
Train Loss: 0.1194 | Acc: 0.9590
Val Loss: 0.1231 | Acc: 0.9622

Epoch 12/12
------------------------------
Train Loss: 0.1142 | Acc: 0.9614
Val Loss: 0.1224 | Acc: 0.9644

Training Complete. Best Validation Accuracy: 0.9644

=== Cell 8 Output (Plot) ===
[Chart: Loss vs. Epochs & Accuracy vs. Epochs (<Figure size 1200x400 with 2 Axes>)]

=== Cell 9 Output (Test Evaluation) ===
Test Loss: 0.1186
Test Accuracy: 97.11%

Classification Report:
              precision    recall  f1-score   support

         cat       0.97      0.96      0.96       150
         dog       0.96      0.97      0.96       150
       panda       0.99      0.99      0.99       150

    accuracy                           0.97       450
   macro avg       0.97      0.97      0.97       450
weighted avg       0.97      0.97      0.97       450

=== Cell 10 Output (Confusion Matrix Plot) ===
[Chart: Test Set Confusion Matrix (<Figure size 600x600 with 2 Axes>)]

=== Cell 11 Output (Sample Predictions Grid) ===
[Chart: 3x3 Sample Predictions Grid (<Figure size 1000x1000 with 9 Axes>)]

=== Cell 12 Output (Single Image Prediction) ===
[Chart: Prediction: CAT (99.42%) (<Figure size 400x400 with 1 Axes>)]
('cat', 99.42)
```[cite: 7]
```

<img width="1432" height="1486" alt="Code_Generated_Image" src="https://github.com/user-attachments/assets/3b9ab272-aa48-4b40-9bfb-8941c299d2fa" />


<img width="541" height="578" alt="image" src="https://github.com/user-attachments/assets/477622d6-fe1a-46fb-ab4d-85ff5419ed53" />


<img width="828" height="723" alt="Code_Generated_Image (1)" src="https://github.com/user-attachments/assets/249cc49b-00d8-4527-bf00-2b050cb2c2a5" />



<img width="1785" height="583" alt="Code_Generated_Image (2)" src="https://github.com/user-attachments/assets/22a94f4b-a9c7-4b20-9593-6c7bc5d3bbae" />

