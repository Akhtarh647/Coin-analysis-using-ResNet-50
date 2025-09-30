
import os
import zipfile
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
from torchvision.models import ResNet50_Weights
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, accuracy_score
from PIL import Image
from glob import glob
import numpy as np

# ------------------------------
# Paths
# ------------------------------
zip_file = "/content/coin.zip"   # adjust if needed
extract_path = "coin_dataset"

# Extract ZIP if not already done
if not os.path.exists(extract_path):
    print("Extracting dataset...")
    with zipfile.ZipFile(zip_file, 'r') as zip_ref:
        zip_ref.extractall(extract_path)
    print("Done extraction.")

csv_file = os.path.join(extract_path, "coins_count_values.csv")
img_dir = os.path.join(extract_path, "coins_images")

# ------------------------------
# Load CSV and images
# ------------------------------
coin_data = pd.read_csv(csv_file)

all_imgs = glob(os.path.join(img_dir, "**", "*.jpg"), recursive=True)
all_labels = [os.path.basename(os.path.dirname(p)) for p in all_imgs]

classes = sorted(list(set(all_labels)))
class_to_idx = {cls: i for i, cls in enumerate(classes)}
labels_idx = [class_to_idx[l] for l in all_labels]

# ------------------------------
# Stratified split
# ------------------------------
train_imgs, temp_imgs, train_labels, temp_labels = train_test_split(
    all_imgs, labels_idx, test_size=0.3, stratify=labels_idx, random_state=42
)
val_imgs, test_imgs, val_labels, test_labels = train_test_split(
    temp_imgs, temp_labels, test_size=0.5, stratify=temp_labels, random_state=42
)

# ------------------------------
# Dataset class
# ------------------------------
class CoinDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        label = self.labels[idx]
        return img, label

# ------------------------------
# Transforms
# ------------------------------
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomRotation(30),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.RandomAffine(0, translate=(0.1, 0.1), scale=(0.8,1.2)),
    transforms.ToTensor(),
])

val_test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

train_dataset = CoinDataset(train_imgs, train_labels, transform=train_transform)
val_dataset = CoinDataset(val_imgs, val_labels, transform=val_test_transform)
test_dataset = CoinDataset(test_imgs, test_labels, transform=val_test_transform)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# ------------------------------
# ResNet50 Transfer Learning
# ------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
resnet = models.resnet50(weights=ResNet50_Weights.DEFAULT)

num_classes = len(classes)
resnet.fc = nn.Linear(resnet.fc.in_features, num_classes)
resnet = resnet.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(resnet.parameters(), lr=1e-4)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3)

# ------------------------------
# Training loop
# ------------------------------
num_epochs = 30
best_val_acc = 0.0
patience, patience_counter = 5, 0

for epoch in range(num_epochs):
    resnet.train()
    running_loss = 0.0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = resnet(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

    resnet.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = resnet(images)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    val_acc = 100 * correct / total
    scheduler.step(val_acc)

    print(f"Epoch {epoch+1}/{num_epochs} "
          f"Train Loss: {running_loss/len(train_loader):.4f} "
          f"Val Acc: {val_acc:.2f}%")

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        patience_counter = 0
        torch.save(resnet.state_dict(), "resnet50_coin_best.pth")
    else:
        patience_counter += 1
        if patience_counter >= patience:
            print("Early stopping triggered.")
            break

# ------------------------------
# Evaluate on Test Set
# ------------------------------
resnet.load_state_dict(torch.load("resnet50_coin_best.pth"))
resnet.eval()
y_true, y_pred = [], []

with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = resnet(images)
        _, predicted = outputs.max(1)
        y_true.extend(labels.cpu().numpy())
        y_pred.extend(predicted.cpu().numpy())

accuracy = accuracy_score(y_true, y_pred) * 100
print(f"Test Accuracy: {accuracy:.2f}%")

cm = confusion_matrix(y_true, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
disp.plot(cmap=plt.cm.Blues, xticks_rotation=45)
plt.title("Confusion Matrix")
plt.show()

# Save the trained PyTorch model weights
torch.save(resnet.state_dict(), "coins_model.pth")
print("Model weights saved to coins_model.pth")

import pickle
import os

# Save the class names using pickle
class_names_save_path = "coin_names.pkl"
with open(class_names_save_path, 'wb') as f:
    pickle.dump(classes, f) # Corrected variable name to 'classes'
print(f"Class names saved to {class_names_save_path}")