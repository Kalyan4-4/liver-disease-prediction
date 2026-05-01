# Importing Libraries
import pandas as pd
import numpy as np
import pickle
import warnings
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from imblearn.combine import SMOTETomek
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score

warnings.simplefilter(action='ignore', category=FutureWarning)
pd.set_option('display.max_columns', None)

# Load and preprocess the dataset
dataset = pd.read_csv("Dataset/Liver_data.csv")
dataset['Albumin_and_Globulin_Ratio'] = dataset['Albumin_and_Globulin_Ratio'].fillna(dataset['Albumin_and_Globulin_Ratio'].median())
dataset['Gender'] = np.where(dataset['Gender'] == 'Male', 1, 0)
dataset.drop(columns=['Direct_Bilirubin'], inplace=True)

# Features and Labels
X = dataset.iloc[:, :-1].values.astype(np.float32)
y = dataset.iloc[:, -1].values
y = np.where(y == 2, 0, 1)  # Convert to binary classification if needed

# Resample with SMOTETomek
smote = SMOTETomek(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X, y)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_resampled, y_resampled, test_size=0.3, random_state=33)

# Convert to tensors
X_train_tensor = torch.tensor(X_train).unsqueeze(1)  # Add channel dimension
X_test_tensor = torch.tensor(X_test).unsqueeze(1)
y_train_tensor = torch.tensor(y_train).long()
y_test_tensor = torch.tensor(y_test).long()

train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
test_dataset = TensorDataset(X_test_tensor, y_test_tensor)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# Define CNN + ResNet Block
class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(channels)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(channels)

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += identity
        return self.relu(out)

class CNNResNetModel(nn.Module):
    def __init__(self, input_features, num_classes):
        super(CNNResNetModel, self).__init__()
        self.initial = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm1d(16),
            nn.ReLU()
        )
        self.resblock = ResidualBlock(16)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(16, num_classes)

    def forward(self, x):
        x = self.initial(x)
        x = self.resblock(x)
        x = self.pool(x).squeeze(-1)
        return self.fc(x)

# Instantiate model, loss, and optimizer
model = CNNResNetModel(input_features=X.shape[1], num_classes=2)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Training loop
for epoch in range(20):
    model.train()
    for batch_X, batch_y in train_loader:
        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    print(f"Epoch {epoch+1}/20 - Loss: {loss.item():.4f}")

# Evaluation
model.eval()
with torch.no_grad():
    y_pred = []
    for batch_X, _ in test_loader:
        outputs = model(batch_X)
        _, predicted = torch.max(outputs, 1)
        y_pred.extend(predicted.numpy())

acc = accuracy_score(y_test, y_pred)
print(f"Test Accuracy: {acc:.4f}")

# Save model
torch.save(model.state_dict(), "cnn_resnet_liver_model.pth")
print("Model saved as 'cnn_resnet_liver_model.pth'")
