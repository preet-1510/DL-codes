import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

# 1️⃣ Data preprocessing (with simple augmentation)
transform_train = transforms.Compose([
    transforms.RandomRotation(10),        # random rotation up to 10 degrees
    transforms.RandomHorizontalFlip(),    # random horizontal flip
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

train_data = datasets.MNIST(root='data', train=True, download=True, transform=transform_train)
test_data = datasets.MNIST(root='data', train=False, download=True, transform=transform_test)

train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader = DataLoader(test_data, batch_size=64, shuffle=False)

# 2️⃣ Define CNN Model
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)  # input=1 channel, output=16, kernel=3x3
        self.pool = nn.MaxPool2d(2, 2)               # reduce image size by 2x
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1) # 16->32 filters
        self.fc1 = nn.Linear(32 * 7 * 7, 128)        # flatten to 128 neurons
        self.fc2 = nn.Linear(128, 10)                # output 10 digits
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))  # Conv1 + ReLU + Pool
        x = self.pool(self.relu(self.conv2(x)))  # Conv2 + ReLU + Pool
        x = x.view(-1, 32 * 7 * 7)               # flatten for FC layers
        x = self.relu(self.fc1(x))               # FC1 + ReLU
        x = self.fc2(x)                          # output layer
        return x

model = SimpleCNN()

# 3️⃣ Loss and Optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 4️⃣ Training Loop
train_losses = []
for epoch in range(5):
    running_loss = 0.0
    for images, labels in train_loader:
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    avg_loss = running_loss / len(train_loader)
    train_losses.append(avg_loss)
    print(f"Epoch [{epoch+1}/5], Loss: {avg_loss:.4f}")

# 5️⃣ Evaluation
correct, total = 0, 0
with torch.no_grad():
    for images, labels in test_loader:
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

print(f"Test Accuracy (CNN): {100 * correct / total:.2f}%")

# 6️⃣ Visualize training loss
plt.plot(train_losses, label='Training Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('CNN Training Loss')
plt.legend()
plt.show()
