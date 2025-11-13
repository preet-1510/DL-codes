import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# 1️⃣ Data Loading and Transformation
transform = transforms.Compose([
    transforms.ToTensor(),         # convert image to tensor
    transforms.Normalize((0.5,), (0.5,))  # normalize between -1 and 1
])

train_data = datasets.MNIST(root='data', train=True, download=True, transform=transform)
test_data = datasets.MNIST(root='data', train=False, download=True, transform=transform)

train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader = DataLoader(test_data, batch_size=64, shuffle=False)

# 2️⃣ Define Model Architecture
class MLP(nn.Module):
    def __init__(self):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(28*28, 128)  # input → hidden1
        self.fc2 = nn.Linear(128, 64)     # hidden1 → hidden2
        self.fc3 = nn.Linear(64, 10)      # hidden2 → output
        self.relu = nn.ReLU()

    def forward(self, x):
        x = x.view(-1, 28*28)      # flatten image
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x

model = MLP()

# 3️⃣ Define Loss and Optimizer
criterion = nn.CrossEntropyLoss()     # for classification
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 4️⃣ Training Loop
for epoch in range(5):  # 5 epochs
    for images, labels in train_loader:
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()          # compute gradients
        optimizer.step()         # update weights

    print(f"Epoch [{epoch+1}/5], Loss: {loss.item():.4f}")

# 5️⃣ Testing
correct = 0
total = 0
with torch.no_grad():  # no gradients needed for testing
    for images, labels in test_loader:
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

print(f"Test Accuracy: {100 * correct / total:.2f}%")