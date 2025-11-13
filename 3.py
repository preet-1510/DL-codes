import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

# 1️⃣ Data preprocessing
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

train_data = datasets.MNIST(root='data', train=True, download=True, transform=transform)
test_data = datasets.MNIST(root='data', train=False, download=True, transform=transform)

train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader = DataLoader(test_data, batch_size=64, shuffle=False)

# 2️⃣ Model without regularization
class SimpleMLP(nn.Module):
    def __init__(self):
        super(SimpleMLP, self).__init__()
        self.fc1 = nn.Linear(28*28, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 10)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = x.view(-1, 28*28)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x

# 3️⃣ Model with Dropout regularization
class RegularizedMLP(nn.Module):
    def __init__(self):
        super(RegularizedMLP, self).__init__()
        self.fc1 = nn.Linear(28*28, 256)
        self.dropout1 = nn.Dropout(0.5)  # 50% neurons off
        self.fc2 = nn.Linear(256, 128)
        self.dropout2 = nn.Dropout(0.3)  # 30% neurons off
        self.fc3 = nn.Linear(128, 10)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = x.view(-1, 28*28)
        x = self.relu(self.fc1(x))
        x = self.dropout1(x)
        x = self.relu(self.fc2(x))
        x = self.dropout2(x)
        x = self.fc3(x)
        return x

# 4️⃣ Initialize both models
model_no_reg = SimpleMLP()
model_reg = RegularizedMLP()

# 5️⃣ Common Loss Function
criterion = nn.CrossEntropyLoss()

# 6️⃣ Optimizers (L2 regularization in the second one)
optimizer_no_reg = optim.Adam(model_no_reg.parameters(), lr=0.001)
optimizer_reg = optim.Adam(model_reg.parameters(), lr=0.001, weight_decay=0.001)

# 7️⃣ Training Loop (for both models)
def train_model(model, optimizer, name):
    losses = []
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
        losses.append(avg_loss)
        print(f"{name} → Epoch [{epoch+1}/5], Loss: {avg_loss:.4f}")
    return losses

loss_no_reg = train_model(model_no_reg, optimizer_no_reg, "No Regularization")
loss_reg = train_model(model_reg, optimizer_reg, "With Regularization")

# 8️⃣ Evaluation function
def evaluate(model):
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return 100 * correct / total

acc_no_reg = evaluate(model_no_reg)
acc_reg = evaluate(model_reg)

print(f"\nTest Accuracy without Regularization: {acc_no_reg:.2f}%")
print(f"Test Accuracy with Regularization: {acc_reg:.2f}%")

# 9️⃣ Plot comparison graph
plt.figure(figsize=(8,5))
plt.plot(loss_no_reg, label='Without Regularization', linewidth=2)
plt.plot(loss_reg, label='With Regularization (L2 + Dropout)', linewidth=2)
plt.xlabel('Epoch')
plt.ylabel('Training Loss')
plt.title('Effect of Regularization on Training Loss')
plt.legend()
plt.show()