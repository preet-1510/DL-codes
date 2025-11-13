import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

# 1️⃣ Data
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

train_data = datasets.MNIST(root='data', train=True, download=True, transform=transform)
test_data = datasets.MNIST(root='data', train=False, download=True, transform=transform)

train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader = DataLoader(test_data, batch_size=64, shuffle=False)

# 2️⃣ Reusable MLP class that accepts activation as parameter
class MLP(nn.Module):
    def __init__(self, activation_fn):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(28*28, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 10)
        self.activation = activation_fn
    
    def forward(self, x):
        x = x.view(-1, 28*28)
        x = self.activation(self.fc1(x))
        x = self.activation(self.fc2(x))
        x = self.fc3(x)
        return x

# 3️⃣ Function to train and return loss and accuracy
def train_and_evaluate(activation_name, activation_fn):
    model = MLP(activation_fn)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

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
        print(f"{activation_name} → Epoch [{epoch+1}/5], Loss: {avg_loss:.4f}")

    # Evaluate accuracy
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    accuracy = 100 * correct / total
    print(f"{activation_name} Accuracy: {accuracy:.2f}%\n")

    return losses, accuracy

# 4️⃣ Run experiments
loss_sigmoid, acc_sigmoid = train_and_evaluate("Sigmoid", nn.Sigmoid())
loss_tanh, acc_tanh = train_and_evaluate("Tanh", nn.Tanh())
loss_relu, acc_relu = train_and_evaluate("ReLU", nn.ReLU())

# 5️⃣ Plot results
plt.figure(figsize=(8,5))
plt.plot(loss_sigmoid, label=f"Sigmoid ({acc_sigmoid:.2f}%)")
plt.plot(loss_tanh, label=f"Tanh ({acc_tanh:.2f}%)")
plt.plot(loss_relu, label=f"ReLU ({acc_relu:.2f}%)")
plt.xlabel("Epoch")
plt.ylabel("Training Loss")
plt.title("Activation Function Comparison")
plt.legend()
plt.show()
