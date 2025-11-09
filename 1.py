import numpy as np
import matplotlib.pyplot as plt

# Step 1: Prepare data (AND Gate)
X = np.array([[0,0], [0,1], [1,0], [1,1]])
y = np.array([0, 0, 0, 1])

# Step 2: Initialize weights and bias
weights = np.random.rand(2)
bias = np.random.rand(1)
lr = 0.1  # learning rate

# Step 3: Define activation function (Step)
def step_function(x):
    return np.where(x >= 0, 1, 0)

# Step 4: Training loop
for epoch in range(20):
    for i in range(len(X)):
        # Calculate weighted sum
        z = np.dot(X[i], weights) + bias
        y_pred = step_function(z)
        
        # Calculate error
        error = y[i] - y_pred
        
        # Update weights and bias
        weights += lr * error * X[i]
        bias += lr * error
    
    # Print progress
    print(f"Epoch {epoch+1}: Weights={weights}, Bias={bias}")

# Step 5: Testing
for i in range(len(X)):
    z = np.dot(X[i], weights) + bias
    y_pred = step_function(z)
    print(f"Input: {X[i]} | Predicted: {y_pred} | Actual: {y[i]}")

# Step 6: Visualize Decision Boundary
x1 = np.linspace(-0.5, 1.5, 100)
x2 = -(weights[0]*x1 + bias)/weights[1]

# Red points (output 0)
plt.scatter([0,0,1], [0,1,0], color='red', label='Output 0')

# Blue point (output 1)
plt.scatter([1], [1], color='blue', label='Output 1')

# Draw the decision boundary line
plt.plot(x1, x2, color='black', label='Decision Boundary')

plt.xlabel("Input 1")
plt.ylabel("Input 2")
plt.title("AND Gate Decision Boundary")
plt.legend()
plt.show()