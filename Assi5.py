import tensorflow as tf
from tensorflow.keras import layers,models
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split

data = pd.read_csv("C:\\Users\\ADMIN\\Downloads\\fashion-mnist_test.csv")

X = data.drop("label", axis=1).values / 255.0   # normalize pixel values
y = data["label"].values

x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

x_train_cnn = x_train.reshape(-1, 28, 28, 1)
x_test_cnn = x_test.reshape(-1, 28, 28, 1)

mlp = models.Sequential([
    layers.Dense(128, activation='relu', input_shape=(784,)),
    layers.Dense(64, activation='relu'),
    layers.Dense(10, activation='softmax')
])
mlp.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

# 6️⃣ CNN model
cnn = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)),
    layers.MaxPooling2D((2,2)),
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D((2,2)),
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(10, activation='softmax')
])
cnn.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

# 7️⃣ Train MLP
print("\n🔹 Training MLP...")
mlp.fit(x_train, y_train, epochs=5, batch_size=128, verbose=1, validation_split=0.1)

# 8️⃣ Train CNN
print("\n🔹 Training CNN...")
cnn.fit(x_train_cnn, y_train, epochs=5, batch_size=128, verbose=1, validation_split=0.1)

# 9️⃣ Evaluate both models
mlp_acc = mlp.evaluate(x_test, y_test, verbose=0)[1]
cnn_acc = cnn.evaluate(x_test_cnn, y_test, verbose=0)[1]

print(f"\n✅ MLP Test Accuracy: {mlp_acc*100:.2f}%")
print(f"✅ CNN Test Accuracy: {cnn_acc*100:.2f}%")

# 🔟 Visual comparison
plt.bar(['MLP', 'CNN'], [mlp_acc, cnn_acc], color=['orange', 'skyblue'])
plt.title("MLP VS CNN Accuracy Comparison")
plt.ylabel("Accuracy")
plt.show()
