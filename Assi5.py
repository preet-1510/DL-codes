import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt

# 1. Load dataset
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# 2. Normalize and reshape
x_train = x_train.reshape(-1, 28, 28, 1).astype("float32") / 255.0
x_test = x_test.reshape(-1, 28, 28, 1).astype("float32") / 255.0

# 3. Build MLP model
mlp = models.Sequential([
    layers.Flatten(input_shape=(28, 28, 1)),
    layers.Dense(128, activation='relu'),
    layers.Dense(10, activation='softmax')
])
mlp.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

# 4. Build CNN model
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

# 5. Train both models
print("\n🔹 Training MLP...")
mlp.fit(x_train, y_train, epochs=3, batch_size=128, verbose=0)

print("\n🔹 Training CNN...")
cnn.fit(x_train, y_train, epochs=3, batch_size=128, verbose=0)

# 6. Evaluate
mlp_acc = mlp.evaluate(x_test, y_test, verbose=0)[1]
cnn_acc = cnn.evaluate(x_test, y_test, verbose=0)[1]

print(f"\n✅ MLP Test Accuracy: {mlp_acc*100:.2f}%")
print(f"✅ CNN Test Accuracy: {cnn_acc*100:.2f}%")

# 7. Compare visually
plt.bar(['MLP', 'CNN'], [mlp_acc, cnn_acc], color=['orange', 'skyblue'])
plt.title("Model Accuracy Comparison")
plt.ylabel("Accuracy")
plt.show()
