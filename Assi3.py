import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

# 1️⃣ Load your custom dataset (update path as needed)
data = pd.read_csv("C:\\Users\\ADMIN\\Downloads\\fashion-mnist_test.csv")

# 2️⃣ Separate features (X) and labels (y)
X = data.drop("label", axis=1).values / 255.0   # normalize pixel values
y = data["label"].values

# 3️⃣ Split data into train/test
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# 4️⃣ Build models using Sequential([...])
baseline = models.Sequential([
    layers.Input(shape=(784,)),
    layers.Dense(128, activation='relu'),
    layers.Dense(10, activation='softmax')
])

l2_model = models.Sequential([
    layers.Input(shape=(784,)),
    layers.Dense(128, activation='relu', kernel_regularizer=regularizers.l2(0.001)),
    layers.Dense(10, activation='softmax')
])

dropout_model = models.Sequential([
    layers.Input(shape=(784,)),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(10, activation='softmax')
])

# 5️⃣ Compile all models
for model in [baseline, l2_model, dropout_model]:
    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

# 6️⃣ Train each model
print("\n🔹 Training Baseline Model...")
h1 = baseline.fit(x_train, y_train, epochs=5, batch_size=128, verbose=1)

print("\n🔹 Training L2 Regularized Model...")
h2 = l2_model.fit(x_train, y_train, epochs=5, batch_size=128, verbose=1)

print("\n🔹 Training Dropout Model...")
h3 = dropout_model.fit(x_train, y_train, epochs=5, batch_size=128, verbose=1)

# 7️⃣ Evaluate models on test data
print(f"\n✅ Baseline Accuracy: {baseline.evaluate(x_test, y_test, verbose=0)[1]:.4f}")
print(f"✅ L2 Accuracy: {l2_model.evaluate(x_test, y_test, verbose=0)[1]:.4f}")
print(f"✅ Dropout Accuracy: {dropout_model.evaluate(x_test, y_test, verbose=0)[1]:.4f}")

# 8️⃣ Plot training curves
plt.figure(figsize=(10,4))

# Loss
plt.subplot(1,2,1)
plt.plot(h1.history['loss'], label='Baseline')
plt.plot(h2.history['loss'], label='L2')
plt.plot(h3.history['loss'], label='Dropout')
plt.title("Training Loss")
plt.xlabel("Epochs"); plt.ylabel("Loss")
plt.legend(); plt.grid(True)

# Accuracy
plt.subplot(1,2,2)
plt.plot(h1.history['accuracy'], label='Baseline')
plt.plot(h2.history['accuracy'], label='L2')
plt.plot(h3.history['accuracy'], label='Dropout')
plt.title("Training Accuracy")
plt.xlabel("Epochs"); plt.ylabel("Accuracy")
plt.legend(); plt.grid(True)

# plt.tight_layout()
plt.show()
