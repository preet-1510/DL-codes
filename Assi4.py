import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# 1️⃣ Load your dataset
data = pd.read_csv("C:\\Users\\ADMIN\\Downloads\\fashion-mnist_test.csv")

# 2️⃣ Split features (X) and labels (y)
X = data.drop("label", axis=1).values
y = data["label"].values 

# 3️⃣ Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4️⃣ Normalize (important for neural networks)
X_train = X_train / 255.0
X_test = X_test / 255.0

# 5️⃣ Define a function to create the model
def create_model(activation):
    model = models.Sequential([
        layers.Dense(128, activation=activation, input_shape=(784,)),
        layers.Dense(64, activation=activation),
        layers.Dense(1, activation='sigmoid')  # Binary classification
    ])
    model.compile(optimizer='adam',
                  loss='binary_crossentropy',
                  metrics=['accuracy'])
    return model

# 6️⃣ Try different activations
activations = ['sigmoid', 'tanh', 'relu']
histories = {}

for act in activations:
    print(f"\n🔹 Training with {act.upper()} activation")
    model = create_model(act)
    history = model.fit(X_train, y_train, epochs=10, batch_size=32, verbose=0)
    histories[act] = history

# 7️⃣ Plot accuracy comparison
plt.subplot(1, 2, 1)
for act in activations:
    plt.plot(histories[act].history['accuracy'], label=f'{act}')
plt.title("Training Accuracy Comparison")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
for act in activations:
    plt.plot(histories[act].history['loss'], label=f'{act}')
plt.title("Training Loss Comparison")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.show()

# 8️⃣ Final test accuracy
for act in activations:
    model = create_model(act)
    model.fit(X_train, y_train, epochs=10, batch_size=32, verbose=0)
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"{act.upper()} → Test Accuracy: {test_acc*100:.2f}%")
