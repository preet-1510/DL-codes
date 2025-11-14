import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt

# 1. Load dataset (MNIST)
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# Normalize and flatten
x_train = x_train.reshape(-1, 784) / 255.0
x_test = x_test.reshape(-1, 784) / 255.0

# 2. Define a function to create a model with a given activation
def create_model(activation):
    model = models.Sequential([
        layers.Dense(128, activation=activation, input_shape=(784,)),
        layers.Dense(64, activation=activation),
        layers.Dense(10, activation='softmax')
    ])
    model.compile(optimizer='sgd',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    return model

# 3. Train models with different activations
activations = ['sigmoid', 'tanh', 'relu']
histories = {}

for act in activations:
    print(f"\n🔹 Training with {act.upper()} activation")
    model = create_model(act)
    history = model.fit(x_train, y_train, epochs=5, batch_size=128, verbose=0)
    histories[act] = history

# 4. Plot Accuracy and Loss for each activation


# Accuracy Plot
plt.subplot(1, 2, 1)
for act in activations:
    plt.plot(histories[act].history['accuracy'], label=f'{act}')
plt.title("Training Accuracy Comparison")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)

# Loss Plot
plt.subplot(1, 2, 2)
for act in activations:
    plt.plot(histories[act].history['loss'], label=f'{act}')
plt.title("Training Loss Comparison")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.show()

# # 5. Evaluate final test accuracy
# for act in activations:
#     model = create_model(act)
#     model.fit(x_train, y_train, epochs=5, batch_size=128, verbose=0)
#     test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
#     print(f"{act.upper()} → Test Accuracy: {test_acc*100:.2f}%")
