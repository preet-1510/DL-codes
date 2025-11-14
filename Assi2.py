import tensorflow as tf 
from tensorflow.keras import layers, models 
import matplotlib.pyplot as plt 
 
# 1. Load MNIST dataset 
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data() 
 
# Normalize and flatten images 
x_train = x_train.reshape(-1, 28*28).astype("float32") / 255.0 
x_test  = x_test.reshape(-1, 28*28).astype("float32") / 255.0 
 
# 2. Define simple MLP model 
model = models.Sequential([ 
    layers.Dense(128, activation='relu', input_shape=(784,)), 
    layers.Dense(10, activation='softmax') 
]) 
 
# 3. Compile model 
model.compile(optimizer='sgd', 
              loss='sparse_categorical_crossentropy', 
              metrics=['accuracy']) 
 
# 4. Train model 
history = model.fit(x_train, y_train,  
                    epochs=5, batch_size=64,  
                    validation_split=0.1, verbose=1) 
 
# 5. Evaluate on test set 
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0) 
print(f"   Test Accuracy: {test_acc*100:.2f}%") 
 
# 6. Plot Loss & Accuracy Curves 
plt.figure(figsize=(12,5)) 
# Loss curve 
plt.subplot(1,2,1) 
plt.plot(history.history['loss'], label='Train Loss') 
plt.plot(history.history['val_loss'], label='Validation Loss') 
plt.xlabel("Epochs") 
plt.ylabel("Loss") 
plt.title("Loss Curve") 
plt.legend() 
# Accuracy curve 
plt.subplot(1,2,2) 
plt.plot(history.history['accuracy'], label='Train Accuracy') 
plt.plot(history.history['val_accuracy'], label='Validation Accuracy') 
plt.xlabel("Epochs") 
plt.ylabel("Accuracy") 
plt.title("Accuracy Curve") 
plt.legend() 
plt.show()