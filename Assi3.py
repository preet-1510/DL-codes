import tensorflow as tf 
from tensorflow.keras import layers, models, regularizers 
import matplotlib.pyplot as plt 
 
# 1. Load dataset 
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data() 

x_train = x_train.reshape(-1, 784).astype("float32") / 255.0 
x_test  = x_test.reshape(-1, 784).astype("float32") / 255.0 
 
# 2. Function to build models 
def make_model(use_l2=False, use_dropout=False): 
    reg = regularizers.l2(0.001) if use_l2 else None 
    model = models.Sequential() 
    model.add(layers.Dense(128, activation='relu', input_shape=(784,), kernel_regularizer=reg)) 
    if use_dropout: 
        model.add(layers.Dropout(0.5))  # 50% dropout 
    model.add(layers.Dense(10, activation='softmax')) 
    model.compile(optimizer='adam', 
                  loss='sparse_categorical_crossentropy', 
                  metrics=['accuracy']) 
    return model 
 
# 3. Create models 
baseline = make_model()                   # No regularization 
l2_model = make_model(use_l2=True)        # With L2 
dropout_model = make_model(use_dropout=True)  # With Dropout 
 
# 4. Train models 
hist_baseline = baseline.fit(x_train, y_train, epochs=5, batch_size=128,validation_split=0.1, verbose=0)

hist_l2 = l2_model.fit(x_train, y_train, epochs=5, batch_size=128, validation_split=0.1, verbose=0)

hist_dropout = dropout_model.fit(x_train, y_train, epochs=5, batch_size=128, validation_split=0.1, verbose=0) 

# 5. Compare test accuracy 
print("Baseline Accuracy:", baseline.evaluate(x_test, y_test, verbose=0)[1]) 
print("L2 Accuracy:", l2_model.evaluate(x_test, y_test, verbose=0)[1]) 
print("Dropout Accuracy:", dropout_model.evaluate(x_test, y_test, verbose=0)[1]) 

# 6. Plot loss curves 
# plt.plot(hist_baseline.history['loss'], label="Baseline Train") 
plt.plot(hist_baseline.history['val_loss'], label="Baseline Val") 
plt.plot(hist_l2.history['val_loss'], label="L2 Val") 
plt.plot(hist_dropout.history['val_loss'], label="Dropout Val") 
plt.xlabel("Epochs") 
plt.ylabel("Loss") 
plt.title("Validation Loss Comparison") 
plt.legend() 
plt.show() 
# 7. Plot accuracy curves 
plt.plot(hist_baseline.history['val_accuracy'], label="Baseline Val Acc") 
plt.plot(hist_l2.history['val_accuracy'], label="L2 Val Acc") 
plt.plot(hist_dropout.history['val_accuracy'], label="Dropout Val Acc") 
plt.xlabel("Epochs") 
plt.ylabel("Accuracy") 
plt.title("Validation Accuracy Comparison") 
plt.legend() 
plt.show() 