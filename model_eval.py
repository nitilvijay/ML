from datasets import load_dataset
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
# for building and training neural networks
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.activations import linear, relu, sigmoid

ds = load_dataset("ylecun/mnist")

#convert the 2d images to 1d arrays
def convert_images_to_1d(data, num_samples):
    X = np.zeros((num_samples, 784), dtype=np.float32)
    Y = np.zeros((num_samples,1), dtype=np.int64)

    for i in range(num_samples):
        X[i] = np.array(ds[data][i]['image']).ravel()
        Y[i] = ds[data][i]['label']

    return X, Y

X, Y = convert_images_to_1d("train", 60000)
X_cv, Y_cv = convert_images_to_1d("test", 10000)

#Normalize the data
X = X / 255.0

# Using Softmax activation function for multi-class classification

#Now different models of different architecture is going to be evaluted based on the mse
# These are the model architectures to be evaluated
# Model 1: [64]
# Model 2: [64, 64]
# Model 3: [64, 64, 64]

# Model 4: [128]
# Model 5: [128, 64]
# Model 6: [128, 64, 32]
# Model 7: [25, 15]
#Stored in a list, then evaluated one by one
#The activation is sigmoid, but of effiency reasons, we are using relu for hidden layers and linear for output layer
# and later use the softmax function during compilation

models = []
models.append(Sequential([tf.keras.Input(shape=(784,)), Dense(64, activation=relu), Dense(10, activation=linear)]))
models.append(Sequential([tf.keras.Input(shape=(784,)), Dense(64, activation=relu), Dense(64, activation=relu), Dense(10, activation=linear)]))
models.append(Sequential([tf.keras.Input(shape=(784,)), Dense(64, activation=relu), Dense(64, activation=relu), Dense(64, activation=relu), Dense(10, activation=linear)]))
models.append(Sequential([tf.keras.Input(shape=(784,)), Dense(128, activation=relu), Dense(10, activation=linear)]))
models.append(Sequential([tf.keras.Input(shape=(784,)), Dense(128, activation=relu), Dense(64, activation=relu), Dense(10, activation=linear)]))
models.append(Sequential([tf.keras.Input(shape=(784,)), Dense(128, activation=relu), Dense(64, activation=relu), Dense(32, activation=relu), Dense(10, activation=linear)]))
models.append(Sequential([tf.keras.Input(shape=(784,)), Dense(25, activation=relu), Dense(15, activation=relu), Dense(10, activation=linear)]))

train_mse_list = []
cv_mse = []

for model in models:

    #Compile, set the loss
    model.compile(optimizer='adam', loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=['accuracy'])

    print("training model")

    # Train the model
    model.fit(X, Y, epochs=5)

    print("Done")

    #Record the Training Errors
    yhat = model.predict(X)
    yhat = np.argmax(yhat, axis=1)
    train_mse = mean_squared_error(Y, yhat)
    train_mse_list.append(train_mse)

    #Record the CV Errors
    yhat = model.predict(X_cv)
    yhat = np.argmax(yhat, axis=1)
    test_mse = mean_squared_error(Y_cv, yhat)
    cv_mse.append(test_mse)

#Print Results
for i in range(7):
    print(f"Model {i+1}: Train MSE = {train_mse_list[i]}, CV MSE = {cv_mse[i]}")