import tensorflow as tf
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model

model = tf.keras.models.load_model('digit_recognition_model.keras')

image = Image.open('two_img.png').convert('L')  # Convert to grayscale
image = image.resize((28, 28))  # Resize to 28x28 pixels


#Convert the image to a numpy array and normalize

image_array = np.array(image).ravel() / 255.0 #normalize
image_array = image_array.reshape(1, 784)  # Reshape for model input

pred = model.predict(image_array)
print(pred)
predicted_label = np.argmax(pred, axis=1)[0]
print(f'The predicted digit is: {predicted_label}')