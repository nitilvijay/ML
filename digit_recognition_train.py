from datasets import load_dataset
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
# for building and training neural networks
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.activations import linear, relu, sigmoid

ds = load_dataset("ylecun/mnist")

#convert the 2d images to 1d arrays
def convert_images_to_1d(data, num_samples):
    X = np.zeros((num_samples, 784), dtype=np.float32)
    Y = np.zeros((num_samples,), dtype=np.int64)

    for i in range(num_samples):
        X[i] = np.array(ds[data][i]['image']).ravel()
        Y[i] = ds[data][i]['label']

    return X, Y

X, Y = convert_images_to_1d("train", 60000)
X_cv, Y_cv = convert_images_to_1d("test", 10000)

#Normalize the data
X = X / 255.0
X_cv = X_cv / 255.0

# Using Softmax activation function for multi-class classification

model = Sequential([tf.keras.Input(shape=(784,)), Dense(128, activation=relu), Dense(10, activation=linear)])

#Compile, set the loss
model.compile(optimizer='adam', loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=['accuracy'])

print("training model")

# Train the model
model.fit(X, Y, epochs=10)

print("Done")

# model = tf.keras.models.load_model('digit_recognition_model.keras')

############################################################################
# Visualize predictions
num_samples_to_plot = 20
sample_indices = np.random.choice(len(X), num_samples_to_plot, replace=False)
X_sample = X[sample_indices]
Y_sample = Y[sample_indices]

# Get predictions
predictions = model.predict(X_sample)
predicted_labels = np.argmax(predictions, axis=1)

# Plot the samples with true and predicted labels
fig, axes = plt.subplots(4, 5, figsize=(12, 10))
fig.suptitle('Training Samples: Predicted vs Actual Labels', fontsize=16)

for i, ax in enumerate(axes.flat):
    # Reshape back to 28x28 for display
    img = X_sample[i].reshape(28, 28)
    ax.imshow(img, cmap='gray')
    
    # Color code: green if correct, red if wrong
    color = 'green' if predicted_labels[i] == Y_sample[i] else 'red'
    ax.set_title(f'True: {Y_sample[i]}\nPred: {predicted_labels[i]}', color=color, fontsize=10)
    ax.axis('off')

plt.tight_layout()
plt.savefig('digit_predictions.png', dpi=150, bbox_inches='tight')
print("\nVisualization saved as 'digit_predictions.png'")
plt.show()

# Visualize decision boundary using PCA dimensionality reduction
print("\nCreating decision boundary visualization...")

# Use a subset of data for faster computation
n_samples = 5000
sample_idx = np.random.choice(len(X), n_samples, replace=False)
X_subset = X[sample_idx]
Y_subset = Y[sample_idx]

# Reduce to 2D using PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_subset)

print(f"PCA explained variance: {pca.explained_variance_ratio_.sum():.2%}")

# Create mesh grid for decision boundary
h = 0.5  # step size in the mesh
x_min, x_max = X_pca[:, 0].min() - 1, X_pca[:, 0].max() + 1
y_min, y_max = X_pca[:, 1].min() - 1, X_pca[:, 1].max() + 1
xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                     np.arange(y_min, y_max, h))

# Transform mesh grid back to original space and predict
mesh_points_pca = np.c_[xx.ravel(), yy.ravel()]
mesh_points_original = pca.inverse_transform(mesh_points_pca)
Z = model.predict(mesh_points_original, verbose=0)
Z = np.argmax(Z, axis=1)
Z = Z.reshape(xx.shape)

# Plot decision boundary
fig, ax = plt.subplots(figsize=(14, 10))
contour = ax.contourf(xx, yy, Z, alpha=0.3, levels=np.arange(11)-0.5, cmap='tab10')
scatter = ax.scatter(X_pca[:, 0], X_pca[:, 1], c=Y_subset, cmap='tab10', 
                     edgecolors='black', linewidth=0.5, s=30, alpha=0.7)

# Add colorbar
cbar = plt.colorbar(scatter, ax=ax, ticks=np.arange(10))
cbar.set_label('Digit Class', rotation=270, labelpad=20)

ax.set_xlabel(f'First Principal Component ({pca.explained_variance_ratio_[0]:.1%} variance)', fontsize=12)
ax.set_ylabel(f'Second Principal Component ({pca.explained_variance_ratio_[1]:.1%} variance)', fontsize=12)
ax.set_title('Decision Boundary Visualization (2D PCA Projection)', fontsize=14, fontweight='bold')
ax.set_xlim(xx.min(), xx.max())
ax.set_ylim(yy.min(), yy.max())

plt.tight_layout()
plt.savefig('decision_boundary.png', dpi=150, bbox_inches='tight')
print("Decision boundary saved as 'decision_boundary.png'")
plt.show()



