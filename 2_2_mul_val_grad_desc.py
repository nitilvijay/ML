import numpy as np

def compute_gradient(w, X, y, b):

    m, n = X.shape
    dj_dw = np.zeros((n,))
    dj_db = 0

    for i in range(m):

        err = np.dot(X[i], w) - y[i]

        for j in range(n):
            dj_dw[j] += err * X[i][j]
        
        dj_db+= err
    
    dj_dw /= m
    dj_db /= m
    return dj_dw, dj_db

def gradient_descent(w, X, y, b, alpha, num_iter):

    for _ in range(num_iter):

        dj_dw, dj_db = compute_gradient(w,X,y,b)  # Fixed order to match return

        w = w - alpha * dj_dw            
        b = b - alpha * dj_db

    return w, b

# Sample data for multiple features
X = np.array([[1, 2], [2, 3], [3, 4], [4, 5]])  # 4 samples, 2 features
y = np.array([5, 8, 11, 14])  # target values

# Initialize parameters
w = np.zeros(X.shape[1])  # weights for each feature
b = 0  # bias
alpha = 0.01  # learning rate
num_iter = 1000  # number of iterations

# Run gradient descent
w_final, b_final = gradient_descent(w, X, y, b, alpha, num_iter)

print(f"Final weights: {w_final}")
print(f"Final bias: {b_final}")

# Test prediction with final parameters
def predict(X, w, b):
    return np.dot(X, w) + b

predictions = predict(X, w_final, b_final)
print(f"Predictions: {predictions}")
print(f"Actual values: {y}")
print(f"Prediction errors: {predictions - y}")
