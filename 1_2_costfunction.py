import numpy as np

def cost_function(x,y,w,b):

    m = x.shape[0]
    cost_sum = 0

    for i in range(m):
        f_wb = (w*x[i]) + b
        cost = (f_wb - y[i]) ** 2
        cost_sum += cost

    total_cost = cost_sum / (2 * m)
    return total_cost

# Function call with sample values
x = np.array([1, 2, 3, 4, 5])
y = np.array([2, 4, 6, 8, 1])
w = 2.0
b = 0.0

result = cost_function(x, y, w, b)
print(f"Cost: {result}")