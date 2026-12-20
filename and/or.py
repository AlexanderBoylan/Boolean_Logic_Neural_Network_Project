import numpy as np
import matplotlib.pyplot as plt

def sigmoid_function(z):
    return 1 / (1 + np.exp(-z))

# basic truth table for two variables
X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]])

# result for and
Y = np.array([
    [0],
    [0],
    [0],
    [1]])

# initialize random weights and bias
np.random.seed(10)
W = np.random.randn(2, 1) * 0.5
b = np.zeros((1,1))

learning_rate = 1.0
epochs = 2000

#training loop
for epoch in range(epochs):
    # forward pass
    Z = X @ W + b
    y_hat = sigmoid_function(Z)

    # compute error and gradients
    error = y_hat - Y
    dW = (X.T @ error) / len(X)
    db = np.mean(error)

    #update the weight and bias
    W -= learning_rate * dW
    b -= learning_rate * db

# 4. Print results
print("Learned W:\n", W)
print("Learned b:", b[0, 0])
print("\nPredictions (rounded to 3 decimals):")
for inp, target, pred in zip(X, Y, y_hat):
    print(f"Input {inp} | Target: {target[0]} | Predicted: {pred[0]:.3f}")

# 5. Plot the 4 points and the learned decision boundary (w1*x1 + w2*x2 + b = 0)
plt.figure(figsize=(5, 5))
for i in range(len(X)):
    color = "green" if Y[i, 0] == 1 else "red"
    plt.scatter(X[i, 0], X[i, 1], c=color, s=150, edgecolors="black", zorder=3)

# Solve w1*x1 + w2*x2 + b = 0 for x2
w1, w2 = W[0, 0], W[1, 0]
x1_vals = np.linspace(-0.2, 1.2, 100)
if abs(w2) > 1e-6:
    x2_vals = -(w1 * x1_vals + b[0, 0]) / w2
    plt.plot(x1_vals, x2_vals, "b--", label="Decision Boundary (z=0)")

plt.xlim(-0.2, 1.2)
plt.ylim(-0.2, 1.2)
plt.xlabel("x1")
plt.ylabel("x2")
plt.title("Single Perceptron Decision Boundary")
plt.grid(True)
plt.legend()
plt.show()
