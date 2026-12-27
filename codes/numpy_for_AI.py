## This tutorial is handson from the following video:
# https://www.youtube.com/watch?v=E79ld44pfGM
# which part of the NPTEL course named "Mathematical Foundations of Generative AI" by Prof. Prof. Prathosh A P (IISc).



import numpy as np

zeros = np.zeros((3, 4))
ones = np.ones((2, 5))
random_values = np.random.rand(3, 3)
random_normal = np.random.randn(3, 3)

print("Zeros:\n", zeros)
print("Ones:\n", ones)
print("Random Values:\n", random_values)
print("Random Normal:\n", random_normal)


x = np.array([1, 2, 3, 4, 5, 6])
print("Array x:\n", x)


y = x.reshape(2, 3)
print("reshaped x:\n", y)

print("Flattened x:\n", y.flatten())


# input: 1 sample with 3 features
x = np.array([[1.0, 2.0, 3.0]])

# Weight matrix: 3 input features to 2 output features
W = np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]])

# Bias
b = np.array([0.5, 1.0])

# Linear transformation
y = x @ W + b

print("Input shape:", x.shape)
print("Weight shape:", W.shape)
print("Bias shape:", b.shape)
print("Output shape:", y.shape)


# Linear propagation
X = np.array([[1.0, 2.0, 3.0], [2.0, 1.0, 0.5], [0.1, 0.2, 0.3], [5.0, 4.0, 3.0]])

# 3 input features to 2 output neurons
W = np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]])

b = np.array([0.5, 1.0])

Y = X @ W + b

print("X shape:", X.shape)
print("W shape:", W.shape)


def relu(x):
    return np.maximum(0, x)


x = np.array([-3, -1, 0, 2, 5])

y = relu(x)
print("Input x:", x)
print("ReLU output y:", y)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


x = np.array([-3, -1, 0, 2, 5])

y = sigmoid(x)
print("Input x:", x)
print("Sigmoid output y:", y)


def softmax(x):
    exp_x = np.exp(x - np.max(x))  # Subtract max for numerical stability
    return exp_x / np.sum(exp_x)


x = np.array([2.0, 1.0, 0.1])

print("Input x:", x)
y = softmax(x)
print("Softmax output y:", y)


# Examples of numerical stability issues with softmax function:
# The key idea: softmax is invariant to shifting all inputs by the same constant, because
#
# exp(xi)/sum_j(exp(xj)) = exp(xi-c)/sum_j(exp(xj-c))
#
# for any constant c (the c cancels: exp(xi-c) = exp(xi)*exp(-c), and exp(-c) cancels top
# and bottom). So subtracting np.max(x) doesn't change the mathematical result — it just
# picks c = max(x), which shifts the largest value to 0 and everything else to <= 0, so
# exp() never sees a large positive number.
#
# Without that shift, np.exp can overflow (large positive x -> inf) or, less commonly,
# everything can underflow to 0 (large negative x), and inf/nan then poisons the result.
# Let me show you both failure modes.


def softmax_naive(x):
    exp_x = np.exp(x)
    return exp_x / np.sum(exp_x)


def softmax_stable(x):
    exp_x = np.exp(x - np.max(x))
    return exp_x / np.sum(exp_x)


print("--- Overflow case (large positive values) ---")
x = np.array([1000.0, 1001.0, 1002.0])
print("naive :", softmax_naive(x))
print("stable:", softmax_stable(x))

print()
print("--- Underflow case (large negative values) ---")
x2 = np.array([-1000.0, -1001.0, -1002.0])
print("naive :", softmax_naive(x2))
print("stable:", softmax_stable(x2))


# simple MLP
np.random.seed(42)  # For reproducibility
x = np.array([1.0, 2.0, 3.0, 4.0])  # Input vector with 4 features

w1 = np.random.randn(4, 5)

b1 = np.random.randn(5)

w2 = np.random.randn(5, 3)

b2 = np.random.randn(3)

z1 = x @ w1 + b1

a1 = relu(z1)

z2 = a1 @ w2 + b2

output = softmax(z2.flatten())

print("Input x:", x)
print("Output:", output)


def mse_loss(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)


y_true = np.array([10, 20.0, 30.0])
y_pred = np.array([12, 18, 33])
loss = mse_loss(y_true, y_pred)
print("True values:", y_true)
print("Predicted values:", y_pred)
print("MSE Loss:", loss)


def cross_entropy_loss_onehot(y_true, y_pred):
    # Clip predictions to avoid log(0)
    y_pred = np.clip(y_pred, 1e-12, 1.0 - 1e-12)
    return -np.sum(y_true * np.log(y_pred))


# Cross Entropy Loss
# Used for classification
# ======================================


def cross_entropy_loss(probabilities, true_class):
    return -np.log(probabilities[true_class])


probabilities = np.array([0.1, 0.7, 0.2])

true_class = 1

loss = cross_entropy_loss(probabilities, true_class)

print("Probabilities:", probabilities)
print("True class:", true_class)
print("Cross entropy loss:", loss)


# Grayscale image: Height x Width
# Color image: Channels x Height x Width
# ======================================

# Grayscale image of size 4x4
gray_image = np.array(
    [[0, 10, 20, 30], [40, 50, 60, 70], [80, 90, 100, 110], [120, 130, 140, 150]]
)

print("Grayscale image:")
print(gray_image)
print("Shape:", gray_image.shape)

# Color image with 3 channels, height 4, width 4
color_image = np.random.rand(3, 4, 4)

print("Color image shape:", color_image.shape)

# ======================================
# Simple 2D Convolution
# No padding, stride = 1
# ======================================

image = np.array([[1, 2, 3, 0], [4, 5, 6, 1], [7, 8, 9, 2], [1, 0, 1, 3]])

kernel = np.array([[1, 0], [0, -1]])

image_height, image_width = image.shape
kernel_height, kernel_width = kernel.shape

output_height = image_height - kernel_height + 1
output_width = image_width - kernel_width + 1

output = np.zeros((output_height, output_width))

for i in range(output_height):
    for j in range(output_width):
        region = image[i : i + kernel_height, j : j + kernel_width]
        conv_value = np.sum(region * kernel)
        output[i, j] = conv_value

print("Input image:\n", image)
print("Kernel:\n", kernel)
print("Convolved output:\n", output)


# max pooling

feature_map = np.array([[1, 3, 2, 4], [5, 6, 1, 2], [7, 8, 9, 0], [1, 2, 3, 4]])

pool_size = 2
stride = 2

output_height = (feature_map.shape[0] - pool_size) // stride + 1
# note that // is integer division and it can give integer result, while / is float number, which need to be converted to integer by int() function.
output_width = (feature_map.shape[1] - pool_size) // stride + 1


print(output_height, output_width)

output = np.zeros((output_height, output_width))

for i in range(output_height):
    for j in range(output_width):
        row_start = i * stride
        col_start = j * stride
        region = feature_map[
            row_start : row_start + pool_size, col_start : col_start + pool_size
        ]
        output[i, j] = np.max(region)

print("Input image:\n", feature_map)
print("Kernel:\n", kernel)
print("Max pooled output:\n", output)


# RNN example:

sentence = ["I", "love", "deep", "learning"]

word_to_id = {"I": 0, "love": 1, "deep": 2, "learning": 3}


sequence = [word_to_id[word] for word in sentence]

print("Sentence:", sentence)
print("Word to ID mapping:", word_to_id)
print("Sequence:", sequence)

# we will do an random number generated examples. but First one-hot encoding.


# one-hot encoding:

labels = [0, 2, 1, 3]

num_classes = 4

one_hot_batch = np.zeros((len(labels), num_classes))

for i, label in enumerate(labels):
    one_hot_batch[i, label] = 1

print("Labels:", labels)
print("One-hot encoded batch:\n", one_hot_batch)


## RRN cell

np.random.seed(42)

sequence_length = 5

input_dim = 3
hidden_dim = 4

# Sequence input

X = np.random.randn(sequence_length, input_dim)

# Weight
wxh = np.random.randn(input_dim, hidden_dim)
whh = np.random.randn(hidden_dim, hidden_dim)

b = np.random.randn(hidden_dim)

h = np.zeros(hidden_dim)

print("Initial hidden state h:", h)

for t in range(sequence_length):
    x_t = X[t]
    h = np.tanh(x_t @ wxh + h @ whh + b)
    print("time step:", t)
    print("Input x_t:", x_t)
    print("hidden stete h:", h)


## creating a small dataset and performing classification


np.random.seed(42)
# 200 samples with 2 features each
X = np.random.randn(200, 2)

# Rule:
# if x1+ x2 > 0, class 1 else class 0

y = (X[:, 0] + X[:, 1] > 0).astype(int)

y = y.reshape(-1, 1)
print(y)


print("Input features X shape:", X.shape)
print("Labels y shape:", y.shape)

num_samples = X.shape[0]

indices = np.arange(num_samples)

np.random.shuffle(indices)

train_size = int(0.8 * num_samples)

train_indices = indices[:train_size]
test_indices = indices[train_size:]

X_train = X[train_indices]
y_train = y[train_indices]

X_test = X[test_indices]
y_test = y[test_indices]


## Evaluation matrix
def accuracy(y_true, y_pred):
    correct = np.sum(y_true == y_pred)
    total = len(y_true)
    return correct / total


y_true = np.array([0, 1, 1, 0, 1])
y_pred = np.array([0, 1, 0, 0, 1])

acc = accuracy(y_true, y_pred)
print("True labels:", y_true)
print("Predicted labels:", y_pred)
print("Accuracy:", acc)


W = np.random.randn(2, 1) * 0.01
b = np.zeros((1, 1))

learning_rate = 0.1
epochs = 1000

for epoch in range(epochs):
    z = X_train @ W + b
    y_pred = sigmoid(z)

    # loss = cross_entropy_loss_onehot(y_train, y_pred)
    loss = -np.mean(
        y_train * np.log(y_pred + 1e-8) + (1 - y_train) * np.log(1 - y_pred + 1e-8)
    )

    error = y_pred - y_train
    dW = X_train.T @ error / train_size
    db = np.sum(error) / train_size

    W -= learning_rate * dW
    b -= learning_rate * db

    if epoch % 100 == 0:
        predictions = (y_pred > 0.5).astype(int)
        acc = accuracy(y_train, predictions)
        print(f"Epoch {epoch}, Loss: {loss}", "Accuracy:", acc)

print("W:", W)
print("b:", b)


## predicting using trained model

new_samples = np.array([[2.0, 1.0], [-1.0, -2.0], [1.5, -2.0]])

logits = new_samples @ W + b
probabilities = sigmoid(logits)
predictions = (probabilities > 0.5).astype(int)

print("New samples:\n", new_samples)
print("Logits:\n", logits)
print("Probabilities:\n", probabilities)
print("Predictions:\n", predictions)


# understanding the shape while adding between layers


X = np.random.randn(32, 784)

w1 = np.random.randn(784, 128)

b1 = np.random.randn(128)

w2 = np.random.randn(128, 10)

b2 = np.random.randn(10)

z1 = X @ w1 + b1
a1 = relu(z1)
z2 = a1 @ w2 + b2
a2 = softmax(z2.flatten())


print("Input shape:", X.shape)
print("z1 shape:", z1.shape)
print("First layer output shape:", a1.shape)
print("z2 shape:", z2.shape)
print("Second layer output shape:", a2.shape)
