
import cv2
import numpy as np

# ==========================================
# 1. Reading apple images
# ==========================================

apple_images = [
    'apple_04.jpg',
    'apple_05.jpg',
    'apple_06.jpg',
    'apple_07.jpg',
    'apple_11.jpg',
    'apple_12.jpg',
    'apple_13.jpg',
    'apple_17.jpg',
    'apple_19.jpg'
]

# ==========================================
# 2. Reading pear images
# ==========================================

pear_images = [
    'pear_01.jpg',
    'pear_02.jpg',
    'pear_03.jpg',
    'pear_09.jpg'
]


# ==========================================
# 3. Feature extraction functions
# ==========================================

def spalva_color(image):
    """
    Calculate average HSV color value.
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Average hue value
    color = np.mean(hsv[:, :, 0])

    return color


def apvalumas_roundness(image):
    """
    Calculate roundness of the fruit.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Threshold image to separate fruit from background
    _, binary = cv2.threshold(
        gray, 0, 255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if len(contours) == 0:
        return 0

    # Find largest contour
    contour = max(contours, key=cv2.contourArea)

    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)

    if perimeter == 0:
        return 0

    # Roundness formula
    roundness = (4 * np.pi * area) / (perimeter ** 2)

    return roundness


# ==========================================
# 4. Extract features from all images
# ==========================================

apple_features = []
pear_features = []

print("APPLE FEATURES")

for filename in apple_images:

    image = cv2.imread(filename)

    if image is None:
        raise FileNotFoundError(f"Cannot find {filename}")

    color = spalva_color(image)
    roundness = apvalumas_roundness(image)

    apple_features.append([color, roundness])

    print(filename, "Color:", color, "Roundness:", roundness)


print("\nPEAR FEATURES")

for filename in pear_images:

    image = cv2.imread(filename)

    if image is None:
        raise FileNotFoundError(f"Cannot find {filename}")

    color = spalva_color(image)
    roundness = apvalumas_roundness(image)

    pear_features.append([color, roundness])

    print(filename, "Color:", color, "Roundness:", roundness)


# ==========================================
# 5. Select training examples
# ==========================================

# A1, A2, A3, P1, P2

selected_features = [
    apple_features[0],
    apple_features[1],
    apple_features[2],
    pear_features[0],
    pear_features[1]
]

# Feature matrix P: 2 x 5
P = np.array(selected_features).T

print("\nFeature matrix P:")
print(P)


# ==========================================
# 6. Desired output vector
# ==========================================

T = np.array([1, -1, -1, 1, -1])


# ==========================================
# 7. Initialize perceptron parameters
# ==========================================

np.random.seed(42)

w1 = np.random.randn()
w2 = np.random.randn()
b = np.random.randn()

learning_rate = 0.01


# ==========================================
# 8. Perceptron training
# ==========================================

def perceptron_output(v):
    if v > 0:
        return 1
    else:
        return -1


def calculate_outputs(P, w1, w2, b):

    outputs = []

    for i in range(P.shape[1]):

        x1 = P[0, i]
        x2 = P[1, i]

        v = w1 * x1 + w2 * x2 + b

        y = perceptron_output(v)

        outputs.append(y)

    return np.array(outputs)


# Initial error
outputs = calculate_outputs(P, w1, w2, b)

errors = T - outputs

e = np.sum(np.abs(errors))

print("\nInitial weights:")
print("w1 =", w1)
print("w2 =", w2)
print("b  =", b)

print("Initial total error =", e)


# ==========================================
# 9. Training algorithm
# ==========================================

epoch = 0
max_epochs = 100000

while e != 0 and epoch < max_epochs:

    for i in range(P.shape[1]):

        x1 = P[0, i]
        x2 = P[1, i]

        # Calculate weighted sum
        v = w1 * x1 + w2 * x2 + b

        # Calculate output
        y = perceptron_output(v)

        # Calculate error
        error = T[i] - y

        # Update weights and bias
        w1 = w1 + learning_rate * error * x1
        w2 = w2 + learning_rate * error * x2
        b = b + learning_rate * error

    # Test all training examples
    outputs = calculate_outputs(P, w1, w2, b)

    errors = T - outputs

    e = np.sum(np.abs(errors))

    epoch += 1

    if epoch % 100 == 0:
        print("Epoch:", epoch, "Total error:", e)


# ==========================================
# 10. Final results
# ==========================================

print("\n========== TRAINING RESULTS ==========")

print("Epochs:", epoch)

print("Final weights:")
print("w1 =", w1)
print("w2 =", w2)
print("b  =", b)

print("\nDesired outputs:", T)
print("Predicted outputs:", outputs)
print("Final errors:", errors)

print("Total error:", e)

if e == 0:
    print("\nAll training examples classified correctly!")
else:
    print("\nTraining did not converge.")
