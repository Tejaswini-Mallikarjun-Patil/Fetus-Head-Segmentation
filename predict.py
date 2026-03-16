import cv2
import numpy as np
import tensorflow as tf
import math

# Load trained model
model = tf.keras.models.load_model("fetal_head_model.h5")

# Read test image
img = cv2.imread("dataset/training_set/images/005_HC.png")

if img is None:
    print("Image not found. Check file path.")
    exit()

original = img.copy()

# Resize for model
img = cv2.resize(img, (256, 256))
img = img / 255.0
img = np.expand_dims(img, axis=0)

# Predict mask
pred = model.predict(img)[0]

# Convert to binary mask
mask = (pred > 0.5).astype(np.uint8) * 255

# If mask has 3 channels, convert to grayscale
if len(mask.shape) == 3:
    mask = mask[:,:,0]

# -------------------------------
# CLEAN THE MASK (REMOVE NOISE)
# -------------------------------
kernel = np.ones((5,5), np.uint8)

mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

# Resize mask to original image
mask = cv2.resize(mask, (original.shape[1], original.shape[0]))

# Find contours
contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

print("Contours detected:", len(contours))

if len(contours) > 0:

    cnt = max(contours, key=cv2.contourArea)

    cv2.drawContours(original, [cnt], -1, (0,255,0), 2)

    if len(cnt) >= 5:

        ellipse = cv2.fitEllipse(cnt)

        cv2.ellipse(original, ellipse, (255,0,0), 2)

        (center, axes, angle) = ellipse

        major_axis = axes[0]
        minor_axis = axes[1]

        a = major_axis / 2
        b = minor_axis / 2

        circumference = math.pi * (3*(a+b) - math.sqrt((3*a+b)*(a+3*b)))

        print("Head Circumference:", round(circumference,2), "pixels")

        cv2.putText(original,
                    f"HC: {circumference:.2f} px",
                    (30,40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0,255,255),
                    2)

    else:
        print("Contour has too few points for ellipse.")

else:
    print("No contours detected.")

# Show results
cv2.imshow("Segmentation Mask", mask)
cv2.imshow("Fetal Head Detection", original)

cv2.waitKey(0)
cv2.destroyAllWindows()