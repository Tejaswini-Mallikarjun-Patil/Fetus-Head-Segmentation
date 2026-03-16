import os
import cv2
import numpy as np

mask_folder = "dataset/training_set/masks"

for file in os.listdir(mask_folder):

    path = os.path.join(mask_folder, file)

    mask = cv2.imread(path, 0)

    # find contour of ellipse
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    filled_mask = np.zeros_like(mask)

    # fill the contour
    cv2.drawContours(filled_mask, contours, -1, 255, thickness=-1)

    cv2.imwrite(path, filled_mask)

print("Masks filled successfully!")