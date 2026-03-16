import os
import cv2
import numpy as np

IMG_SIZE = 256

def load_data(image_path, mask_path):

    images = []
    masks = []

    files = os.listdir(image_path)

    for file in files:

        img = cv2.imread(os.path.join(image_path, file))
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = img / 255.0

        mask = cv2.imread(os.path.join(mask_path, file), 0)
        mask = cv2.resize(mask, (IMG_SIZE, IMG_SIZE))
        mask = mask / 255.0
        mask = np.expand_dims(mask, axis=-1)

        images.append(img)
        masks.append(mask)

    return np.array(images), np.array(masks)