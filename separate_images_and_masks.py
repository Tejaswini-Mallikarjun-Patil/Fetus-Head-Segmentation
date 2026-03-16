import os
import shutil

source_folder = "dataset/training_set"

images_folder = os.path.join(source_folder, "images")
masks_folder = os.path.join(source_folder, "masks")

os.makedirs(images_folder, exist_ok=True)
os.makedirs(masks_folder, exist_ok=True)

for file in os.listdir(source_folder):

    if file.endswith(".png") or file.endswith(".jpg"):

        source_path = os.path.join(source_folder, file)

        # mask files
        if "_Annotation" in file:

            shutil.move(source_path, os.path.join(masks_folder, file))

        # original ultrasound images
        elif "_HC" in file:

            shutil.move(source_path, os.path.join(images_folder, file))

print("Images and masks separated successfully!")