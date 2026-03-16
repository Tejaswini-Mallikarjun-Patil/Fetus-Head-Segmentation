import os

mask_folder = "dataset/training_set/masks"

for file in os.listdir(mask_folder):

    if "_Annotation" in file:
        new_name = file.replace("_Annotation", "")

        old_path = os.path.join(mask_folder, file)
        new_path = os.path.join(mask_folder, new_name)

        os.rename(old_path, new_path)

print("Masks renamed successfully!")