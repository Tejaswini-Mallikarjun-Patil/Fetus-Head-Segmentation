from dataset_loader import load_data
from model_unet import build_unet

image_path = "dataset/training_set/images"
mask_path = "dataset/training_set/masks"

X_train, Y_train = load_data(image_path, mask_path)

model = build_unet()

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.fit(
    X_train,
    Y_train,
    epochs=10,
    batch_size=8,
    validation_split=0.1
)

model.save("fetal_head_model.h5")