import keras
from keras import layers, Model

def conv_block(x, filters):
    x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
    x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
    return x

def build_unet():

    inputs = layers.Input((256,256,3))

    c1 = conv_block(inputs, 64)
    p1 = layers.MaxPooling2D()(c1)

    c2 = conv_block(p1,128)
    p2 = layers.MaxPooling2D()(c2)

    c3 = conv_block(p2,256)
    p3 = layers.MaxPooling2D()(c3)

    c4 = conv_block(p3,512)

    u1 = layers.Conv2DTranspose(256,2,strides=2,padding="same")(c4)
    u1 = layers.concatenate([u1,c3])
    c5 = conv_block(u1,256)

    u2 = layers.Conv2DTranspose(128,2,strides=2,padding="same")(c5)
    u2 = layers.concatenate([u2,c2])
    c6 = conv_block(u2,128)

    u3 = layers.Conv2DTranspose(64,2,strides=2,padding="same")(c6)
    u3 = layers.concatenate([u3,c1])
    c7 = conv_block(u3,64)

    outputs = layers.Conv2D(1,1,activation="sigmoid")(c7)

    model = Model(inputs,outputs)

    return model