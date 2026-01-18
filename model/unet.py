import tensorflow as tf
from tensorflow.keras import layers, Model

def unet(input_size=(128, 128, 1)):
    inputs = tf.keras.Input(input_size)

    # Encoder
    c1 = layers.Conv2D(16, (3,3), activation='relu', padding='same')(inputs)
    c1 = layers.Conv2D(16, (3,3), activation='relu', padding='same')(c1)
    p1 = layers.MaxPooling2D((2,2))(c1)

    c2 = layers.Conv2D(32, (3,3), activation='relu', padding='same')(p1)
    c2 = layers.Conv2D(32, (3,3), activation='relu', padding='same')(c2)
    p2 = layers.MaxPooling2D((2,2))(c2)

    # Bottleneck
    c3 = layers.Conv2D(64, (3,3), activation='relu', padding='same')(p2)
    c3 = layers.Conv2D(64, (3,3), activation='relu', padding='same')(c3)

    # Decoder
    u2 = layers.Conv2DTranspose(32, (2,2), strides=(2,2), padding='same')(c3)
    u2 = layers.concatenate([u2, c2])
    c4 = layers.Conv2D(32, (3,3), activation='relu', padding='same')(u2)
    c4 = layers.Conv2D(32, (3,3), activation='relu', padding='same')(c4)

    u1 = layers.Conv2DTranspose(16, (2,2), strides=(2,2), padding='same')(c4)
    u1 = layers.concatenate([u1, c1])
    c5 = layers.Conv2D(16, (3,3), activation='relu', padding='same')(u1)
    c5 = layers.Conv2D(16, (3,3), activation='relu', padding='same')(c5)

    outputs = layers.Conv2D(1, (1,1), activation='sigmoid')(c5)

    model = Model(inputs=[inputs], outputs=[outputs])
    return model
