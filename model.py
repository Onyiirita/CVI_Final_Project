from tensorflow.keras import Sequential
from tensorflow.keras.layers import Input, Conv2D, Flatten, Dense
from tensorflow.keras.optimizers import Adam


def build_model():
    model = Sequential()

    # Set the size of the processed images
    model.add(Input(shape=(66, 200, 3)))

    # Learn features from the road images
    model.add(Conv2D(24, (5, 5), strides=(2, 2), activation="elu"))
    model.add(Conv2D(36, (5, 5), strides=(2, 2), activation="elu"))
    model.add(Conv2D(48, (5, 5), strides=(2, 2), activation="elu"))
    model.add(Conv2D(64, (3, 3), activation="elu"))
    model.add(Conv2D(64, (3, 3), activation="elu"))

    # Change the features into a single list
    model.add(Flatten())

    # Use the features to learn the steering angle
    model.add(Dense(100, activation="elu"))
    model.add(Dense(50, activation="elu"))
    model.add(Dense(10, activation="elu"))

    # Predict one steering angle
    model.add(Dense(1))

    # Set how the model will learn and measure errors
    optimizer = Adam(learning_rate=0.0001)

    model.compile(
        optimizer=optimizer,
        loss="mse",
        metrics=["mae"]
    )

    return model


if __name__ == "__main__":
    model = build_model()
    model.summary()