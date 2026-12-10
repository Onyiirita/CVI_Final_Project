from pathlib import Path
import math
import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tensorflow.keras.utils import Sequence, set_random_seed
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

from preprocessing_new_lap import load_records, preprocess
from model import build_model


# Use the same starting seed when running the code
set_random_seed(42)
random = np.random.default_rng(42)

# Create a folder for my model and graphs
project_folder = Path(__file__).resolve().parent
output_folder = project_folder / "outputs_separate_laps"
output_folder.mkdir(exist_ok=True)


class DrivingData(Sequence):
    def __init__(self, records, training=False):
        self.records = list(records)
        self.training = training
        self.batch_size = 32
        self.on_epoch_end()

    def __len__(self):
        return math.ceil(len(self.records) / self.batch_size)

    def __getitem__(self, batch_number):
        start = batch_number * self.batch_size
        end = start + self.batch_size
        batch = self.records[start:end]

        images = []
        angles = []

        for image_path, angle in batch:
            image = cv2.imread(str(image_path))

            if image is None:
                raise ValueError(f"Cannot open image: {image_path}")

            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            # Only change images used for training
            if self.training:
                # Flip some images and reverse their steering angles
                if random.random() < 0.5:
                    image = cv2.flip(image, 1)
                    angle = -angle

                # Make some images brighter or darker
                if random.random() < 0.5:
                    brightness = random.uniform(0.7, 1.3)
                    image = image.astype(np.float32) * brightness
                    image = np.clip(image, 0, 255).astype(np.uint8)

            image = preprocess(image)

            images.append(image)
            angles.append(angle)

        images = np.array(images, dtype=np.float32)
        angles = np.array(angles, dtype=np.float32)

        return images, angles

    def on_epoch_end(self):
        # Shuffle the training samples after each round
        if self.training:
            random.shuffle(self.records)


if __name__ == "__main__":
    from preprocessing_validation import load_records as load_validation_records

    training_records = load_records()
    validation_records = load_validation_records()

    print("Full training recording:", len(training_records))
    print("Separate validation recording:", len(validation_records))


    # Collect the steering angles from the training set
    steering_angles = []

    for image_path, angle in training_records:
        steering_angles.append(angle)

    steering_angles = np.array(steering_angles)

    # Group similar steering angles together
    bins = np.linspace(-1.0, 1.0, 26)
    groups = np.digitize(steering_angles, bins[1:-1])

    # Keep up to 1000 samples from each group
    balanced_records = []

    for group in range(25):
        positions = np.where(groups == group)[0]
        random.shuffle(positions)

        for position in positions[:1000]:
            balanced_records.append(training_records[position])

    # Show the steering values before and after balancing
    balanced_angles = []

    for image_path, angle in balanced_records:
        balanced_angles.append(angle)

    plt.hist(steering_angles, bins=bins, alpha=0.5, label="Before")
    plt.hist(balanced_angles, bins=bins, alpha=0.5, label="After")
    plt.xlabel("Steering angle")
    plt.ylabel("Number of samples")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_folder / "steering_balance.png")
    plt.close()

    print("Training samples:", len(balanced_records))
    print("Validation samples:", len(validation_records))

    training_data = DrivingData(balanced_records, training=True)
    validation_data = DrivingData(validation_records)

    model = build_model()

    # Save the model whenever its validation result improves
    save_best = ModelCheckpoint(
        str(output_folder / "best_model.keras"),
        monitor="val_loss",
        save_best_only=True
    )

    # Stop after five rounds without an improvement
    stop_early = EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    )

    # Train the model for up to 20 rounds
    history = model.fit(
        training_data,
        validation_data=validation_data,
        epochs=20,
        callbacks=[save_best, stop_early],
        workers=1,
        use_multiprocessing=False
    )

    # Save the model using the best weights
    model.save(str(output_folder / "model.h5"))

    # Save a graph of the training and validation errors
    plt.plot(history.history["loss"], label="Training")
    plt.plot(history.history["val_loss"], label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel("Mean squared error")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_folder / "training_loss.png")
    plt.close()

    print("Training finished.")
    print("My model and graphs are saved in the outputs folder.")

