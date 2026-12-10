from pathlib import Path
import csv
import cv2
import numpy as np

# Find my project and data folders
project_folder = Path(__file__).resolve().parent
data_folder = project_folder / "data_validation_retry"


def preprocess(image):
    # Keep the part of the image showing the road
    image = image[60:135, :, :]

    # Change the colour format from RGB to YUV
    image = cv2.cvtColor(image, cv2.COLOR_RGB2YUV)

    # Reduce noise in the image
    image = cv2.GaussianBlur(image, (3, 3), 0)

    # Resize the image for the model
    image = cv2.resize(image, (200, 66))

    # Change pixel values to numbers between 0 and 1
    image = image.astype(np.float32) / 255.0

    return image


def load_records():
    records = []
    log_file = data_folder / "driving_log.csv"

    with open(log_file, newline="") as file:
        reader = csv.reader(file)

        for row in reader:
            if not row:
                continue

            # Skip the heading if there is one
            if row[3].strip().lower() == "steering":
                continue

            # Use the image name instead of the old folder location
            old_path = row[0].strip().replace("\\", "/")
            image_name = old_path.split("/")[-1]

            image_path = data_folder / "IMG" / image_name
            steering_angle = float(row[3])

            records.append((image_path, steering_angle))

    return records


if __name__ == "__main__":
    records = load_records()
    print("Driving samples:", len(records))

    missing_images = []

    for image_path, steering_angle in records:
        if not image_path.is_file():
            missing_images.append(image_path)

    print("Missing centre images:", len(missing_images))

    if missing_images:
        raise FileNotFoundError(
            f"Image not found: {missing_images[0]}"
        )

    if not records:
        raise ValueError("The driving log is empty.")

    # Check the preprocessing using the first image
    first_image_path = records[0][0]
    image = cv2.imread(str(first_image_path))

    if image is None:
        raise ValueError("The first image could not be opened.")

    # OpenCV reads images as BGR, so change it to RGB first
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = preprocess(image)

    print("Processed image shape:", image.shape)
    print("Data check passed")
