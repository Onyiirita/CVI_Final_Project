# CVI Final Project — Self-Driving Car Simulator

## Approach
This project uses a convolutional neural network to predict steering angles from centre-camera images recorded in the Udacity driving simulator. The simulator sends an image and the current speed to the Python server. The model predicts steering, and the server sends steering and throttle commands back.

Images are cropped to rows 60–134, converted from RGB to YUV, blurred, resized to 200 × 66, and normalized to the range 0–1. The network has five convolutional layers, three hidden dense layers, and one steering output. It uses the Adam optimizer with a learning rate of 0.0001, mean squared error loss, and mean absolute error as a metric.

Training uses batches of 32. Images can be flipped with their steering signs reversed, and their brightness can be changed. Steering angles are grouped into 25 bins, keeping up to 1,000 training samples per bin to reduce imbalance.

## Files
- `model.py`: neural network definition.
- `preprocessing.py`: reads the original `data` recording.
- `preprocessing_new_lap.py`: reads `data_new`.
- `preprocessing_validation.py`: reads `data_validation_retry`.
- `train_20_epochs.py`: trains using separate training and validation recordings for 20 epochs and writes to `outputs_20_epochs`.
- `TestSimulation_20_epochs.py`: loads `outputs_20_epochs/model.h5` and runs the simulator server on port 4567.
- `simulator_connection.py`: custom Socket.IO server handling for the simulator connection.
- Other training and testing scripts: earlier experiments and backups, retained with their original names.
- `requirements.txt`: package versions exported from the project environment.

## Environment setup
Use the Python version from the original working environment. Its exact version has not yet been recorded in this package; run `python --version` there before reproducing the environment. The exported dependencies include TensorFlow 2.15.0 and Keras 2.15.0. A fresh dependency installation has not been verified.

From the extracted project folder on Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If using the existing working environment, activate it instead of creating another one. The Udacity simulator must be installed separately.

## Data setup and training
For the 20-epoch experiment, place the recorded driving logs and their matching images at:

```text
data_new/driving_log.csv
data_new/IMG/
data_validation_retry/driving_log.csv
data_validation_retry/IMG/
```

The loaders use centre-image filenames from column 1 and steering angles from column 4 of each CSV. They rebuild image paths under the corresponding `IMG` folder.

Run from the project root:

```powershell
python preprocessing_new_lap.py
python preprocessing_validation.py
python train_20_epochs.py
```

The preprocessing commands check for missing centre images. Training writes `best_model.keras`, `model.h5`, `steering_balance.png`, and `training_loss.png` into `outputs_20_epochs`.

In this training script, the best validation checkpoint is saved separately, but the simulator loads `model.h5`, which contains the weights at the end of training. Early stopping is defined in this variant but is not enabled in its callback list.

## Simulator testing
To test an existing model, restore `outputs_20_epochs/model.h5` under the project folder. Training is unnecessary if this saved model is already available.

```powershell
python TestSimulation_20_epochs.py
```

Open the Udacity simulator, choose the matching track, and enter Autonomous Mode. The server listens on port 4567. Keep the terminal running while the simulator is connected. Press Ctrl+C in the terminal to stop the server.

The testing script sets `maxSpeed = 5` and calculates throttle as `1 - speed / maxSpeed`.

## Challenges and attempts to address them
- Driving-data recording was sometimes incomplete. Additional recordings were attempted, and the preprocessing scripts check whether the expected images exist.
- Straight-driving samples can dominate the dataset. Steering-bin balancing and image augmentation were added.
- Separate recordings were used for training and validation in the later experiments.
- A simulator connection problem was encountered. A custom Socket.IO server handler was added to handle telemetry arriving before the simulator session was connected.
- The vehicle did not remain on the road reliably. Additional training variants and recordings were tried, but reliable track completion was not achieved in the reported test.

## Observed result and limitation
In the reported simulator test, the model connected and controlled the vehicle. The vehicle moved forward, then went off the road into the grass/bush. This demonstrates an operating model-to-simulator connection, but does not demonstrate successful autonomous completion of the track. More representative driving and recovery data and further evaluation are needed. No numerical accuracy, loss result, or successful lap is claimed here.

## Submission contents and remaining items
This source package contains 16 Python scripts, the exported requirements, and this README. It does not include the recordings, trained model files, graphs, simulator application, screen recording, or Git history.

Supply the screen recording separately and provide the original Git repository URL with its existing contribution history. Include the relevant saved model to allow inference without retraining. Confirm which testing script/model was used in the submitted video; the run instructions above describe the supplied 20-epoch script, but the video-to-model pairing has not yet been confirmed.

Before submission, record the exact Python version, add group member names and their actual contributions, and provide the repository URL. Do not replace the original repository history with this ZIP.

## Student and contribution
Name: Onyinyechi Rita Ngaokere
Submission: Individual project

I worked on data collection, preprocessing, model training, simulator testing, and documentation.

## Confirmed environment
Python version: 3.11.9

## Repository
https://github.com/Onyiirita/CVI_Final_Project

## Training graphs and evaluation

![Steering balance](evaluation/steering_balance.png)
![Training and validation loss](evaluation/training_loss.png)

The original data contained about 4,400 near-zero steering samples. Balancing reduced this group to 1,000 samples. However, turning samples remained limited, so the dataset was still uneven.

Over 20 epochs, training mean squared error decreased from approximately 0.114 to 0.056. Validation error fluctuated between approximately 0.050 and 0.082 and ended near 0.072. Validation performance did not improve consistently as training error decreased. This suggests limited generalization and possible overfitting.

The testing script loads model.h5, which contains the final epoch weights for this experiment. The best validation checkpoint is saved separately as best_model.keras.

With a target speed of 2 and gentler throttle, the car travelled a long distance before getting stuck. It did not complete a full lap. More turning and recovery examples are needed.
