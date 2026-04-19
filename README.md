# Person Tracking with YOLOv8

This project provides a simple and efficient way to detect and track people in real-time using YOLOv8 and ByteTrack. It supports both live webcam input and custom image datasets, with annotated output showing bounding boxes and tracking IDs.

## Features

- Real-time person detection using YOLOv8
- Multi-object tracking with ByteTrack
- Webcam live tracking mode
- Dataset/image folder tracking mode
- Persistent tracking IDs across frames
- Customizable confidence thresholds
- Lightweight and easy to set up

## Requirements

- Python 3.8+
- OpenCV
- Ultralytics
- CUDA-capable GPU (optional, for faster processing)

## Installation

1. Clone this repository:

git clone https://github.com/Meera3lii/person-tracking-yolo.git
cd person-tracking-yolo

2. Install the required packages:

pip install ultralytics opencv-python

## Usage

### Webcam Mode
Tracks people in real-time using your webcam:

python person_tracker_webcame.py


### Dataset Mode
Tracks people across an image folder:

1. Open person_tracker_dataset.py
2. Set your dataset path:
img_folder = "path/to/your/dataset/images"
3. Run:
python person_tracker_dataset.py


## Model
Uses YOLOv8n (nano) which downloads automatically on first run.
Only detects and tracks people (class 0) using ByteTrack algorithm.