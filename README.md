# LivenessNet Face Recognition and Anti-Spoofing System

This project implements a Python and Arduino-based face recognition system with liveness detection. It combines computer vision, deep learning, face embeddings, SVM-based recognition, and Arduino serial communication to detect whether a face is real or fake before granting access.

---

## Project Overview

The system is designed to improve access-control security by preventing spoofing attacks such as showing a printed image or video of a face. The workflow includes collecting real/fake video data, extracting face images, training a liveness detection CNN, extracting face embeddings using OpenFace, training a face recognition model, and running real-time detection through a webcam.

The project also includes Arduino integration through serial communication so that a hardware action can be triggered when a real recognized face is detected.

---

## Key Features

- Real-time webcam-based face detection
- Liveness detection to classify faces as real or fake
- Face recognition using OpenFace embeddings
- SVM classifier for identity recognition
- Training pipeline for custom face datasets
- Training loss/accuracy plot generation
- Arduino serial communication for hardware control
- Tkinter GUI for running capture, training, and detection steps

---

## Repository Structure

```text
LivenessNet_Face_Recognition_Project/
├── src/
│   ├── data_collection/
│   │   ├── 01_get_live_data.py
│   │   ├── 02_get_image.py
│   │   ├── 04_face_dataset.py
│   │   └── webcam.py
│   │
│   ├── training/
│   │   ├── 03_train_liveness.py
│   │   ├── 05_extract_face.py
│   │   └── 06_train_face_model.py
│   │
│   ├── inference/
│   │   ├── 07_face_liveness.py
│   │   ├── liveness_test.py
│   │   └── face_test.py
│   │
│   └── gui/
│       └── main.py
│
├── arduino/
│   └── LivenessNet.ino
│
├── models/
│   ├── live.model
│   ├── lab.pickle
│   ├── openface_nn4.small2.v1.t7
│   └── liveness_net_final.zip
│
├── media/
│   ├── input_videos/
│   │   ├── real.mp4
│   │   └── fake.mp4
│   │
│   └── output_results/
│       └── LivenessResult.mp4
│
├── results/
│   └── plots/
│       └── training_loss_accuracy.png
│
├── scripts/
│   ├── run_liveness_detection.sh
│   └── train_liveness.sh
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## System Workflow

### 1. Capture Real and Fake Videos

The system records webcam videos for real and fake classes. These videos are later used to build the liveness dataset.

```bash
python src/data_collection/01_get_live_data.py
python src/data_collection/02_get_image.py
```

---

### 2. Extract Face Images

Face regions are extracted from recorded videos using OpenCV DNN-based face detection.

```bash
python src/data_collection/02_get_image.py
```

The extracted faces are saved into dataset folders such as:

```text
live_dataset/
├── real/
└── fake/
```

---

### 3. Train Liveness Detection Model

The CNN-based liveness model is trained on real and fake face images.

```bash
python src/training/03_train_liveness.py
```

Training produces:

- `live.model`
- `lab.pickle`
- training loss/accuracy plot

---

### 4. Collect Face Recognition Dataset

The system captures face samples for known users.

```bash
python src/data_collection/04_face_dataset.py
```

---

### 5. Extract Face Embeddings

OpenFace is used to generate 128-dimensional face embeddings.

```bash
python src/training/05_extract_face.py
```

---

### 6. Train Face Recognition Model

A linear SVM classifier is trained on extracted face embeddings.

```bash
python src/training/06_train_face_model.py
```

---

### 7. Run Real-Time Liveness + Face Recognition

```bash
python src/inference/07_face_liveness.py
```

The system:

1. Detects the face
2. Classifies the face as real or fake
3. If real, performs face recognition
4. Sends serial command to Arduino for access control

---

## Arduino Integration

The Python GUI/inference script communicates with Arduino over serial.

Example:

```python
ser = serial.Serial('COM4', 9600, timeout=1)
ser.write(b'1')  # Real recognized face
ser.write(b'0')  # Fake or rejected face
```

Update the COM port in `src/gui/main.py` according to your computer.

---

## Training Result

The training plot shows liveness model loss and accuracy over 50 epochs. The model converges with high training and validation accuracy, showing that the CNN learned to distinguish real and fake face samples.

Training plot:

```text
results/plots/training_loss_accuracy.png
```

---

## Tools and Libraries

- Python
- OpenCV
- TensorFlow / Keras
- NumPy
- scikit-learn
- imutils
- Tkinter
- Matplotlib
- PySerial
- Arduino IDE

---

## Hardware Used

- Webcam
- Arduino board
- Serial connection between Python application and Arduino
- Optional access-control hardware such as LED, relay, buzzer, or lock mechanism

---

## Skills Demonstrated

- Computer vision
- Deep learning model training
- Real-time face detection
- Anti-spoofing / liveness detection
- Face recognition using embeddings
- SVM classification
- Python GUI development
- Arduino serial communication
- Hardware/software integration
- Access-control system prototyping

---

## Notes

Large model/video files are included in this organized project because they were part of the original project artifacts. For a public GitHub repository, consider using Git LFS or uploading large files as release assets if GitHub file-size limits are exceeded.

---

## Author

Harshitha Ramesh  
M.S. Electrical and Computer Engineering  
California State University, Fresno
