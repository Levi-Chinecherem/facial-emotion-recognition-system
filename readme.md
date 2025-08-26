# Facial Emotion Detection System Overview

## 1. Introduction
The Facial Emotion Detection System is a Python-based application designed to detect and classify human emotions from facial expressions in real-time using a webcam. It leverages deep learning models to identify emotions such as happy, sad, angry, surprise, fear, disgust, and neutral. The system is optimized for performance, aiming to provide a smooth, real-time experience while utilizing GPU acceleration for efficiency. The modular design ensures maintainability and extensibility.

This system is ideal for applications in human-computer interaction, psychological research, or user experience analysis, where understanding emotional responses is valuable.

## 2. System Architecture
The system is composed of four main Python files, each serving a distinct purpose:

- **`config.py`**: Stores configuration parameters such as the face detection backend, smoothing window, confidence threshold, frame scaling factor, and frame skip rate. These settings allow fine-tuning for performance and accuracy.
- **`emotion_detector.py`**: Contains the `EmotionDetector` class, which handles the core emotion detection logic using the `deepface` library. It preloads the emotion model and processes frames to detect emotions and face regions.
- **`main.py`**: Implements the webcam capture, frame processing, and display logic, called by the entry point script.
- **`run.py`**: The single entry point to execute the system. It initializes and runs the application by invoking `main.py`.

### Key Features
- **Real-Time Processing**: Analyzes webcam feed to detect emotions with minimal latency.
- **GPU Acceleration**: Utilizes NVIDIA GPU (e.g., RTX A2000) with CUDA 12.3 and cuDNN 9.0 for faster processing.
- **Lightweight Backend**: Uses OpenCV’s face detection for speed, with options for other backends (e.g., SSD).
- **Configurable Parameters**: Allows adjustment of frame scaling, skipping, and smoothing for performance tuning.
- **Error Handling**: Gracefully handles cases where no face is detected or errors occur.

## 3. Requirements
### Hardware
- **Webcam**: Required for real-time video input.
- **NVIDIA GPU**: Recommended (e.g., RTX A2000) for optimal performance.
- **CPU**: Fallback option if GPU is unavailable, but slower.

### Software
- **Operating System**: Ubuntu 22.04 or 24.04 (tested on Noble Numbat).
- **Python**: Version 3.10 or higher.
- **Dependencies**:
  - `tensorflow==2.19.0` (for deep learning and GPU support)
  - `nvidia-cudnn-cu12==9.0.0.312` (for GPU acceleration)
  - `opencv-python` (for webcam capture and image processing)
  - `deepface` (for emotion detection)
- **CUDA and cuDNN**:
  - CUDA Toolkit 12.3
  - cuDNN 9.0

## 4. Installation
Follow these steps to set up the system in a Python virtual environment.

### Step 1: Set Up CUDA and cuDNN
1. **Install CUDA Toolkit 12.3**:
   ```bash
   wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-ubuntu2204.pin
   sudo mv cuda-ubuntu2204.pin /etc/apt/preferences.d/cuda-repository-pin-600
   wget https://developer.download.nvidia.com/compute/cuda/12.3.0/local_installers/cuda-repo-ubuntu2204-12-3-local_12.3.0-545.23.06-1_amd64.deb
   sudo dpkg -i cuda-repo-ubuntu2204-12-3-local_12.3.0-545.23.06-1_amd64.deb
   sudo cp /var/cuda-repo-ubuntu2204-12-3-local/cuda-*-keyring.gpg /usr/share/keyrings/
   sudo apt-get update
   sudo apt-get install -y cuda-toolkit-12-3
   ```
   Verify:
   ```bash
   nvcc --version
   ```

2. **Install cuDNN 9.0**:
   ```bash
   source .venv/bin/activate
   pip install nvidia-cudnn-cu12==9.0.0.312
   ```

3. **Set Environment Variables**:
   Add to `~/.bashrc`:
   ```bash
   echo 'export PATH=/usr/local/cuda-12.3/bin:$PATH' >> ~/.bashrc
   echo 'export LD_LIBRARY_PATH=/usr/local/cuda-12.3/lib64:$LD_LIBRARY_PATH' >> ~/.bashrc
   echo 'export TF_ENABLE_ONEDNN_OPTS=0' >> ~/.bashrc
   source ~/.bashrc
   ```
   Verify:
   ```bash
   echo $PATH | grep cuda
   echo $LD_LIBRARY_PATH | grep cuda
   echo $TF_ENABLE_ONEDNN_OPTS
   ```

### Step 2: Install Python Dependencies
```bash
source .venv/bin/activate
pip install tensorflow==2.19.0 opencv-python deepface nvidia-cudnn-cu12==9.0.0.312
```

### Step 3: Verify GPU Support
```python
import tensorflow as tf
print("Num GPUs Available: ", len(tf.config.list_physical_devices('GPU')))
print("GPU Device: ", tf.config.list_physical_devices('GPU'))
```
Expect: `[PhysicalDevice(name='/physical_device:GPU:0', device_type='GPU')]`.

### Step 4: Place Code Files
- Save `config.py`, `emotion_detector.py`, `main.py`, and `run.py` in your project directory (e.g., `~/Developments/student projects/facial-emotion-detector`).

## 5. Usage
1. **Run the Script**:
   ```bash
   source .venv/bin/activate
   python run.py
   ```

2. **Interaction**:
   - The webcam feed opens, displaying a bounding box around detected faces and the dominant emotion (e.g., "Emotion: happy").
   - If no face is detected, "No face detected" is shown.
   - Press `q` to exit.

3. **Output**:
   - Console shows GPU availability (e.g., `GPUs Available: [PhysicalDevice(...)]`).
   - Video feed shows real-time emotion labels and face rectangles.

## 6. Configuration
Edit `config.py` to tune performance:
- **DETECTOR_BACKEND**: Set to `opencv` (fastest) or `ssd` (balanced).
- **SMOOTHING_WINDOW**: Set to `1` for minimal latency (no smoothing).
- **CONFIDENCE_THRESHOLD**: Set to `0.4` for more detections (adjust to `0.6` for stricter).
- **FRAME_SCALE_FACTOR**: Set to `0.25` for aggressive downscaling (increase to `0.5` for better quality).
- **FRAME_SKIP**: Set to `5` to process fewer frames (reduce to `3` for smoother updates).

Example:
```python
DETECTOR_BACKEND = 'opencv'
SMOOTHING_WINDOW = 1
CONFIDENCE_THRESHOLD = 0.4
FRAME_SCALE_FACTOR = 0.25
FRAME_SKIP = 5
```

## 7. Performance Optimization
The system is optimized for real-time performance, especially with GPU support:
- **GPU Acceleration**: Uses CUDA 12.3 and cuDNN 9.0 to leverage your NVIDIA RTX A2000.
- **Frame Downscaling**: Reduces resolution (`FRAME_SCALE_FACTOR=0.25`) for faster processing.
- **Frame Skipping**: Processes every 5th frame (`FRAME_SKIP=5`) to reduce load.
- **Lightweight Backend**: OpenCV backend minimizes detection time.
- **Model Preloading**: Loads the DeepFace emotion model once at startup.

If lag persists:
- Increase `FRAME_SKIP` to `6`.
- Reduce `FRAME_SCALE_FACTOR` to `0.2`.
- Switch to `ssd` backend for a balance of speed and accuracy.

## 8. Troubleshooting
- **GPU Not Detected**:
  - Check `nvcc --version` for CUDA 12.3.
  - Verify cuDNN with `pip show nvidia-cudnn-cu12`.
  - Run `nvidia-smi` while the script runs to confirm Python GPU usage.
  - Reinstall in a fresh virtual environment:
    ```bash
    python -m venv fresh_venv
    source fresh_venv/bin/activate
    pip install tensorflow==2.19.0 nvidia-cudnn-cu12==9.0.0.312 opencv-python deepface
    ```

- **Lag or Slow Performance**:
  - Ensure GPU is used (check `run.py` output).
  - Adjust `FRAME_SCALE_FACTOR` and `FRAME_SKIP` in `config.py`.
  - Try `ssd` backend: `DETECTOR_BACKEND = 'ssd'`.

- **Repository Errors**:
  - Remove broken repositories:
    ```bash
    sudo rm /etc/apt/sources.list.d/docker.list
    sudo rm /etc/apt/sources.list.d/*ookla*.list
    sudo apt-get update
    ```

- **CUDA Installation Fails**:
  - If `libtinfo5` error occurs, install `libtinfo6`:
    ```bash
    sudo apt-get install -y libtinfo6
    sudo apt-get install -y cuda-toolkit-12-3
    ```
  - Or use the `runfile` installer:
    ```bash
    wget https://developer.download.nvidia.com/compute/cuda/12.3.0/local_installers/cuda_12.3.0_545.23.06_linux.run
    sudo sh cuda_12.3.0_545.23.06_linux.run
    ```

## 9. Future Improvements
- **Alternative Library**: Switch to `fer` (Facial Expression Recognition) for potentially faster performance.
- **Emotion Probability Chart**: Add a bar chart to visualize emotion probabilities.
- **Multi-Face Support**: Extend to detect emotions for multiple faces in a frame.
- **Image Processing**: Add support for analyzing static images or video files.
- **Model Optimization**: Fine-tune the DeepFace model or use a lighter custom model for embedded devices.

## 10. Contact
For issues or feature requests, please contact the developer or open an issue on the project repository (if applicable).
