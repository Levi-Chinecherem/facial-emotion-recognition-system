# config.py
# Configuration settings for the emotion detection system

DETECTOR_BACKEND = 'retinaface'  # Options: 'opencv', 'ssd', 'dlib', 'mtcnn', 'retinaface', 'mediapipe', 'yolov8', 'yunet', 'fastmtcnn'
SMOOTHING_WINDOW = 5  # Number of frames to average emotions over
CONFIDENCE_THRESHOLD = 0.6  # Minimum confidence for dominant emotion to display

# config.py
# Configuration settings for the emotion detection system

# DETECTOR_BACKEND = 'opencv'  # Fast backend for real-time
# SMOOTHING_WINDOW = 1  # No smoothing for minimal latency
# CONFIDENCE_THRESHOLD = 0.4  # Low for more detections
# FRAME_SCALE_FACTOR = 0.25  # More aggressive downscaling
# FRAME_SKIP = 5  # Process even fewer frames