# emotion_detector.py
# Contains the EmotionDetector class for handling emotion detection logic

from collections import deque
from statistics import mode
import cv2
from deepface import DeepFace
from config import DETECTOR_BACKEND, SMOOTHING_WINDOW, CONFIDENCE_THRESHOLD

class EmotionDetector:
    def __init__(self):
        self.emotion_history = deque(maxlen=SMOOTHING_WINDOW)
        self.model = DeepFace.build_model("Emotion")
    
    def detect_emotion(self, frame):
        try:
            result = DeepFace.analyze(
                frame,
                actions=['emotion'],
                enforce_detection=False,
                detector_backend=DETECTOR_BACKEND,
                prog_bar=False,
                models={'emotion': self.model}
            )
            
            emotions = result[0]['emotion']
            dominant_emotion = result[0]['dominant_emotion']
            confidence = emotions[dominant_emotion] / 100.0
            
            if confidence >= CONFIDENCE_THRESHOLD:
                self.emotion_history.append(dominant_emotion)
            
            smoothed_emotion = mode(self.emotion_history) if self.emotion_history else dominant_emotion
            face_region = result[0]['region']
            
            return smoothed_emotion, face_region
        
        except ValueError:
            return None, None
        except Exception as e:
            print(f"Error in emotion detection: {e}")
            return None, None