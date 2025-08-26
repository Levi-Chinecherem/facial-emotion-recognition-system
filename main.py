# main.py
# Main script to run the facial emotion detection system

import cv2
import tensorflow as tf
from emotion_detector import EmotionDetector
from config import FRAME_SCALE_FACTOR, FRAME_SKIP

def main():
    # Verify GPU
    gpus = tf.config.list_physical_devices('GPU')
    print(f"GPUs Available: {gpus}")
    if not gpus:
        print("Warning: Running on CPU, performance may be slower.")
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return
    
    detector = EmotionDetector()
    frame_count = 0
    last_result = (None, None)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read frame.")
            break
        
        small_frame = cv2.resize(frame, (0, 0), fx=FRAME_SCALE_FACTOR, fy=FRAME_SCALE_FACTOR)
        
        frame_count += 1
        if frame_count % FRAME_SKIP == 0:
            emotion, face_region = detector.detect_emotion(small_frame)
            last_result = (emotion, face_region)
        else:
            emotion, face_region = last_result
        
        if emotion and face_region:
            x, y, w, h = [int(v / FRAME_SCALE_FACTOR) for v in [
                face_region['x'], face_region['y'], face_region['w'], face_region['h']
            ]]
            cv2.putText(
                frame,
                f"Emotion: {emotion}",
                (50, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2,
                cv2.LINE_AA
            )
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
        else:
            cv2.putText(
                frame,
                "No face detected",
                (50, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2,
                cv2.LINE_AA
            )
        
        cv2.imshow('Facial Emotion Detection', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()