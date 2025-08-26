import cv2
from deepface import DeepFace
import numpy as np

def detect_emotion():
    # Initialize webcam
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return
    
    while True:
        # Capture frame-by-frame
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read frame.")
            break
        
        try:
            # Analyze the frame for emotion using DeepFace
            result = DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False)
            
            # Get the dominant emotion
            emotion = result[0]['dominant_emotion']
            
            # Draw the emotion text on the frame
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
            
            # Draw a rectangle around the detected face
            face_location = result[0]['region']
            x, y, w, h = face_location['x'], face_location['y'], face_location['w'], face_location['h']
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
            
        except Exception as e:
            print(f"Error in emotion detection: {e}")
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
        
        # Display the frame
        cv2.imshow('Facial Emotion Detection', frame)
        
        # Break the loop on 'q' key press
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Release the webcam and close windows
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    detect_emotion()