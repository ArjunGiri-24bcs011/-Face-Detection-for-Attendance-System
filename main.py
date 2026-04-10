import cv2
import os
import numpy as np
import pandas as pd
from datetime import datetime

# Setup paths
KNOWN_FACES_DIR = 'known_faces'
ATTENDANCE_DIR = 'attendance'
os.makedirs(KNOWN_FACES_DIR, exist_ok=True)
os.makedirs(ATTENDANCE_DIR, exist_ok=True)

# OpenCV's Haar Cascade for Face Detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# OpenCV's LBPH Face Recognizer
recognizer = cv2.face.LBPHFaceRecognizer_create()

# Dictionary to map label ID to student name
label_map = {}

def get_images_and_labels():
    face_samples = []
    ids = []
    
    current_id = 0
    
    for _file in os.listdir(KNOWN_FACES_DIR):
        if _file.endswith(('jpg', 'jpeg', 'png')):
            name = os.path.splitext(_file)[0]
            if name not in label_map.values():
                label_map[current_id] = name
            
            # Since a user provides just 1 image initially, LBPH might need a few variations.
            # But we can try with just one image or perform data augmentation if needed later.
            img_path = os.path.join(KNOWN_FACES_DIR, _file)
            img = cv2.imread(img_path)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)
            for (x, y, w, h) in faces:
                face_samples.append(gray[y:y+h, x:x+w])
                ids.append(current_id)
            
            current_id += 1
            
    return face_samples, ids

def mark_attendance(name):
    timestamp = datetime.now()
    date_str = timestamp.strftime('%Y-%m-%d')
    time_str = timestamp.strftime('%H:%M:%S')
    
    file_path = os.path.join(ATTENDANCE_DIR, f'Attendance_{date_str}.csv')
    
    if not os.path.isfile(file_path):
        with open(file_path, 'w') as f:
            f.write("Name,Date,Time\n")
            
    # Read existing entries to prevent duplication for the day
    df = pd.read_csv(file_path)
    if name not in df['Name'].values:
        with open(file_path, 'a') as f:
            f.write(f'{name},{date_str},{time_str}\n')
        print(f"Recorded attendance for {name}")

def train_model():
    print("Loading known faces and training recognizer...")
    faces, ids = get_images_and_labels()
    if len(faces) == 0:
        print("Note: No known faces found. Please add images to 'known_faces/' directory.")
        return False
    recognizer.train(faces, np.array(ids))
    print("Training complete.")
    return True

def start_camera():
    cap = cv2.VideoCapture(0)
    print("Starting webcam. Press 'q' to quit.")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break
            
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(30, 30))
        
        for (x, y, w, h) in faces:
            # Predict the face
            # We crop the face area first
            roi_gray = gray[y:y+h, x:x+w]
            
            # Predict returns label and confidence (distance) -> 0 is exact match
            id_, confidence = recognizer.predict(roi_gray)
            
            # Usually, lower confidence number means better match in LBPH. < 100 is generally a match.
            if confidence < 70:
                name = label_map.get(id_, "Unknown")
                match_text = f"{name} ({round(100 - confidence)}%)"
                mark_attendance(name)
            else:
                name = "Unknown"
                match_text = name
                
            # Draw rectangle and put text
            color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.putText(frame, match_text, (x+5, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
            
        cv2.imshow('Face Attendance System', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    is_trained = train_model()
    if is_trained:
        start_camera()
