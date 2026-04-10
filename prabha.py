import cv2
import face_recognition
import numpy as np
import os
import csv
from datetime import datetime

# Function to load known faces from a directory
def load_known_faces(known_faces_dir):
    known_face_encodings = []
    known_face_names = []

    if not os.path.exists(known_faces_dir):
        os.makedirs(known_faces_dir)
        print(f"Created '{known_faces_dir}' directory. Please add images (e.g., 'PersonName.jpg').")
        return known_face_encodings, known_face_names

    for filename in os.listdir(known_faces_dir):
        if filename.endswith((".jpg", ".png", ".jpeg")):
            path = os.path.join(known_faces_dir, filename)
            image = face_recognition.load_image_file(path)
            encoding = face_recognition.face_encodings(image)
            
            if len(encoding) > 0:
                known_face_encodings.append(encoding[0])
                known_face_names.append(os.path.splitext(filename)[0])
                print(f"Loaded: {filename}")
            else:
                print(f"Could not find a face in {filename}")

    return known_face_encodings, known_face_names

# UPDATED: Function to mark attendance with Late logic
def mark_attendance(name):
    filename = 'attendance.csv'
    now = datetime.now()
    
    # Better formatting for Excel
    date_str = now.strftime('%d-%b-%Y')  # e.g., 15-Mar-2026
    time_str = now.strftime('%I:%M:%S %p') # e.g., 10:05:22 AM
    
    # LATE LOGIC: Check if current time is 10:00 AM or later
    # now.hour is in 24-hour format (10 = 10 AM, 13 = 1 PM)
    if now.hour >= 10:
        status = "Late"
    else:
        status = "On Time"

    file_exists = os.path.isfile(filename)
    
    with open(filename, 'a', newline='') as f:
        writer = csv.writer(f)
        # Added 'Status' to the header
        if not file_exists:
            writer.writerow(['Name', 'Date', 'Time', 'Status'])
        
        writer.writerow([name, date_str, time_str, status])
    
    print(f"Attendance marked for: {name} | Status: {status}")

def main():
    known_faces_dir = "known_faces"
    known_face_encodings, known_face_names = load_known_faces(known_faces_dir)

    video_capture = cv2.VideoCapture(0)

    if not video_capture.isOpened():
        print("Error: Could not open video stream.")
        return

    print("Smart Attendance System Started...")
    print("Rules: After 10:00 AM, students are marked LATE.")
    print("Press 'q' to quit.")

    already_marked = set()

    while True:
        ret, frame = video_capture.read()
        if not ret:
            break

        # Resize for speed
        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        face_locations = face_recognition.face_locations(rgb_small_frame)
        face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

        face_names = []
        for face_encoding in face_encodings:
            matches = face_recognition.compare_faces(known_face_encodings, face_encoding)
            name = "Unknown"

            face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
            if len(face_distances) > 0:
                best_match_index = np.argmin(face_distances)
                if matches[best_match_index]:
                    name = known_face_names[best_match_index]

            face_names.append(name)

            if name != "Unknown" and name not in already_marked:
                mark_attendance(name)
                already_marked.add(name)

        # Draw results on the original frame
        for (top, right, bottom, left), name in zip(face_locations, face_names):
            top *= 4; right *= 4; bottom *= 4; left *= 4 # Scale back up

            # Change box color based on name (Green for recognized, Red for Unknown)
            color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)

            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            cv2.rectangle(frame, (left, bottom - 35), (right, bottom), color, cv2.FILLED)
            cv2.putText(frame, name, (left + 6, bottom - 6), cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 255), 1)

        cv2.putText(frame, f"Faces: {len(face_locations)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow('Attendance System', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    video_capture.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()