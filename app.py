import cv2
import face_recognition
import numpy as np
import os
import csv
from datetime import datetime
from flask import Flask, render_template, Response, jsonify, send_file, request

app = Flask(__name__)

# Load known faces from directory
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
                print(f"Loaded {filename}")
            else:
                print(f"Could not find a face in {filename}")

    return known_face_encodings, known_face_names

# Globals
KNOWN_FACES_DIR = "known_faces"
known_face_encodings, known_face_names = load_known_faces(KNOWN_FACES_DIR)
attendance_file = 'attendance.csv'

# Dictionary to keep daily attendance in memory and avoid reading CSV on every frame
# Format: {'15-Mar-2026': {'Alice', 'Bob'}}
daily_cache = {}

if not os.path.isfile(attendance_file):
    with open(attendance_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Name', 'Date', 'Time', 'Status'])

def mark_attendance(name):
    now = datetime.now()
    date_str = now.strftime('%d-%b-%Y')
    time_str = now.strftime('%I:%M:%S %p')
    
    if now.hour >= 10:
        status = "Late"
    else:
        status = "On Time"

    # Initialize daily set if date changes or first time
    if date_str not in daily_cache:
        daily_cache.clear() # Clear older days
        daily_cache[date_str] = set()
        
        # Prepopulate from CSV to handle app restarts
        if os.path.exists(attendance_file):
            with open(attendance_file, 'r', newline='') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    if row['Date'] == date_str:
                        daily_cache[date_str].add(row['Name'])

    # If the student hasn't been marked today, write to CSV
    if name not in daily_cache[date_str]:
        with open(attendance_file, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([name, date_str, time_str, status])
        print(f"Attendance marked for: {name} | Status: {status}")
        daily_cache[date_str].add(name)

def generate_frames():
    video_capture = cv2.VideoCapture(0)

    while True:
        success, frame = video_capture.read()
        if not success:
            break
        else:
            small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
            # OpenCV is BGR, face_recognition expects RGB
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

                # Process multiple faces simultaneously
                if name != "Unknown":
                    mark_attendance(name)

            for (top, right, bottom, left), name in zip(face_locations, face_names):
                top *= 4; right *= 4; bottom *= 4; left *= 4
                
                color = (40, 226, 126) if name != "Unknown" else (60, 60, 255)
                
                cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
                cv2.rectangle(frame, (left, bottom - 35), (right, bottom), color, cv2.FILLED)
                cv2.putText(frame, name, (left + 6, bottom - 6), cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 255), 1)

            cv2.putText(frame, f"Faces: {len(face_locations)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            ret, buffer = cv2.imencode('.jpg', frame)
            frame_bytes = buffer.tobytes()

            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/attendance')
def get_attendance():
    records = []
    if os.path.exists(attendance_file):
        with open(attendance_file, 'r', newline='') as f:
            reader = csv.DictReader(f)
            records = [row for row in reader]
    # Reverse so newest scans show at top
    return jsonify(records[::-1])

@app.route('/download')
def download_file():
    if os.path.exists(attendance_file):
        return send_file(attendance_file, as_attachment=True, download_name="VisionScanner_Attendance.csv")
    return "File not found", 404

@app.route('/shutdown', methods=['POST'])
def shutdown():
    # Attempt to cleanly shutdown the Flask Werkzeug server
    func = request.environ.get('werkzeug.server.shutdown')
    if func is None:
        # Fallback for newer Flask/Werkzeug versions or other WSGI servers
        os._exit(0)
    func()
    return 'Server shutting down...'

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
