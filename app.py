import os
import csv
from datetime import datetime
import cv2
import numpy as np
import face_recognition
from flask import Flask, render_template_string, Response, request, redirect, url_for

app = Flask(__name__)

IMAGES_DIR = "Images_Attendance"
CSV_FILE = "Attendance.csv"
os.makedirs(IMAGES_DIR, exist_ok=True)

if not os.path.exists(CSV_FILE):
    with open(CSV_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Name", "Date", "Time"])

camera = cv2.VideoCapture(0)
latest_frame = None

def load_known_faces():
    encodings = []
    names = []
    for filename in os.listdir(IMAGES_DIR):
        if filename.lower().endswith((".png", ".jpg", ".jpeg")):
            path = os.path.join(IMAGES_DIR, filename)
            img = face_recognition.load_image_file(path)
            face_encs = face_recognition.face_encodings(img)
            if face_encs:
                encodings.append(face_encs[0])
                names.append(os.path.splitext(filename)[0])
    return encodings, names

known_encodings, known_names = load_known_faces()

def mark_attendance(name):
    today = datetime.now().strftime("%Y-%m-%d")
    now_time = datetime.now().strftime("%H:%M:%S")
    already_marked = False

    if os.path.exists(CSV_FILE):
        with open(CSV_FILE, "r", newline="") as f:
            reader = csv.reader(f)
            for row in reader:
                if len(row) >= 2 and row[0] == name and row[1] == today:
                    already_marked = True
                    break

    if not already_marked:
        with open(CSV_FILE, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([name, today, now_time])

def generate_frames():
    global latest_frame
    while True:
        success, frame = camera.read()
        if not success:
            break
        latest_frame = frame.copy()

        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        face_locations = face_recognition.face_locations(rgb_small)
        face_encodings = face_recognition.face_encodings(rgb_small, face_locations)

        for encode_face, face_loc in zip(face_encodings, face_locations):
            name = "Unknown"
            if known_encodings:
                matches = face_recognition.compare_faces(known_encodings, encode_face)
                face_dist = face_recognition.face_distance(known_encodings, encode_face)
                best_match_index = np.argmin(face_dist)
                if matches[best_match_index]:
                    name = known_names[best_match_index]
                    mark_attendance(name)

            top, right, bottom, left = [v * 4 for v in face_loc]
            color = (0, 200, 0) if name != "Unknown" else (0, 0, 255)
            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            cv2.putText(frame, name, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        ret, buffer = cv2.imencode(".jpg", frame)
        frame_bytes = buffer.tobytes()
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n")

HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>Face Recognition Attendance</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 30px; background: #f4f6f8; }
        .container { display: flex; gap: 30px; flex-wrap: wrap; }
        .card { background: white; padding: 20px; border-radius: 8px; box-shadow: 0 2px 6px rgba(0,0,0,0.1); }
        img { border-radius: 6px; max-width: 100%; }
        table { width: 100%; border-collapse: collapse; margin-top: 10px; }
        th, td { border: 1px solid #ddd; padding: 8px; text-align: left; }
        th { background: #007bff; color: white; }
        input, button { padding: 8px 12px; margin-top: 8px; }
    </style>
</head>
<body>
    <h1>Real-Time Face Recognition Attendance System</h1>
    <div class="container">
        <div class="card">
            <h2>Live Camera</h2>
            <img src="{{ url_for('video_feed') }}" width="600">
            <form action="/register" method="post">
                <h3>Register Current Face</h3>
                <input type="text" name="name" placeholder="Enter Name" required>
                <button type="submit">Capture & Save Face</button>
            </form>
        </div>
        <div class="card" style="min-width: 320px;">
            <h2>Attendance Log (<a href="/">Refresh</a>)</h2>
            <table>
                <tr><th>Name</th><th>Date</th><th>Time</th></tr>
                {% for row in records %}
                <tr><td>{{ row[0] }}</td><td>{{ row[1] }}</td><td>{{ row[2] }}</td></tr>
                {% endfor %}
            </table>
        </div>
    </div>
</body>
</html>
"""

@app.route("/")
def index():
    records = []
    if os.path.exists(CSV_FILE):
        with open(CSV_FILE, "r", newline="") as f:
            reader = list(csv.reader(f))
            records = reader[1:] if len(reader) > 1 else []
    return render_template_string(HTML_TEMPLATE, records=records)

@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/register", methods=["POST"])
def register():
    global known_encodings, known_names
    name = request.form.get("name", "").strip()
    if name and latest_frame is not None:
        save_path = os.path.join(IMAGES_DIR, f"{name}.jpg")
        cv2.imwrite(save_path, latest_frame)
        known_encodings, known_names = load_known_faces()
    return redirect(url_for("index"))

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=3000, debug=False)
