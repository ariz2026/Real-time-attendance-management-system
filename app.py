import csv
import os
import re
import threading
from datetime import datetime
from collections import defaultdict

import cv2
import numpy as np
import face_recognition
from flask import (
    Flask, Response, flash, redirect, render_template_string,
    request, send_file, url_for
)
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "change-this-before-deployment")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGES_DIR = os.path.join(BASE_DIR, "Images_Attendance")
CSV_FILE = os.path.join(BASE_DIR, "Attendance.csv")
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}

os.makedirs(IMAGES_DIR, exist_ok=True)
camera = cv2.VideoCapture(0)
camera_lock = threading.Lock()

latest_frame = None
current_detected_name = "Unknown"
known_encodings = []
known_names = []


def ensure_csv():
    if not os.path.exists(CSV_FILE):
        with open(CSV_FILE, "w", newline="", encoding="utf-8") as file:
            csv.writer(file).writerow(["Name", "Date", "Time"])


def load_known_faces():
    encodings, names = [], []
    for filename in sorted(os.listdir(IMAGES_DIR)):
        if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        path = os.path.join(IMAGES_DIR, filename)
        try:
            image = face_recognition.load_image_file(path)
            faces = face_recognition.face_encodings(image)
            if faces:
                encodings.append(faces[0])
                names.append(os.path.splitext(filename)[0])
            else:
                print(f"No face found in {filename}; skipped.")
        except Exception as error:
            print(f"Could not process {filename}: {error}")
    return encodings, names


def refresh_known_faces():
    global known_encodings, known_names
    known_encodings, known_names = load_known_faces()


def parse_attendance():
    ensure_csv()
    records = []
    with open(CSV_FILE, "r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        for row in reader:
            name = (row.get("Name") or "").strip()
            date = (row.get("Date") or "").strip()
            time = (row.get("Time") or "").strip()
            if name and date and time:
                records.append({"name": name, "date": date, "time": time})
    return records


def log_attendance_entry(name):
    today = datetime.now().strftime("%Y-%m-%d")
    now_time = datetime.now().strftime("%H:%M:%S")
    records = parse_attendance()

    already_marked = any(
        row["name"].casefold() == name.casefold() and row["date"] == today
        for row in records
    )
    if already_marked:
        return f"{name} is already marked present today."

    with open(CSV_FILE, "a", newline="", encoding="utf-8") as file:
        csv.writer(file).writerow([name, today, now_time])
    return f"Attendance marked for {name} at {now_time}."


def compute_statistics(records):
    today = datetime.now().strftime("%Y-%m-%d")
    registered = {name.casefold(): name for name in known_names}
    for record in records:
        registered.setdefault(record["name"].casefold(), record["name"])

    all_dates = sorted({record["date"] for record in records})
    student_days = defaultdict(set)
    daily_counts = defaultdict(set)
    student_last = {}

    for record in records:
        key = record["name"].casefold()
        student_days[key].add(record["date"])
        daily_counts[record["date"]].add(key)

        # ISO date + 24-hour time sorts chronologically.
        timestamp = f'{record["date"]} {record["time"]}'
        if key not in student_last or timestamp > student_last[key]:
            student_last[key] = timestamp

    present_today = len(daily_counts[today])
    total_students = len(registered)
    student_stats = []

    for key, display_name in sorted(registered.items(), key=lambda item: item[1].casefold()):
        days_present = len(student_days[key])
        percentage = round(days_present / len(all_dates) * 100, 1) if all_dates else 0.0
        student_stats.append({
            "name": display_name,
            "status": "Present" if key in daily_counts[today] else "Absent",
            "days_present": days_present,
            "total_days": len(all_dates),
            "percentage": percentage,
            "last_seen": student_last.get(key, "Never")
        })

    average = (
        round(sum(item["percentage"] for item in student_stats) / total_students, 1)
        if total_students else 0.0
    )
    trend = [
        {"date": date, "count": len(daily_counts[date])}
        for date in all_dates[-10:]
    ]

    return {
        "total_students": total_students,
        "present_today": present_today,
        "absent_today": max(total_students - present_today, 0),
        "total_sessions": len(all_dates),
        "avg_attendance": average,
        "student_stats": student_stats,
        "daily_trend": trend
    }


def generate_frames():
    global latest_frame, current_detected_name

    while True:
        with camera_lock:
            ok, frame = camera.read()

        if not ok:
            current_detected_name = "Unknown"
            break

        latest_frame = frame.copy()
        display_frame = frame.copy()

        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
        locations = face_recognition.face_locations(rgb_frame)
        encodings = face_recognition.face_encodings(rgb_frame, locations)

        detected_names = []
        for encoding, location in zip(encodings, locations):
            name = "Unknown"
            if known_encodings:
                distances = face_recognition.face_distance(known_encodings, encoding)
                best_index = int(np.argmin(distances))
                matches = face_recognition.compare_faces(
                    known_encodings, encoding, tolerance=0.50
                )
                if matches[best_index]:
                    name = known_names[best_index]
                    detected_names.append(name)

            top, right, bottom, left = [value * 4 for value in location]
            color = (0, 180, 0) if name != "Unknown" else (0, 0, 220)
            cv2.rectangle(display_frame, (left, top), (right, bottom), color, 2)
            cv2.putText(
                display_frame, name, (left, max(top - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2
            )

        # Attendance is NOT automatically recorded here.
        # The button uses the currently recognized registered face.
        current_detected_name = detected_names[0] if len(set(detected_names)) == 1 else "Unknown"

        success, buffer = cv2.imencode(".jpg", display_frame)
        if not success:
            continue

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" +
            buffer.tobytes() + b"\r\n"
        )


def allowed_file(filename):
    return (
        "." in filename and
        filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


@app.route("/")
def index():
    records = parse_attendance()
    stats = compute_statistics(records)
    return render_template_string(
        HTML, records=records, stats=stats,
        detected_name=current_detected_name
    )


@app.route("/video_feed")
def video_feed():
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/mark_attendance", methods=["POST"])
def mark_attendance_route():
    name = current_detected_name
    if name and name != "Unknown":
        message = log_attendance_entry(name)
    else:
        message = (
            "No single registered face detected. Make sure one registered "
            "person is clearly visible in the camera."
        )
    flash(message)
    return redirect(url_for("index"))


@app.route("/register", methods=["POST"])
def register():
    global latest_frame

    name = request.form.get("name", "").strip()
    uploaded = request.files.get("photo")

    if not name:
        flash("Please enter a person's name.")
        return redirect(url_for("index"))

    # Keep a safe, readable filename and prevent path traversal.
    safe_name = secure_filename(name)
    if not safe_name:
        flash("Please use a name containing letters or numbers.")
        return redirect(url_for("index"))

    if uploaded and uploaded.filename:
        if not allowed_file(uploaded.filename):
            flash("Upload a JPG, JPEG, or PNG image.")
            return redirect(url_for("index"))

        try:
            image_bytes = np.frombuffer(uploaded.read(), np.uint8)
            image = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)
            if image is None:
                flash("The uploaded image could not be opened.")
                return redirect(url_for("index"))

            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            if not face_recognition.face_encodings(rgb):
                flash("No clear face was found in that photo. Try another image.")
                return redirect(url_for("index"))

            save_path = os.path.join(IMAGES_DIR, safe_name + ".jpg")
            if not cv2.imwrite(save_path, image):
                flash("Could not save the uploaded photo.")
                return redirect(url_for("index"))
        except Exception as error:
            flash(f"Could not process photo: {error}")
            return redirect(url_for("index"))
    else:
        if latest_frame is None:
            flash("Camera frame is not available. Check your webcam.")
            return redirect(url_for("index"))

        rgb = cv2.cvtColor(latest_frame, cv2.COLOR_BGR2RGB)
        if not face_recognition.face_encodings(rgb):
            flash("No face detected in the current camera frame. Look at the camera and try again.")
            return redirect(url_for("index"))

        save_path = os.path.join(IMAGES_DIR, safe_name + ".jpg")
        if not cv2.imwrite(save_path, latest_frame):
            flash("Could not save the camera photo.")
            return redirect(url_for("index"))

    refresh_known_faces()
    flash(f"{name} has been added successfully.")
    return redirect(url_for("index"))


@app.route("/download_csv")
def download_csv():
    ensure_csv()
    return send_file(CSV_FILE, as_attachment=True, download_name="Attendance.csv")


@app.route("/health")
def health():
    return {
        "status": "ok",
        "camera_open": bool(camera.isOpened()),
        "registered_faces": len(known_names)
    }


HTML = r"""
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Student Attendance Dashboard</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
<style>
*{box-sizing:border-box}
body{margin:0;padding:24px;background:#f3f6fb;color:#172033;font-family:Arial,sans-serif}
.top{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;margin-bottom:18px}
h1{font-size:25px;margin:0}
.actions{display:flex;gap:8px;flex-wrap:wrap}
.btn{display:inline-block;padding:10px 14px;border:0;border-radius:7px;text-decoration:none;cursor:pointer;font-weight:600}
.blue{background:#2563eb;color:white}.green{background:#059669;color:white}.gray{background:#e5e7eb;color:#172033}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(155px,1fr));gap:14px;margin-bottom:18px}
.card{background:white;border-radius:12px;padding:18px;box-shadow:0 2px 9px #17203312}
.metric span{display:block;color:#64748b;font-size:13px;margin-bottom:8px}
.metric strong{font-size:27px;color:#2563eb}
.layout{display:grid;grid-template-columns:minmax(280px,420px) minmax(0,1fr);gap:18px;align-items:start}
.camera{width:100%;display:block;border-radius:8px;background:#111;min-height:180px}
.action-row{display:flex;gap:10px;margin-top:12px}
.action-row form,.action-row button{flex:1}
.action-row .btn{width:100%;min-height:44px}
.tabs{display:flex;gap:8px;flex-wrap:wrap;border-bottom:1px solid #e2e8f0;padding-bottom:12px;margin-bottom:14px}
.tab{border:0;border-radius:7px;padding:9px 12px;cursor:pointer;background:#eaf0f8;font-weight:600}
.tab.active{background:#2563eb;color:white}
.panel-view{display:none}.panel-view.active{display:block}
.search{width:100%;padding:10px;border:1px solid #cbd5e1;border-radius:7px;margin-bottom:12px}
.table-wrap{overflow-x:auto}
table{width:100%;border-collapse:collapse;font-size:14px}
th,td{text-align:left;padding:11px 9px;border-bottom:1px solid #e2e8f0;white-space:nowrap}
th{background:#eff4fb}
.badge{padding:4px 9px;border-radius:20px;font-size:12px;font-weight:700}
.present{background:#d1fae5;color:#065f46}.absent{background:#fee2e2;color:#991b1b}
.bar{height:7px;background:#e5e7eb;border-radius:8px;overflow:hidden;margin-top:5px;min-width:70px}
.fill{height:100%;background:#10b981}
.flash{padding:11px 13px;background:#dbeafe;color:#1e40af;border-radius:8px;margin-bottom:12px}
small,.hint{color:#64748b}
.modal{display:none;position:fixed;inset:0;background:#0008;align-items:center;justify-content:center;z-index:20;padding:15px}
.modal.open{display:flex}
.modal-box{background:white;padding:24px;border-radius:13px;width:420px;max-width:100%;box-shadow:0 10px 30px #0003}
.modal-box label{display:block;font-size:13px;font-weight:700;margin:12px 0 6px}
.modal-box input{width:100%;padding:10px;border:1px solid #cbd5e1;border-radius:7px}
.modal-actions{display:flex;gap:8px;margin-top:18px}
.modal-actions button{flex:1}
@media(max-width:850px){body{padding:14px}.layout{grid-template-columns:1fr}h1{font-size:21px}}
</style>
</head>
<body>
<header class="top">
  <h1>Student Attendance Dashboard</h1>
  <div class="actions">
    <a class="btn gray" href="/">Refresh</a>
    <a class="btn green" href="/download_csv">Download CSV</a>
  </div>
</header>

{% with messages = get_flashed_messages() %}
  {% for message in messages %}<div class="flash">{{ message }}</div>{% endfor %}
{% endwith %}

<section class="cards">
  <div class="card metric"><span>Registered students</span><strong>{{ stats.total_students }}</strong></div>
  <div class="card metric"><span>Present today</span><strong style="color:#059669">{{ stats.present_today }}</strong></div>
  <div class="card metric"><span>Absent today</span><strong style="color:#dc2626">{{ stats.absent_today }}</strong></div>
  <div class="card metric"><span>Average attendance</span><strong>{{ stats.avg_attendance }}%</strong></div>
  <div class="card metric"><span>Total recorded days</span><strong>{{ stats.total_sessions }}</strong></div>
</section>

<div class="layout">
  <section class="card">
    <h2>Live camera</h2>
    <img class="camera" src="{{ url_for('video_feed') }}" alt="Live camera feed">
    <p class="hint">Detected person: <strong id="detectedName">{{ detected_name }}</strong></p>
    <div class="action-row">
      <button class="btn blue" type="button" onclick="openModal()">+ Add People</button>
      <form action="{{ url_for('mark_attendance_route') }}" method="post">
        <button class="btn green" type="submit">Mark Attendance</button>
      </form>
    </div>
    <p class="hint"><small>Attendance is recorded only when you click Mark Attendance. Keep one registered person clearly visible.</small></p>
  </section>

  <section class="card">
    <nav class="tabs">
      <button class="tab active" type="button" onclick="showTab('students',this)">Student statistics</button>
      <button class="tab" type="button" onclick="showTab('charts',this)">Visual charts</button>
      <button class="tab" type="button" onclick="showTab('logs',this)">Full attendance log ({{ records|length }})</button>
    </nav>

    <div id="students" class="panel-view active">
      <input class="search" id="studentSearch" placeholder="Search student..." oninput="filterTable('studentSearch','studentTable')">
      <div class="table-wrap"><table id="studentTable">
        <thead><tr><th>Student</th><th>Today</th><th>Days present</th><th>Attendance %</th><th>Last seen</th></tr></thead>
        <tbody>
        {% for s in stats.student_stats %}
          <tr>
            <td><strong>{{ s.name }}</strong></td>
            <td><span class="badge {{ 'present' if s.status == 'Present' else 'absent' }}">{{ s.status }}</span></td>
            <td>{{ s.days_present }} / {{ s.total_days }}</td>
            <td>{{ s.percentage }}%<div class="bar"><div class="fill" style="width:{{ s.percentage }}%"></div></div></td>
            <td>{{ s.last_seen }}</td>
          </tr>
        {% else %}
          <tr><td colspan="5">No registered students or attendance records yet.</td></tr>
        {% endfor %}
        </tbody>
      </table></div>
    </div>

    <div id="charts" class="panel-view">
      <h3>Attendance percentage by student</h3>
      <canvas id="studentChart"></canvas>
      <h3>Daily attendance trend</h3>
      <canvas id="trendChart"></canvas>
    </div>

    <div id="logs" class="panel-view">
      <input class="search" id="logSearch" placeholder="Search attendance log..." oninput="filterTable('logSearch','logTable')">
      <div class="table-wrap"><table id="logTable">
        <thead><tr><th>Name</th><th>Date</th><th>Time</th></tr></thead>
        <tbody>
        {% for r in records|reverse %}
          <tr><td>{{ r.name }}</td><td>{{ r.date }}</td><td>{{ r.time }}</td></tr>
        {% else %}
          <tr><td colspan="3">No attendance records yet.</td></tr>
        {% endfor %}
        </tbody>
      </table></div>
    </div>
  </section>
</div>

<div id="addModal" class="modal" role="dialog" aria-modal="true" aria-labelledby="modalTitle" onclick="if(event.target===this) closeModal()">
  <div class="modal-box">
    <h2 id="modalTitle" style="margin-top:0">Add New Person</h2>
    <form action="{{ url_for('register') }}" method="post" enctype="multipart/form-data">
      <label for="personName">Person / Student Name</label>
      <input id="personName" type="text" name="name" maxlength="60" placeholder="Enter full name" required>
      <label for="personPhoto">Upload Photo (JPG, JPEG, PNG)</label>
      <input id="personPhoto" type="file" name="photo" accept=".jpg,.jpeg,.png,image/jpeg,image/png">
      <p class="hint"><small>Leave the photo field empty to capture the current webcam frame.</small></p>
      <div class="modal-actions">
        <button class="btn blue" type="submit">Save Person</button>
        <button class="btn gray" type="button" onclick="closeModal()">Cancel</button>
      </div>
    </form>
  </div>
</div>

<script>
function openModal() {
  document.getElementById('addModal').classList.add('open');
  document.getElementById('personName').focus();
}
function closeModal() {
  document.getElementById('addModal').classList.remove('open');
}
function showTab(id, button) {
  document.querySelectorAll('.panel-view').forEach(panel => panel.classList.remove('active'));
  document.querySelectorAll('.tab').forEach(tab => tab.classList.remove('active'));
  document.getElementById(id).classList.add('active');
  button.classList.add('active');
}
function filterTable(inputId, tableId) {
  const query = document.getElementById(inputId).value.toLowerCase();
  document.querySelectorAll('#' + tableId + ' tbody tr').forEach(row => {
    row.style.display = row.textContent.toLowerCase().includes(query) ? '' : 'none';
  });
}
const studentNames = {{ stats.student_stats|map(attribute='name')|list|tojson }};
const studentPercentages = {{ stats.student_stats|map(attribute='percentage')|list|tojson }};
const trendDates = {{ stats.daily_trend|map(attribute='date')|list|tojson }};
const trendCounts = {{ stats.daily_trend|map(attribute='count')|list|tojson }};

new Chart(document.getElementById('studentChart'), {
  type: 'bar',
  data: {labels: studentNames, datasets: [{label: 'Attendance %', data: studentPercentages}]},
  options: {responsive: true, scales: {y: {beginAtZero: true, max: 100}}}
});
new Chart(document.getElementById('trendChart'), {
  type: 'line',
  data: {labels: trendDates, datasets: [{label: 'Students present', data: trendCounts, tension: 0.25}]},
  options: {responsive: true, scales: {y: {beginAtZero: true, ticks: {precision: 0}}}}
});
</script>
</body>
</html>
"""


if __name__ == "__main__":
    ensure_csv()
    refresh_known_faces()
    if not camera.isOpened():
        print("WARNING: Webcam could not be opened. Check permissions or camera index.")
    print("Open http://127.0.0.1:3000 in your browser.")
    app.run(host="0.0.0.0", port=3000, debug=False, threaded=True)
