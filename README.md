# Face Recognition Attendance System

A Python attendance tracker built with OpenCV, `face_recognition` (`dlib`), and Flask. It detects faces via webcam, registers students, logs timestamps to a CSV file, and displays live attendance analytics on a local web dashboard.

## Features
- **Localhost Web Dashboard (`app.py`):** Streams live webcam detection, registers new faces from the browser, and displays student-wise attendance percentages, KPI summary cards, and interactive charts at `http://localhost:3000`.
- **CLI Face Registration (`register_face.py`):** Captures and saves student face photos directly from the terminal.
- **CLI Live Tracking (`AttendanceProject.py`):** Runs standalone OpenCV webcam recognition and writes entries to `Attendance.csv`.
- **Log Viewer (`view_attendance.py`):** Prints recorded attendance logs in the terminal.

## Setup & Installation

### 1. Clone and Create a Virtual Environment
```powershell
git clone https://github.com
cd Real-time-attendance-management-system
py -m venv venv
.\venv\Scripts\Activate
```

### 2. Install Dependencies
```powershell
pip install -r requirements.txt
```
*(On Windows, if `dlib` fails to compile without C++ Build Tools, run `pip install numpy opencv-python face_recognition dlib-bin flask`.)*

## Running the Project

### Option A: Web Dashboard (Recommended)
Start the Flask server:
```powershell
python app.py
```
Open **`http://localhost:3000`** in your browser to view the live camera, register faces, and inspect student attendance statistics.

### Option B: Command-Line Scripts
1. **Register a student:** `python register_face.py`
2. **Start tracking:** `python AttendanceProject.py` (press `q` to quit)
3. **View logs:** `python view_attendance.py`
