# Real-Time Face Recognition Attendance Management System

A Python-based real-time attendance tracking system using OpenCV and `face_recognition` (`dlib`). The application captures faces via webcam, registers users into a local image dataset, detects and recognizes faces in real time, and logs attendance timestamps automatically into a CSV file.

## Features
- **Webcam Face Registration:** Capture and save new user face images directly via webcam (`register_face.py`).
- **Real-Time Face Recognition:** Detect and identify registered faces from a live webcam feed (`AttendanceProject.py`).
- **Automated CSV Logging:** Automatically records recognized names along with date/time stamps in `Attendance.csv`.
- **Attendance Viewer:** View logged attendance records directly from the terminal (`view_attendance.py`).

## Project Structure
```text
Real-time-attendance-management-system/
├── Images_Attendance/       # Stores registered face images (e.g., Name.jpg)
├── Attendance.csv           # Generated CSV file storing attendance records
├── register_face.py         # Script to register a new person via webcam
├── AttendanceProject.py     # Main script for live face recognition & logging
├── view_attendance.py       # Script to display recorded attendance logs
├── main.py                  # Standalone two-image face comparison test script
├── requirements.txt         # Project dependencies
└── README.md                # Project documentation
```

## Prerequisites
- **Python 3.10 – 3.12** (64-bit recommended)
- A working **webcam**
- *(Optional on Windows)* **Microsoft C++ Build Tools** if installing `dlib` from source instead of using prebuilt binaries (`dlib-bin`).

## Installation & Setup

### 1. Clone the Repository
```bash
git clone https://github.com
cd Real-time-attendance-management-system
```

### 2. Create & Activate a Virtual Environment
**Windows (PowerShell):**
```powershell
py -m venv venv
.\venv\Scripts\Activate
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

> **Windows Note (`dlib` installation):** If `pip install -r requirements.txt` fails while building `dlib` due to missing Visual Studio C++ Build Tools, install the precompiled wheel instead:
> ```powershell
> pip install numpy opencv-python face_recognition dlib-bin
> ```

## Usage

### Step 1: Register a Face
Before starting live attendance tracking, add at least one face to `Images_Attendance/` by running:
```bash
python register_face.py
```
Follow the on-screen prompts to enter the person's name and capture their photo. *(Alternatively, place clear, front-facing photos named `PersonName.jpg` directly inside the `Images_Attendance/` folder.)*

### Step 2: Run Real-Time Attendance
Start the webcam recognition system:
```bash
python AttendanceProject.py
```
When a registered face appears on camera, their name and timestamp are logged to `Attendance.csv`. Press **`q`** (or **`Esc`**) to stop the webcam feed.

### Step 3: View Attendance Records
To inspect the logged attendance entries:
```bash
python view_attendance.py
```
Or open `Attendance.csv` in Excel, VS Code, or any spreadsheet viewer.

## Troubleshooting
- **`No faces found in "Images_Attendance"`:** Run `python register_face.py` first so the system has reference faces to compare against.
- **Webcam does not open:** Ensure no other application (Zoom, Teams, Camera app) is currently using the webcam.
- **`main.py` FileNotFoundError:** `main.py` is a sample two-image comparison script; update its image paths to match existing files in `Images_Attendance/`, or use `AttendanceProject.py` for live attendance.
