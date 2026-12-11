"""Live webcam face-recognition attendance system.

Run:   python AttendanceProject.py
Quit:  press Q or Enter in the video window.
"""
import csv
import os
from datetime import datetime

import cv2
import face_recognition
import numpy as np

IMAGES_PATH = 'Images_Attendance'
ATTENDANCE_FILE = 'Attendance.csv'
TOLERANCE = 0.50      # lower = stricter matching
SCALE = 0.25          # frames are shrunk for speed
VALID_EXT = ('.jpg', '.jpeg', '.png')


def load_known_faces(path):
    """Return (encodings, names) for every image that contains a face."""
    encodings, names = [], []
    if not os.path.isdir(path):
        os.makedirs(path)
    for fname in sorted(os.listdir(path)):
        if not fname.lower().endswith(VALID_EXT):
            continue
        img = cv2.imread(os.path.join(path, fname))
        if img is None:
            print(f'[skip] cannot read {fname}')
            continue
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        found = face_recognition.face_encodings(rgb)
        if not found:
            print(f'[skip] no face found in {fname}')
            continue
        encodings.append(found[0])
        names.append(os.path.splitext(fname)[0].upper())
    return encodings, names


def ensure_csv():
    if not os.path.exists(ATTENDANCE_FILE) or os.path.getsize(ATTENDANCE_FILE) == 0:
        with open(ATTENDANCE_FILE, 'w', newline='') as f:
            csv.writer(f).writerow(['Name', 'Time', 'Date'])


def mark_attendance(name):
    """Write a row once per person per day. Returns True if newly marked."""
    ensure_csv()
    now = datetime.now()
    today = now.strftime('%d/%m/%Y')
    with open(ATTENDANCE_FILE, newline='') as f:
        for row in csv.reader(f):
            if len(row) >= 3 and row[0] == name and row[2] == today:
                return False
    with open(ATTENDANCE_FILE, 'a', newline='') as f:
        csv.writer(f).writerow([name, now.strftime('%H:%M:%S'), today])
    print(f'[attendance] {name} marked present at {now.strftime("%H:%M:%S")}')
    return True


def main():
    known_encodings, known_names = load_known_faces(IMAGES_PATH)
    if not known_encodings:
        print(f'No faces found in "{IMAGES_PATH}". Run register_face.py first.')
        return
    print(f'Loaded {len(known_names)} faces: {known_names}')

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print('Cannot open webcam.')
        return

    marked_today = set()
    process_frame = True
    face_locs, face_names = [], []

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if process_frame:  # recognise on every other frame only
            small = cv2.resize(frame, (0, 0), fx=SCALE, fy=SCALE)
            rgb_small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            face_locs = face_recognition.face_locations(rgb_small)
            encs = face_recognition.face_encodings(rgb_small, face_locs)
            face_names = []
            for enc in encs:
                name = 'UNKNOWN'
                dists = face_recognition.face_distance(known_encodings, enc)
                best = int(np.argmin(dists))
                if dists[best] <= TOLERANCE:
                    name = known_names[best]
                    if name not in marked_today:
                        mark_attendance(name)
                        marked_today.add(name)
                face_names.append(name)
        process_frame = not process_frame

        inv = int(1 / SCALE)
        for (top, right, bottom, left), name in zip(face_locs, face_names):
            top, right, bottom, left = top * inv, right * inv, bottom * inv, left * inv
            color = (0, 200, 0) if name != 'UNKNOWN' else (0, 0, 255)
            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            cv2.rectangle(frame, (left, bottom - 35), (right, bottom), color, cv2.FILLED)
            cv2.putText(frame, name, (left + 6, bottom - 8),
                        cv2.FONT_HERSHEY_COMPLEX, 0.8, (255, 255, 255), 2)

        cv2.imshow('Attendance (Q / Enter to quit)', frame)
        key = cv2.waitKey(10) & 0xFF
        if key in (13, ord('q'), ord('Q')):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
