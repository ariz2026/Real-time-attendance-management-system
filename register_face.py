"""Register a new person using the webcam.

Run:   python register_face.py
SPACE = capture, Q = cancel.
"""
import os

import cv2
import face_recognition

IMAGES_PATH = 'Images_Attendance'


def main():
    name = input('Enter name of the person: ').strip()
    if not name:
        print('Name cannot be empty.')
        return
    os.makedirs(IMAGES_PATH, exist_ok=True)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print('Cannot open webcam.')
        return

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        cv2.imshow('Register - SPACE to capture, Q to cancel', frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), ord('Q')):
            print('Cancelled.')
            break
        if key == 32:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            n = len(face_recognition.face_locations(rgb))
            if n != 1:
                print(f'Found {n} faces - need exactly 1. Try again.')
                continue
            path = os.path.join(IMAGES_PATH, f'{name}.jpg')
            cv2.imwrite(path, frame)
            print(f'Saved {path}')
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
