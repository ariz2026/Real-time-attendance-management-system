"""Compare two face images.   python main.py img1.jpg img2.jpg"""
import sys

import cv2
import face_recognition


def load(path):
    img = face_recognition.load_image_file(path)  # already RGB
    locs = face_recognition.face_locations(img)
    if not locs:
        sys.exit(f'No face found in {path}')
    return img, locs[0], face_recognition.face_encodings(img, locs)[0]


def main():
    a = sys.argv[1] if len(sys.argv) > 2 else 'Images_Attendance/modi-image-for-InUth.jpg'
    b = sys.argv[2] if len(sys.argv) > 2 else 'Images_Attendance/narendra-modi.jpg'
    img1, loc1, enc1 = load(a)
    img2, loc2, enc2 = load(b)

    match = face_recognition.compare_faces([enc1], enc2, tolerance=0.5)[0]
    dist = face_recognition.face_distance([enc1], enc2)[0]
    print(f'Match: {match}  Distance: {dist:.2f}')

    for img, (t, r, bt, l) in ((img1, loc1), (img2, loc2)):
        cv2.rectangle(img, (l, t), (r, bt), (155, 0, 255), 2)
    cv2.putText(img2, f'{match} {dist:.2f}', (50, 50),
                cv2.FONT_HERSHEY_COMPLEX_SMALL, 1, (255, 0, 0), 2)
    cv2.imshow('image 1', cv2.cvtColor(img1, cv2.COLOR_RGB2BGR))
    cv2.imshow('image 2', cv2.cvtColor(img2, cv2.COLOR_RGB2BGR))
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
