#!/usr/bin/env python3
"""
Face Detection using OpenCV (Haar Cascade)
Works on Ubuntu with system OpenCV install (python3-opencv).
"""

import cv2
import argparse

def detect_faces(frame, face_cascade):
    """Detect faces and draw rectangles."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
    )
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

    cv2.putText(frame, f"Faces: {len(faces)}", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    return frame

def webcam_mode(face_cascade):
    """Run face detection using webcam."""
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ ERROR: Could not open webcam.")
        return

    print("🎥 Webcam started — press 'q' to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ ERROR: Failed to capture frame.")
            break

        frame = detect_faces(frame, face_cascade)
        cv2.imshow("Face Detection - Webcam", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

def image_mode(face_cascade, image_path):
    """Run face detection on a static image."""
    img = cv2.imread(image_path)
    if img is None:
        print(f"❌ ERROR: Could not load image '{image_path}'")
        return

    img = detect_faces(img, face_cascade)
    cv2.imshow("Face Detection - Image", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def main():
    parser = argparse.ArgumentParser(description="Face detection using OpenCV Haar cascades.")
    parser.add_argument("--image", "-i", help="Path to an image file (optional).")
    args = parser.parse_args()

    # ✅ Correct Haar Cascade path for Ubuntu OpenCV
    cascade_path = "/usr/share/opencv4/haarcascades/haarcascade_frontalface_default.xml"

    face_cascade = cv2.CascadeClassifier(cascade_path)
    if face_cascade.empty():
        print("❌ ERROR: Haar cascade file not found or failed to load.")
        print(f"Check if this file exists: {cascade_path}")
        return

    if args.image:
        image_mode(face_cascade, args.image)
    else:
        webcam_mode(face_cascade)

if __name__ == "__main__":
    main()
