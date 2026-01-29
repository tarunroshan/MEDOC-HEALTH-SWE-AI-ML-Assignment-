import cv2
import numpy as np
import pandas as pd
from datetime import datetime
import os

# Load trained LBPH model
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read("face_model.yml")

# Load label mapping
label_map = np.load("labels.npy", allow_pickle=True).item()
id_to_name = {v: k for k, v in label_map.items()}

# Haar Cascade for face detection
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# Attendance file
attendance_file = "attendance.csv"
if not os.path.exists(attendance_file):
    pd.DataFrame(columns=["Name", "Date", "Time", "Status"]).to_csv(
        attendance_file, index=False
    )

# Start camera
cap = cv2.VideoCapture(0)
print("Camera started.")
print("Press I = Punch-In | O = Punch-Out | Q = Quit")

current_action = None
marked = set()  # prevent duplicate marking in same session

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face_roi = gray[y:y + h, x:x + w]

        label_id, confidence = recognizer.predict(face_roi)

        if confidence < 70:
            name = label_map[label_id]
            color = (0, 255, 0)
            text = name

            # Mark attendance only if action selected
            if current_action is not None and (name, current_action) not in marked:
                now = datetime.now()
                df = pd.read_csv(attendance_file)

                df.loc[len(df)] = [
                    name,
                    now.date(),
                    now.strftime("%H:%M:%S"),
                    current_action
                ]

                df.to_csv(attendance_file, index=False)
                marked.add((name, current_action))
                print(f"{name} marked {current_action}")

                current_action = None

        else:
            color = (0, 0, 255)
            text = "Unknown"

        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(
            frame,
            text,
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            color,
            2
        )

    cv2.imshow("Face Attendance", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('i'):
        current_action = "Punch-In"
        print("Punch-In selected")

    elif key == ord('o'):
        current_action = "Punch-Out"
        print("Punch-Out selected")

    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Attendance session ended.")
