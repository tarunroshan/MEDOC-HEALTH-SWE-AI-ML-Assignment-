import cv2
import os
import numpy as np

recognizer = cv2.face.LBPHFaceRecognizer_create()
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

faces = []
labels = []
label_map = {}
current_label = 0

path = "registered_faces"

for file in os.listdir(path):
    if file.endswith(".jpg"):
        name = file.split(".")[0]
        label_map[current_label] = name

        img_path = os.path.join(path, file)
        image = cv2.imread(img_path)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        detected_faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in detected_faces:
            faces.append(gray[y:y+h, x:x+w])
            labels.append(current_label)

        current_label += 1

faces = np.array(faces)
labels = np.array(labels)

recognizer.train(faces, labels)
recognizer.save("face_model.yml")

np.save("labels.npy", label_map)

print("Model trained successfully")
