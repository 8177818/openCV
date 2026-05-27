import os
import cv2
from deepface import DeepFace

# Haar Cascade
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# 資料夾
input_root = "data"
output_dir = "face_data_ok"

os.makedirs(output_dir, exist_ok=True)

image_extensions = (".jpg", ".jpeg", ".png", ".bmp")

# 三個資料夾
folders = ["Sad", "Angry", "Happy"]

for folder in folders:

    folder_path = os.path.join(input_root, folder)

    for filename in os.listdir(folder_path):

        if not filename.lower().endswith(image_extensions):
            continue

        image_path = os.path.join(folder_path, filename)
        print(f"Processing: {folder}/{filename}")

        img = cv2.imread(image_path)

        if img is None:
            print(f"Cannot read image: {filename}")
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5
        )

        # ❗ 沒有臉 → 直接跳過
        if len(faces) == 0:
            print("No face detected")
            continue

        # 有臉才處理
        for (x, y, w, h) in faces:

            face_img = img[y:y+h, x:x+w]

            try:
                result = DeepFace.analyze(
                    img_path=face_img,
                    actions=["emotion"],
                    enforce_detection=False,
                    detector_backend="skip"
                )

                emotion = result[0]["dominant_emotion"]

                cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)

                cv2.putText(
                    img,
                    emotion,
                    (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2
                )

            except Exception as e:
                print(f"Error: {e}")

        # ❗ 存到 face_data_ok（加上來源資料夾避免重名）
        new_name = f"{folder}_{filename}"
        output_path = os.path.join(output_dir, new_name)

        cv2.imwrite(output_path, img)

        print(f"Saved: {output_path}")

