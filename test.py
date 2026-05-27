import os
import shutil
from deepface import DeepFace

base_dir = r"C:\Users\student\Desktop\openCV\data"

source_dirs = [
    os.path.join(base_dir, "Sad"),
    os.path.join(base_dir, "Angry"),
    os.path.join(base_dir, "Happy")
]

merged_dir = r"C:\Users\student\Desktop\openCV\face_data"
output_dir = r"C:\Users\student\Desktop\openCV\face_data_ok"

os.makedirs(merged_dir, exist_ok=True)
os.makedirs(output_dir, exist_ok=True)

count = 0

for folder in source_dirs:

    if not os.path.exists(folder):
        print(f"找不到資料夾: {folder}")
        continue

    label = os.path.basename(folder)

    for filename in os.listdir(folder):

        src_path = os.path.join(folder, filename)

        if not os.path.isfile(src_path):
            continue

        new_name = f"{label}_{count}_{filename}"

        dst_path = os.path.join(merged_dir, new_name)

        shutil.copy2(src_path, dst_path)

        count += 1

success_count = 0
fail_count = 0

for filename in os.listdir(merged_dir):

    img_path = os.path.join(merged_dir, filename)

    try:

        result = DeepFace.extract_faces(
            img_path=img_path,
            detector_backend="opencv",
            enforce_detection=True
        )

        if len(result) > 0:

            save_path = os.path.join(output_dir, filename)

            shutil.copy2(img_path, save_path)

            success_count += 1

            print(f"[OK] {filename}")

    except Exception:

        fail_count += 1

        print(f"[FAIL] {filename}")

print(f"Success: {success_count}")
print(f"Fail: {fail_count}")
