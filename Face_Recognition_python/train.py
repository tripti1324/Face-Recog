import os
import cv2
import numpy as np
import hashlib

# ===== CONFIG =====
DATASET_DIR = "dataset/known"
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "recognizer.yml")
LABELS_PATH = os.path.join(MODEL_DIR, "labels.npy")
HAAR_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
FACE_SIZE = (200, 200)  # Width, Height for training images

os.makedirs(MODEL_DIR, exist_ok=True)


def hash_image(image):
    """Return a hash for the given image to detect duplicates."""
    return hashlib.md5(image.tobytes()).hexdigest()


def collect_faces_and_labels():
    face_cascade = cv2.CascadeClassifier(HAAR_PATH)
    faces = []
    labels = []
    label_map = {}
    current_id = 0
    seen_hashes = set()  # For duplicate detection
    person_stats = {}    # For counting images per person

    if not os.path.isdir(DATASET_DIR):
        raise RuntimeError(f"Dataset folder '{DATASET_DIR}' not found. Create and add known people folders.")

    for person_name in sorted(os.listdir(DATASET_DIR)):
        person_dir = os.path.join(DATASET_DIR, person_name)
        if not os.path.isdir(person_dir):
            continue

        label_map[current_id] = person_name
        person_stats[person_name] = 0

        for img_name in sorted(os.listdir(person_dir)):
            img_path = os.path.join(person_dir, img_name)
            img = cv2.imread(img_path)

            if img is None:
                print(f"⚠️  Skipped unreadable image: {img_path}")
                continue

            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces_rects = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

            if len(faces_rects) == 0:
                print(f"⚠️  No face found in: {img_path}")
                continue

            # Take largest face
            x, y, w, h = max(faces_rects, key=lambda r: r[2] * r[3])
            face_crop = cv2.resize(gray[y:y+h, x:x+w], FACE_SIZE)

            # Check for duplicates
            img_hash = hash_image(face_crop)
            if img_hash in seen_hashes:
                print(f"⏩ Duplicate skipped: {img_path}")
                continue
            seen_hashes.add(img_hash)

            faces.append(face_crop)
            labels.append(current_id)
            person_stats[person_name] += 1

        current_id += 1

    # Show training stats
    print("\n===== Training Summary =====")
    print(f"Total People: {len(label_map)}")
    for person, count in person_stats.items():
        print(f"  - {person}: {count} images")
    print(f"Total Training Images: {len(faces)}\n")

    return faces, labels, label_map


def train_and_save():
    faces, labels, label_map = collect_faces_and_labels()

    if len(faces) == 0:
        raise RuntimeError("No faces found to train on. Put images inside dataset/known/<person_name>/")

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(faces, np.array(labels))
    recognizer.save(MODEL_PATH)
    np.save(LABELS_PATH, label_map)

    print("✅ Training complete.")
    print("📁 Model saved to:", MODEL_PATH)
    print("📁 Labels saved to:", LABELS_PATH)


if __name__ == "__main__":
    train_and_save()
