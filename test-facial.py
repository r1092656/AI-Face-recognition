import cv2
import numpy as np
import mediapipe as mp
import os
import time

# --- CONFIGURATION ---
DATA_DIR = 'face_data'
MODEL_FILE = 'face_model.yml'
AANTAL_SCANS = 100  # Photos for registration
SCAN_DELAY = 0.05  # Pause between registration scans
VERIFICATION_TIME = 3.0  # Seconds for verification scan
ZOOM_THRESHOLD = 160  # If face width < this, zoom in
LBPH_THRESHOLD = 70  # LBPH confidence (lower = better, adjust if needed)

# Initialize detector and recognizer
# Note: You may need to install opencv-contrib-python for cv2.face
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
recognizer = cv2.face.LBPHFaceRecognizer_create()

# Initialize MediaPipe for the visual mesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    min_detection_confidence=0.5
)

if not os.path.exists(DATA_DIR):
    os.makedirs(DATA_DIR)


def zoom_at_face(frame, face_box):
    """Digitally zooms in on the face to improve scanning from a distance."""
    x, y, w, h = face_box
    height, width = frame.shape[:2]

    # Calculate crop area (1.8x the face size)
    padding = 1.8
    new_w = int(w * padding)
    new_h = int(h * padding)

    # Center the crop
    cx, cy = x + w // 2, y + h // 2

    x1 = max(0, cx - new_w // 2)
    y1 = max(0, cy - new_h // 2)
    x2 = min(width, cx + new_w // 2)
    y2 = min(height, cy + new_h // 2)

    crop = frame[y1:y2, x1:x2]
    if crop.size == 0: return frame

    return cv2.resize(crop, (width, height), interpolation=cv2.INTER_LINEAR)


def train_system():
    """Trains the LBPH recognizer with collected images."""
    print(">>> Training memory... Please wait.")
    images, labels = [], []
    for i in range(1, AANTAL_SCANS + 1):
        img_path = os.path.join(DATA_DIR, f"user.{i}.jpg")
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is not None:
            images.append(img)
            labels.append(1)  # Label 1 for authorized user

    if len(images) > 0:
        recognizer.train(images, np.array(labels))
        recognizer.save(MODEL_FILE)
        return True
    return False


# --- SYSTEM SETUP ---
cap = cv2.VideoCapture(0)
trained = os.path.exists(MODEL_FILE)
if trained:
    recognizer.read(MODEL_FILE)
    print(">>> Memory loaded. Starting recognition...")
else:
    print(">>> NO MEMORY FOUND. Starting initial registration scan.")

# State Variables
collecting = not trained  # Start collecting if not trained
count = 0
verifying = False
verification_start = 0
verification_scores = []
access_granted = None  # None: checking, True: granted, False: denied
last_status_time = 0

print("--- AI FACE SECURITY LIVE ---")
print("Instructions:")
print("- If first time: Move head slowly in all angles when scanning starts.")
print("- If already trained: Look at camera for 3 seconds to verify.")
print("- Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret: break

    frame = cv2.flip(frame, 1)
    h_frame, w_frame = frame.shape[:2]
    display_frame = frame.copy()

    # Face Detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    status_text = "WAITING FOR FACE..."
    color = (255, 255, 0)  # Cyan/Yellow

    if len(faces) > 0:
        # Sort by size to get the closest face
        (x, y, w, h) = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)[0]

        # --- AUTO ZOOM LOGIC ---
        if w < ZOOM_THRESHOLD:
            # Zoom into the face
            display_frame = zoom_at_face(frame, (x, y, w, h))
            # Re-detect in the zoomed frame
            gray_zoomed = cv2.cvtColor(display_frame, cv2.COLOR_BGR2GRAY)
            faces_zoomed = face_cascade.detectMultiScale(gray_zoomed, 1.2, 5)
            if len(faces_zoomed) > 0:
                (x, y, w, h) = faces_zoomed[0]
                face_roi = gray_zoomed[y:y + h, x:x + w]
            else:
                face_roi = None
            status_text = "ZOOMING IN..."
        else:
            face_roi = gray[y:y + h, x:x + w]

        if face_roi is not None:
            # --- REGISTRATION MODE (ALL ANGLES) ---
            if collecting:
                count += 1
                cv2.imwrite(os.path.join(DATA_DIR, f"user.{count}.jpg"), face_roi)
                status_text = f"SCANNING ANGLES: {count}/{AANTAL_SCANS}"
                color = (255, 165, 0)  # Orange
                time.sleep(SCAN_DELAY)

                if count >= AANTAL_SCANS:
                    if train_system():
                        trained = True
                        collecting = False
                        print(">>> SYSTEM READY. Access scan starting...")
                    else:
                        print(">>> ERROR: Training failed.")
                        break

            # --- VERIFICATION MODE (3 SECONDS) ---
            elif trained:
                if not verifying:
                    verifying = True
                    verification_start = time.time()
                    verification_scores = []
                    access_granted = None

                elapsed = time.time() - verification_start

                if elapsed < VERIFICATION_TIME:
                    label, confidence = recognizer.predict(face_roi)
                    # Lower confidence means better match
                    verification_scores.append(confidence)
                    status_text = f"VERIFYING... {int(VERIFICATION_TIME - elapsed + 1)}s"
                    color = (255, 255, 255)  # White
                else:
                    # Final Decision after 3 seconds
                    avg_score = np.mean(verification_scores)
                    access_granted = avg_score < LBPH_THRESHOLD

                    if access_granted:
                        status_text = "ACCESS GRANTED"
                        color = (0, 255, 0)  # Green
                    else:
                        status_text = "ACCESS DENIED"
                        color = (0, 0, 255)  # Red

                    # Log to console once
                    if time.time() - last_status_time > 3:
                        print(f"RESULT: {status_text}")
                        last_status_time = time.time()

            # Drawing
            cv2.rectangle(display_frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(display_frame, status_text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

            # MediaPipe Mesh Effect
            rgb_frame = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
            mesh_results = face_mesh.process(rgb_frame)
            if mesh_results.multi_face_landmarks:
                for lm in mesh_results.multi_face_landmarks[0].landmark:
                    # Map landmarks to the current display_frame (which might be zoomed)
                    cx, cy = int(lm.x * w_frame), int(lm.y * h_frame)
                    cv2.circle(display_frame, (cx, cy), 1, color, -1)
    else:
        # Reset verification if face leaves
        verifying = False
        access_granted = None

    cv2.imshow('AI Face Security v4', display_frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
