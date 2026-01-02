import cv2
import torch
import torch.nn as nn
import mediapipe as mp
from PIL import Image
import torchvision.transforms as transforms
import numpy as np
from collections import deque
from pymongo import MongoClient
import gridfs
from datetime import datetime

# ================= MONGODB SETUP =================
try:
    client = MongoClient("mongodb://localhost:27017/")
    client.admin.command('ping') # Verify connection
    db = client["drowsiness_db"]          # DB auto-created
    fs = gridfs.GridFS(db)                # GridFS collections auto-created
    print("✅ MongoDB connected successfully (drowsiness_db)")
except Exception as e:
    print(f"❌ MongoDB connection failed: {e}")
    db = None
    fs = None

def save_eye_to_mongodb(eye_img, eye_type, status):
    if fs is None:
        return
    try:
        # Save image to GridFS
        _, buffer = cv2.imencode(".png", eye_img)
        file_id = fs.put(
            buffer.tobytes(),
            filename=f"{eye_type}_eye.png",
            eye=eye_type,
            status=status,
            timestamp=datetime.now()
        )
        
        # Save status data to collection
        db.eye_data.insert_one({
            "image_id": file_id,
            "eye": eye_type,
            "status": status,
            "timestamp": datetime.now()
        })
        # print(f"✅ Saved {eye_type} eye ({status}) data to MongoDB")
    except Exception as e:
        print(f"❌ Error saving to MongoDB: {e}")

# ================= MODEL (MATCHES TRAINING) =================
class DrowsinessCNN(nn.Module):
    def __init__(self):
        super(DrowsinessCNN, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 2)
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = self.fc_layers(x)
        return x

# ================= LOAD MODEL =================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = DrowsinessCNN().to(device)
model.load_state_dict(
    torch.load("model/drowsiness_cnn.path", map_location=device)
)
model.eval()

print("✅ Model loaded successfully")
print("✅ MongoDB connected (drowsiness_db)")

# ================= IMAGE TRANSFORM =================
transform = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((64, 64)),
    transforms.ToTensor()
])

# ================= MEDIAPIPE =================
mp_face_mesh = mp.solutions.face_mesh

left_eye_idx = [33, 133, 160, 158, 157, 173]
right_eye_idx = [362, 263, 387, 386, 385, 384]

# ================= CAMERA =================
cap = cv2.VideoCapture(0)
buffer = deque(maxlen=30)

with mp_face_mesh.FaceMesh(refine_landmarks=True) as face_mesh:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)
        status = "No Face"

        if results.multi_face_landmarks:
            h, w, _ = frame.shape
            lm = results.multi_face_landmarks[0].landmark
            preds = []

            def extract_eye(idx):
                xs = [int(lm[i].x * w) for i in idx]
                ys = [int(lm[i].y * h) for i in idx]
                eye = frame[min(ys):max(ys), min(xs):max(xs)]
                if eye.size == 0:
                    return None
                return cv2.resize(eye, (64, 64))

            for eye_img, label in [
                (extract_eye(left_eye_idx), "left"),
                (extract_eye(right_eye_idx), "right")
            ]:
                if eye_img is not None:
                    tensor = transform(
                        Image.fromarray(eye_img)
                    ).unsqueeze(0).to(device)

                    pred = torch.argmax(model(tensor)).item()
                    preds.append(pred)

                    # 🔥 SAVE IMAGE TO MONGODB
                    save_eye_to_mongodb(
                        eye_img,
                        label,
                        "Closed" if pred == 0 else "Open"
                    )

            if preds:
                avg = round(sum(preds) / len(preds))
                buffer.append(avg)
                status = "Eyes Closed" if avg == 0 else "Eyes Open"

        cv2.putText(
            frame,
            status,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255) if "Closed" in status else (0, 255, 0),
            2
        )

        cv2.imshow("Drowsiness Test", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()

