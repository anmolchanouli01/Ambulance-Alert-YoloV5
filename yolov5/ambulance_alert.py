import cv2
import torch
import time
from datetime import datetime
import os  # used for macOS beep

# Load YOLOv5 custom model
model = torch.hub.load('.', 'custom', path='best.pt', source='local', device='mps')

# Load video
cap = cv2.VideoCapture('/Users/anmolsharma/Downloads/man.mp4')

ambulance_last_beep_time = 0
ALERT_INTERVAL = 3   # seconds (beep every 3 sec)

# Minimum bounding box size for valid detection
MIN_WIDTH, MIN_HEIGHT = 100, 100

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("❌ Could not access video.")
        break

    # YOLO detection
    results = model(frame)
    detections = results.pandas().xyxy[0]

    ambulance_detected = False

    for _, row in detections.iterrows():
        if (
            row['name'] == 'ambulance'
            and row['confidence'] > 0.7
            and (row['xmax'] - row['xmin']) > MIN_WIDTH
            and (row['ymax'] - row['ymin']) > MIN_HEIGHT
        ):
            ambulance_detected = True

    # 🔊 Beep every 3 seconds while ambulance is visible
    if ambulance_detected:
        current_time = time.time()
        if current_time - ambulance_last_beep_time >= ALERT_INTERVAL:
            print("🚨 Beep! Ambulance still visible!")
            os.system('afplay "/mnt/data/beep.wav"')  # Mac sound player
            ambulance_last_beep_time = current_time

    # Show video with detections
    cv2.imshow("🚑 Ambulance Detection - Live", results.render()[0])

    # Quit using 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
