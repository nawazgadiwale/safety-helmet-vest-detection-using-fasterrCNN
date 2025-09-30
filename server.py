import cv2
import torch
from src.preprocess import preprocess
from src.model import load_model
from src.detector import detect_objects
from utils.draw import draw_detections
from utils.alert import check_safety, alert_if_missing
from utils.helpers import FPSCounter

device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = load_model(num_classes=3, weights_path="weights_epoch_10.pth",device=device)
cap = cv2.VideoCapture(0)
fps = FPSCounter()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    image_tensor = preprocess(frame)
    detections = detect_objects(model, image_tensor, device=device)

    # ✅ Draw detections
    frame = draw_detections(frame, detections)

    # ✅ Safety alert
    helmet_ok, vest_ok = check_safety(detections)
    alert_if_missing(helmet_ok, vest_ok)

    # ✅ FPS display
    fps.update()
    cv2.putText(frame, f"FPS: {fps.get_fps():.2f}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    cv2.imshow("Safety Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
