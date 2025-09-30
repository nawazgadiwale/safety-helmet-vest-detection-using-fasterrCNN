import cv2

COLORS = {
    "helmet": (0, 255, 0),
    "vest": (255, 255, 0),
    "missing": (0, 0, 255)
}

def draw_detections(frame, detections):
    for det in detections:
        x1, y1, x2, y2 = map(int, det['box'])
        label = det['label']
        score = det['score']
        color = COLORS.get(label, (0, 255, 0))

        # Draw rectangle
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Draw label text
        cv2.putText(
            frame,                      # image
            f"{label}: {score:.2f}",    # text
            (x1, y1 - 10),              # top-left corner
            cv2.FONT_HERSHEY_SIMPLEX,   # font
            0.6,                        # font scale
            color,                      # color
            2                           # thickness
        )

    return frame
