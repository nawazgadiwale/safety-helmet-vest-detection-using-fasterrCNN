import torch

CLASS_NAMES = ["__background__", "helmet", "vest"]

def detect_objects(model, image_tensor, device='cpu', threshold=0.5):
    # Move model and tensor to device
    model.to(device)
    image_tensor = image_tensor.to(device)

    model.eval()
    with torch.no_grad():
        predictions = model(image_tensor)

    detections = []
    pred = predictions[0]  # batch size = 1

    for box, label, score in zip(pred['boxes'], pred['labels'], pred['scores']):
        if score >= threshold:
            detections.append({
                "box": box.cpu().numpy().tolist(),
                "label": CLASS_NAMES[label],
                "score": float(score)
            })

    return detections
