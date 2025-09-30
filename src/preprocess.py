from torchvision import transforms
import cv2
from PIL import Image

def preprocess(frame):
    frame_rgb = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)

    img_pil = Image.fromarray(frame_rgb)

    transform = transforms.Compose([
        transforms.Resize((255,255)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean = [0.485,0.456,0.406],
            std = [0.229,0.224,0.225]
        ),
        transforms.ColorJitter(brightness = 0.2)
    ])

    tensor = transform(img_pil)

    tensor = tensor.unsqueeze(0)

    return tensor