import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T
from PIL import Image
from src.model import load_model  # your trainable Faster-RCNN model
import xml.etree.ElementTree as ET

# --------- Classes ---------
CLASS_NAMES = ["__background__", "helmet", "vest"]

# --------- Parse XML ---------
def parse_voc_xml(xml_file):
    tree = ET.parse(xml_file)
    root = tree.getroot()
    objects = []
    for obj in root.findall("object"):
        label = obj.find("name").text
        bndbox = obj.find("bndbox")
        bbox = [
            int(bndbox.find("xmin").text),
            int(bndbox.find("ymin").text),
            int(bndbox.find("xmax").text),
            int(bndbox.find("ymax").text),
        ]
        objects.append({"bbox": bbox, "label": label})
    return objects

# --------- Dataset ---------
class HelmetVestDataset(Dataset):
    def __init__(self, img_dir, ann_dir, transform=None):
        self.img_dir = img_dir
        self.ann_dir = ann_dir
        self.transform = transform
        self.imgs = [f for f in os.listdir(img_dir) if f.endswith((".png", ".jpg"))]

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, idx):
        while True:  # Keep trying until a valid sample is found
            img_name = self.imgs[idx]
            img_path = os.path.join(self.img_dir, img_name)
            img = Image.open(img_path).convert("RGB")

            xml_file = os.path.join(self.ann_dir, img_name.rsplit(".", 1)[0] + ".xml")
            objects = parse_voc_xml(xml_file)

            boxes = []
            labels = []

            for obj in objects:
                label_name = obj['label']
                # Skip unknown labels like "person"
                if label_name not in CLASS_NAMES:
                    continue
                boxes.append(obj['bbox'])
                labels.append(CLASS_NAMES.index(label_name))

            # Skip images with no valid boxes
            if len(boxes) == 0:
                idx = (idx + 1) % len(self.imgs)
                continue

            boxes = torch.tensor(boxes, dtype=torch.float32)
            labels = torch.tensor(labels, dtype=torch.int64)
            target = {"boxes": boxes, "labels": labels}

            if self.transform:
                img = self.transform(img)

            return img, target

# --------- Transforms ---------
def get_transform(train=True):
    transforms = [T.ToTensor()]
    if train:
        transforms.append(T.ColorJitter(brightness=0.2))
    return T.Compose(transforms)

# --------- Paths ---------
IMAGE_DIR = "data/images"
ANNOTATIONS_DIR = "data/annotations"

# --------- Dataset & DataLoader ---------
dataset = HelmetVestDataset(IMAGE_DIR, ANNOTATIONS_DIR, transform=get_transform(train=True))
dataset_test = HelmetVestDataset(IMAGE_DIR, ANNOTATIONS_DIR, transform=get_transform(train=False))

# Split train/test
torch.manual_seed(1)
indices = torch.randperm(len(dataset)).tolist()
dataset = torch.utils.data.Subset(dataset, indices[:-20])
dataset_test = torch.utils.data.Subset(dataset_test, indices[-20:])

data_loader = DataLoader(dataset, batch_size=2, shuffle=True, collate_fn=lambda x: tuple(zip(*x)))
data_loader_test = DataLoader(dataset_test, batch_size=1, shuffle=False, collate_fn=lambda x: tuple(zip(*x)))

# --------- Device ---------
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
print(f"Training on device: {device}")

# --------- Model ---------
model = load_model(num_classes=3, device=device)  # background + helmet + vest

# --------- Optimizer & Scheduler ---------
params = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.SGD(params, lr=0.005, momentum=0.9, weight_decay=0.0005)
lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.1)

# --------- Training Loop ---------
num_epochs = 10

for epoch in range(num_epochs):
    model.train()
    for i, (images, targets) in enumerate(data_loader):
        # Move images and targets to device
        images = list(img.to(device) for img in images)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())

        optimizer.zero_grad()
        losses.backward()
        optimizer.step()

        if i % 10 == 0:
            print(f"[Epoch {epoch+1}/{num_epochs}] Iter {i}, Loss: {losses.item():.4f}")

    lr_scheduler.step()

    # Save checkpoint
    torch.save(model.state_dict(), f"weights_epoch_{epoch+1}.pth")
    print(f"Checkpoint saved: weights_epoch_{epoch+1}.pth")

print("Training complete!")
