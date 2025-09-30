import torch
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

def load_model(num_classes, weights_path=None, device=None, eval_mode=False):
    """
    Returns a Faster R-CNN model ready for training or inference.

    Args:
        num_classes (int): Number of classes including background.
        weights_path (str, optional): Path to saved checkpoint.
        device (str or torch.device, optional): 'cuda' or 'cpu'. Defaults to CUDA if available.
        eval_mode (bool): If True, sets model.eval() for inference.

    Returns:
        model: Faster R-CNN model on the specified device.
    """
    # Auto-detect device if not provided
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    print(f"[INFO] Loading model on device: {device}")

    # Load pretrained Faster R-CNN
    model = fasterrcnn_resnet50_fpn(pretrained=True)

    # Replace the classifier head
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    # Load checkpoint if provided
    if weights_path:
        model.load_state_dict(torch.load(weights_path, map_location=device))
        print(f"[INFO] Loaded weights from: {weights_path}")

    # Move model to device
    model.to(device)

    # Set eval mode if required
    if eval_mode:
        model.eval()

    return model
