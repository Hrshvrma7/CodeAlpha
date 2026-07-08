"""
predict.py
----------
Run inference on a single handwritten character image using a trained checkpoint.

Usage:
    python predict.py --checkpoint checkpoints/best_model.pt --image my_digit.png
"""

import argparse

import torch
from PIL import Image, ImageOps
from torchvision import transforms

from model import CharCNN
from data import NORMALIZE_MEAN, NORMALIZE_STD


def parse_args():
    p = argparse.ArgumentParser(description="Predict a handwritten character from an image")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--image", type=str, required=True)
    p.add_argument("--topk", type=int, default=3)
    return p.parse_args()


def preprocess_image(path: str) -> torch.Tensor:
    img = Image.open(path).convert("L")

    # Heuristic: MNIST/EMNIST are white strokes on black background.
    # If the input looks like dark strokes on a light background (common for
    # scans/photos of handwriting), invert it.
    if img.getpixel((0, 0)) > 128:  # corner pixel is light -> likely light background
        img = ImageOps.invert(img)

    img = img.resize((28, 28), Image.LANCZOS)

    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(NORMALIZE_MEAN, NORMALIZE_STD),
    ])
    return tf(img).unsqueeze(0)  # add batch dimension


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(args.checkpoint, map_location=device)
    class_names = ckpt["class_names"]
    num_classes = ckpt["num_classes"]

    model = CharCNN(num_classes=num_classes).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    x = preprocess_image(args.image).to(device)

    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1).squeeze(0)

    topk = torch.topk(probs, k=min(args.topk, num_classes))
    print(f"Predictions for '{args.image}':")
    for rank, (idx, p) in enumerate(zip(topk.indices.tolist(), topk.values.tolist()), start=1):
        print(f"  {rank}. '{class_names[idx]}'  ({p * 100:.2f}%)")


if __name__ == "__main__":
    main()
