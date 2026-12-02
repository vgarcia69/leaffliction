import torch as pt 
import sys
from torchvision import datasets, transforms, models
from torch.utils.data import random_split
import torch.nn as nn


def main():
    if len(sys.argv) < 2:
        print("Usage: python train.py <image_directory>")
        exit(1)

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    dataset = datasets.ImageFolder(sys.argv[1], transform=transform)

    g = pt.Generator().manual_seed(42)

    train_ds, val_ds = random_split(dataset, [0.8, 0.2], generator=g)

    # augment 

    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V2)

    nb_classes = 4
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, nb_classes)

    img, label = dataset[0]
    print(model)

if __name__ == "__main__":
    try:
        main()
    except OSError as e:
        print(e)
        exit(1)