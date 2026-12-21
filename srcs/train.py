import torch as t 
import sys
from torchvision import datasets
from torch.utils.data import Subset
from utils.train_utils import train_tf, val_tf
from classes.CNN import CNN

def load_datasets(path):
	g = t.Generator().manual_seed(42)

	train_full = datasets.ImageFolder(path, transform=train_tf)
	val_full   = datasets.ImageFolder(path, transform=val_tf)

	indices = t.randperm(len(train_full), generator=g)
	split = int(0.8 * len(indices))

	return Subset(train_full, indices[:split]), Subset(val_full, indices[split:]), train_full.classes


def main():
	if len(sys.argv) < 2:
		print("Usage: python train.py <image_directory>")
		exit(1)

	train_ds, val_ds, classes = load_datasets(sys.argv[1])

	cnn = CNN(classes)

	# augment / transform train

	cnn.train(train_ds, val_ds, epochs=15, batch_size=64)

if __name__ == "__main__":
	try:
		main()
	except OSError as e:
		print(e)
		exit(1)