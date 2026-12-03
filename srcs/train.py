import torch as t 
import sys
from torchvision import datasets, transforms, models
from torch.utils.data import Subset, DataLoader
from utils.train_utils import get_device
from classes.CNN import CNN

def load_datasets(path):
	g = t.Generator().manual_seed(42)

	val_tf = transforms.Compose([
		transforms.Resize((224, 224)),
		transforms.ToTensor(),
		transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
	])

	train_tf = transforms.Compose([
		transforms.Resize((224, 224)),
		transforms.RandomHorizontalFlip(),
		transforms.RandomVerticalFlip(),
		transforms.RandomRotation(15),
		transforms.ColorJitter(brightness=0.1, contrast=0.1),
		transforms.ToTensor(),
		transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
	])

	train_full = datasets.ImageFolder(path, transform=train_tf)
	val_full   = datasets.ImageFolder(path, transform=val_tf)

	indices = t.randperm(len(train_full), generator=g)
	split = int(0.8 * len(indices))

	return Subset(train_full, indices[:split]), Subset(val_full, indices[split:])



def main():
	if len(sys.argv) < 2:
		print("Usage: python train.py <image_directory>")
		exit(1)

	device = get_device()

	train_ds, val_ds = load_datasets(sys.argv[1])

	train_dataloader = DataLoader(train_ds, batch_size=32, shuffle=True, pin_memory=(device.type == "cuda"))
	val_dataloader = DataLoader(val_ds, batch_size=32, shuffle=False)

	cnn = CNN()
	cnn.load()
	cnn.train(train_dataloader, val_dataloader)

	# ne pas oublier d'adapter les batch au .to(device)

if __name__ == "__main__":
	try:
		main()
	except OSError as e:
		print(e)
		exit(1)