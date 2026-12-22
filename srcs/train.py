import sys
import shutil
import numpy as np

from pathlib import Path
from torchvision import datasets

from utils.train_utils import train_tf, val_tf, SEED
from classes.CNN import CNN
from core.augmentation import Augmentation
from Transformation import transform_directory
from utils.dataset import get_class_names, list_images


def split_dataset(source_dir, output_dir, val_ratio= 0.2):
	rng = np.random.default_rng(SEED)
	output = Path(output_dir)
	if output.exists():
		shutil.rmtree(output)

	for name in get_class_names(source_dir):
		images = sorted(list_images(Path(source_dir) / name))
		rng.shuffle(images)
		n_val = max(1, int(val_ratio * len(images)))
		parts = {"val": images[:n_val], "train": images[n_val:]}
		for part, paths in parts.items():
			class_dir = output / part / name
			class_dir.mkdir(parents=True)
			for path in paths:
				shutil.copy2(path, class_dir)

	return output / "train", output / "val"

def load_datasets(source_dir):
	shutil.rmtree("temp_mask", ignore_errors=True)
	transform_directory(source_dir, "temp_mask", "mask")
	train_dir, val_dir = split_dataset("temp_mask", "temp_split")
	Augmentation(SEED).balance_dataset(str(train_dir), "temp_augment")

	train_ds = datasets.ImageFolder(Path("temp_augment") / train_dir.name, transform=train_tf)
	val_ds = datasets.ImageFolder(val_dir, transform=val_tf)

	return train_ds, val_ds, train_ds.classes


def main():
	if len(sys.argv) < 2:
		print("Usage: python train.py <image_directory>")
		exit(1)

	train_ds, val_ds, classes = load_datasets(sys.argv[1])

	cnn = CNN(classes)

	cnn.train(train_ds, val_ds, epochs=15, batch_size=64)

	cnn.zip_data()

if __name__ == "__main__":
	try:
		main()
	except OSError as e:
		print(e)
		exit(1)