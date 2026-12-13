import sys
import matplotlib.pyplot as plt
from utils.train_utils import val_tf, MEAN, STD
import torch
from classes.CNN import CNN
from PIL import Image

def main():
	if len(sys.argv) < 2:
		print("Usage: python train.py <image_directory>")
		exit(1)

	image = Image.open(sys.argv[1])

	cnn = CNN.load()

	label, res, x = cnn.predict(image, val_tf)

	fig, ax = plt.subplots(1, 2, figsize=(8, 4))
	ax[0].imshow(image)
	ax[0].set_title("Original")
	ax[0].axis("off")


	# ici x aura subit la transformation.py
	ax[1].imshow(x)
	ax[1].set_title("Transformed")
	ax[1].axis("off")
	fig.suptitle(f"Class predicted : {label}  ({res:.1%})")
	plt.show()

if __name__ == "__main__":
	try:
		main()
	except OSError as e:
		print(e)
		exit(1)