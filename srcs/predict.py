import sys
import cv2
from core.transformation import Transformation
import matplotlib.pyplot as plt
from utils.train_utils import val_tf
from classes.CNN import CNN
from PIL import Image

def main():
	if len(sys.argv) < 2:
		print("Usage: python predict.py <image_file>")
		exit(1)

	transformation = Transformation("mask")
	transformation.transform(sys.argv[1])
	image, masked = (Image.fromarray(cv2.cvtColor(transformation.images[name], cv2.COLOR_BGR2RGB))
	                for name in ("Original", "mask"))

	cnn = CNN.load()

	label, res, x = cnn.predict(masked, val_tf)

	fig, ax = plt.subplots(1, 2, figsize=(8, 4))
	ax[0].imshow(image)
	ax[0].set_title("Original")
	ax[0].axis("off")

	ax[1].imshow(masked)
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