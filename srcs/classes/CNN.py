import torch
from torchvision import models
from utils.train_utils import get_device

class CNN:
	def __init__(self):
		self.model = 0
		pass

	def load(self):
		self.model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V2)

		for feature in self.model.features:
			feature.requires_grad_(False)

		nb_output = 4
		self.model.classifier[1] = torch.nn.Linear(self.model.classifier[1].in_features, nb_output)
		self.model.classifier[1].requires_grad_(True)
		self.model = self.model.to(get_device())

	def train(X, Y):

		pass

	def evaluate():
		pass