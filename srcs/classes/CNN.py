import torch
from torchvision import models
from utils.train_utils import get_device
from torch.utils.data import Subset, DataLoader

class CNN:
	def __init__(self):
		self.model = 0
		self.device = get_device()
		pass

	def load(self):
		self.model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V2)

		for feature in self.model.features:
			feature.requires_grad_(False)

		nb_output = 4
		self.model.classifier[1] = torch.nn.Linear(self.model.classifier[1].in_features, nb_output)
		self.model.classifier[1].requires_grad_(True)
		self.model = self.model.to(get_device())

	def train(self, train_set, val_set, epochs, batch_size, learning_rate):
		X = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=(self.device.type == "cuda"))
		Y = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=4)

		criterion = torch.nn.CrossEntropyLoss()
		optimizer = torch.optim.Adam(self.model.classifier.parameters(), lr=1e-3)

		best_acc = 0.0
		# for epoch in range(epochs):
			# train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer)
			# val_loss, val_acc = evaluate(model, val_loader, criterion)

			# print(f"[{epoch+1}/{epochs}] "
			# 	f"train loss {train_loss:.4f} acc {train_acc:.2%} | "
			# 	f"val loss {val_loss:.4f} acc {val_acc:.2%}")

			# if val_acc > best_acc:
			# 	best_acc = val_acc
			# 	torch.save(self.model.state_dict(), "best_model.pth")

		print(f"Meilleure val acc : {best_acc:.2%}")

	def evaluate():

		pass