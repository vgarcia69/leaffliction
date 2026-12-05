import torch
from torchvision import models
from utils.train_utils import get_device
from torch.utils.data import Subset, DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchmetrics import Accuracy, MeanMetric

class CNN:
	def __init__(self, nb_classes):
		self.model = 0
		self.nb_classes = nb_classes
		self.device = get_device()
		self.metrics = self.init_metrics()
		pass


	def set(self):
		self.model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V2)

		for feature in self.model.features:
			feature.requires_grad_(False)

		self.model.classifier[1] = torch.nn.Linear(self.model.classifier[1].in_features, self.nb_classes)
		self.model.classifier[1].requires_grad_(True)
		self.model = self.model.to(get_device())


	def train(self, train_set, val_set, epochs=1000, batch_size=32, learning_rate=1e-3):
		train_dl = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=(self.device.type == "cuda"))
		val_dl = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=4)

		criterion = torch.nn.CrossEntropyLoss()
		optimizer = torch.optim.Adam(self.model.classifier.parameters(), lr=learning_rate)

		best_acc = 0.0
		for epoch in range(epochs):

			train = self.run_epoch(train_dl, criterion, optimizer)
			val = self.run_epoch(val_dl, criterion, is_training=False)

			print(f"[{epoch+1}/{epochs}] train loss {train['loss']:.4f} acc {train['acc']:.2%} | "
     		f"val loss {val['loss']:.4f} acc {val['acc']:.2%}")
			if val["acc"] > best_acc:
				best_acc = val["acc"]
				self.save()

		print(f"Meilleure val acc : {best_acc:.2%}")


	def evaluate(dl, criterion):
		pass


	def run_epoch(self, dl, criterion, optimizer=None, is_training=True):
		self.model.train()
		if optimizer:
			self.model.features.eval()
	
		for m in self.metrics.values():
			m.reset()

		with torch.set_grad_enabled(is_training):
			for img, lbl in dl:
				img_X, lbl = img.to(self.device), lbl.to(self.device)

				A = self.model(img_X)
				loss = criterion(A, lbl)
				if optimizer:
					optimizer.zero_grad()
					loss.backward()
					optimizer.step()

				self.metrics["acc"].update(A, lbl)
				self.metrics["loss"].update(loss.detach(), weight=lbl.size(0))

		return {k: m.compute().item() for k, m in self.metrics.items()}
	

	def save(self, name="cnn_weights.pth"):
		try:
			torch.save(self.model.state_dict(), name)
		except OSError as e:
			print(e)

	def load(self, model_path):
		pass

	def init_metrics(self):
		return { 
			"acc": Accuracy(task="multiclass", num_classes=self.nb_classes).to(self.device),
			"loss": MeanMetric().to(self.device)
		}