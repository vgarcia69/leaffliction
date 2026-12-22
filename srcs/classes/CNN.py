import torch
import zipfile
import io
from pathlib import Path
from torchvision import models
from utils.train_utils import get_device
from torch.utils.data import DataLoader
from torchmetrics import Accuracy, MeanMetric

class CNN:
	def __init__(self, classes, trained=False):
		self.device = get_device()
		self.classes = classes
		self.nb_classes = len(self.classes)
		self.metrics = self._init_metrics()
		self.set_model(trained)


	def set_model(self, trained=False):
		weights = None if trained else models.MobileNet_V2_Weights.IMAGENET1K_V2
		self.model = models.mobilenet_v2(weights=weights)

		for feature in self.model.features:
			feature.requires_grad_(False)

		self.model.classifier[1] = torch.nn.Linear(self.model.classifier[1].in_features, self.nb_classes)
		self.model.classifier[1].requires_grad_(not trained)
		self.model = self.model.to(self.device)


	def train(self, train_set, val_set, epochs=100, batch_size=32, learning_rate=1e-3, patience=5):
		train_dl = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=(self.device.type == "cuda"))
		val_dl = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=4)

		criterion = torch.nn.CrossEntropyLoss()
		optimizer = torch.optim.Adam(self.model.classifier.parameters(), lr=learning_rate)

		min_delta =1e-3
		best_acc, best_loss = 0.0, float("inf")
		wait = 0
		for epoch in range(epochs):

			train = self._run_epoch(train_dl, criterion, optimizer)
			val = self.evaluate(val_dl)

			print(f"[{epoch+1}/{epochs}] train loss {train['loss']:.2f} acc {train['acc']:.2%} | " \
     				f"val loss {val['loss']:.2f} acc {val['acc']:.2%}")

			if val["loss"] < best_loss - min_delta:
				best_loss = val["loss"]
				best_acc = val["acc"]
				wait = 0
				self.save()
			else:
				wait += 1
				if wait >= patience:
					print(f"Early stop: no improvement for {patience} epochs")
					break

		print(f"Best val acc : {best_acc:.2%}")


	def evaluate(self, dl):
		criterion = torch.nn.CrossEntropyLoss()
		return self._run_epoch(dl, criterion)


	def predict(self, image, val_tf):
		self.model.eval()
		x = val_tf(image.convert("RGB")).unsqueeze(0).to(self.device)
		with torch.no_grad():
			probs = self.model(x).softmax(1)[0].cpu()
		idx = int(probs.argmax())
		return self.classes[idx], probs[idx].item(), x[0].cpu()


	def _run_epoch(self, dl, criterion, optimizer=None):
		is_training = optimizer is not None
		if is_training:
			self.model.train()
			self.model.features.eval()
		else:
			self.model.eval()
	
		for m in self.metrics.values():
			m.reset()


		with torch.set_grad_enabled(is_training):
			for img, lbl in dl:
				img_X, lbl = img.to(self.device), lbl.to(self.device)

				A = self.model(img_X)
				loss = criterion(A, lbl)
				if is_training:
					optimizer.zero_grad()
					loss.backward()
					optimizer.step()

				self.metrics["acc"].update(A, lbl)
				self.metrics["loss"].update(loss.detach(), weight=lbl.size(0))

		return {k: m.compute().item() for k, m in self.metrics.items()}
	

	def save(self, name="cnn_weights.pth"):
		try:
			torch.save({
				"state_dict": self.model.state_dict(),
				"classes": self.classes,
			}, name)

		except OSError as e:
			print(e)


	def zip_data(self, name="learnings.zip"):
		with zipfile.ZipFile(name, "w", zipfile.ZIP_STORED) as zf:
			zf.write("cnn_weights.pth")
			for folder, arc in (("temp_augment/train", "images/train"),
								("temp_split/val", "images/val")):
				for path in sorted(Path(folder).rglob("*")):
					if path.is_file():
						zf.write(path, str(Path(arc) / path.relative_to(folder)))


	@classmethod
	def load(cls, learnings_path="learnings.zip"):
		cnn = None
		with zipfile.ZipFile(learnings_path) as zf:
			source = io.BytesIO(zf.read("cnn_weights.pth"))
			ckpt = torch.load(source, map_location=get_device())
			cnn = cls(ckpt["classes"], trained=True)
			cnn.model.load_state_dict(ckpt["state_dict"])
			cnn.model.eval()
		return cnn


	def _init_metrics(self):
		return { 
			"acc": Accuracy(task="multiclass", num_classes=self.nb_classes).to(self.device),
			"loss": MeanMetric().to(self.device)
		}