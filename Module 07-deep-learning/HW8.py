import hashlib
import json
import random
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

archive = Path("data.zip")
url = (
    "https://github.com/SVizor42/ML_Zoomcamp/releases/"
    "download/straight-curly-data/data.zip"
)
expected_sha256 = (
    "9e53453e3017502f22860cb08558f0cdb343e102fb61feab75960616185e7d67"
)

if not archive.exists():
    urlretrieve(url, archive)

with archive.open("rb") as file:
    actual_sha256 = hashlib.file_digest(file, "sha256").hexdigest()

if actual_sha256 != expected_sha256:
    raise ValueError("Dataset checksum mismatch. Delete data.zip and run again.")

with ZipFile(archive) as file:
    file.extractall(".")

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.set_num_threads(2)
device = torch.device("cpu")

normalize = transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225],
)

baseline_transform = transforms.Compose([
    transforms.Resize(
        (200, 200), interpolation=transforms.InterpolationMode.BILINEAR
    ),
    transforms.ToTensor(),
    normalize,
])

train_dataset = datasets.ImageFolder("data/train", transform=baseline_transform)
evaluation_dataset = datasets.ImageFolder("data/test", transform=baseline_transform)

assert len(train_dataset) == 800
assert len(evaluation_dataset) == 201
assert train_dataset.class_to_idx == evaluation_dataset.class_to_idx == {
    "curly": 0,
    "straight": 1,
}

train_loader = DataLoader(
    train_dataset,
    batch_size=20,
    shuffle=True,
    num_workers=0,
    generator=torch.Generator().manual_seed(SEED),
)

evaluation_loader = DataLoader(
    evaluation_dataset,
    batch_size=20,
    shuffle=False,
    num_workers=0,
)

#Q1. Which loss function matches the model?

class HairModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=0)
        self.pool = nn.MaxPool2d(kernel_size=2)
        self.hidden = nn.Linear(32 * 99 * 99, 64)
        self.output = nn.Linear(64, 1)

    def forward(self, images):
        features = torch.relu(self.conv(images))
        features = self.pool(features)
        features = features.flatten(start_dim=1)
        features = torch.relu(self.hidden(features))
        return self.output(features)


model = HairModel().to(device)
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.002, momentum=0.8)

print("Q1:", type(criterion).__name__)

#Q2. How many trainable parameters are there?
parameter_count = sum(parameter.numel() for parameter in model.parameters())
print("Q2:", parameter_count)

#Q3. What is the median baseline training accuracy?
def evaluate():
    model.eval()
    total_loss = 0.0
    correct = 0
    total_images = 0

    with torch.no_grad():
        for images, labels in evaluation_loader:
            images = images.to(device)
            targets = labels.to(device=device, dtype=torch.float32).unsqueeze(1)

            logits = model(images)
            loss = criterion(logits, targets)
            predictions = torch.sigmoid(logits) >= 0.5

            batch_size = images.size(0)
            total_loss += loss.item() * batch_size
            correct += (predictions == targets.bool()).sum().item()
            total_images += batch_size

    return total_loss / total_images, correct / total_images


def train_phase(loader, phase_name):
    history = {
        "train_loss": [],
        "train_accuracy": [],
        "evaluation_loss": [],
        "evaluation_accuracy": [],
    }

    for epoch in range(1, 11):
        model.train()
        total_loss = 0.0
        correct = 0
        total_images = 0

        for images, labels in loader:
            images = images.to(device)
            targets = labels.to(device=device, dtype=torch.float32).unsqueeze(1)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            batch_size = images.size(0)
            predictions = torch.sigmoid(logits.detach()) >= 0.5
            total_loss += loss.item() * batch_size
            correct += (predictions == targets.bool()).sum().item()
            total_images += batch_size

        evaluation_loss, evaluation_accuracy = evaluate()

        history["train_loss"].append(total_loss / total_images)
        history["train_accuracy"].append(correct / total_images)
        history["evaluation_loss"].append(evaluation_loss)
        history["evaluation_accuracy"].append(evaluation_accuracy)

        print(
            f"{phase_name} epoch {epoch:02d}/10 | "
            f"train accuracy: {history['train_accuracy'][-1]:.4f} | "
            f"evaluation accuracy: {evaluation_accuracy:.4f}",
            flush=True,
        )

    return history


baseline_history = train_phase(train_loader, "Baseline")
baseline_path = Path("history_baseline.json")
baseline_path.write_text(
    json.dumps(baseline_history, indent=2) + "\n",
    encoding="utf-8",
)

baseline_results = json.loads(baseline_path.read_text(encoding="utf-8"))
q3 = np.median(baseline_results["train_accuracy"])
print(f"Q3: {q3:.2f}")

#Q4. What is the population standard deviation of baseline training loss?
q4 = np.std(baseline_results["train_loss"], ddof=0)
print(f"Q4: {q4:.3f}")


#Q5. What is the mean evaluation loss after adding augmentation?
augmented_transform = transforms.Compose([
    transforms.Resize(
        (200, 200), interpolation=transforms.InterpolationMode.BILINEAR
    ),
    transforms.RandomRotation(
        50, interpolation=transforms.InterpolationMode.NEAREST
    ),
    transforms.RandomResizedCrop(
        200,
        scale=(0.9, 1.0),
        ratio=(0.9, 1.1),
        interpolation=transforms.InterpolationMode.BILINEAR,
    ),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    normalize,
])

augmented_dataset = datasets.ImageFolder("data/train", transform=augmented_transform)
augmented_loader = DataLoader(
    augmented_dataset,
    batch_size=20,
    shuffle=True,
    num_workers=0,
    generator=torch.Generator().manual_seed(SEED + 1),
)

augmented_history = train_phase(augmented_loader, "Augmented")
augmented_path = Path("history_augmented.json")
augmented_path.write_text(
    json.dumps(augmented_history, indent=2) + "\n",
    encoding="utf-8",
)

augmented_results = json.loads(augmented_path.read_text(encoding="utf-8"))
q5 = np.mean(augmented_results["evaluation_loss"])
print(f"Q5: {q5:.3f}")


#Q6. What is the mean evaluation accuracy over the last five augmented epochs?
last_five_accuracies = augmented_results["evaluation_accuracy"][-5:]
q6 = np.mean(last_five_accuracies)
print(f"Q6: {q6:.2f}")