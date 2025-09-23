import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from PIL import UnidentifiedImageError

train_dir = r"C:\Users\musta\Downloads\Compressed\TrashBox-main\TrashBox-main\TrashBox_train_dataset_subfolders"
val_dir   = r"C:\Users\musta\Downloads\Compressed\TrashBox-testandvalid-main\TrashBox-testandvalid-main\TrashBox_testandvalid_set_fixed\val"
test_dir  = r"C:\Users\musta\Downloads\Compressed\TrashBox-testandvalid-main\TrashBox-testandvalid-main\TrashBox_testandvalid_set_fixed\test"

batch_size = 32
num_epochs = 15
learning_rate = 0.0001
#edge 1=11 edge2=2 learning rate=0.2
#edge 1=25
transform = transforms.Compose([
    transforms.Resize((300, 300)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

class SafeImageFolder(datasets.ImageFolder):
    def __getitem__(self, index):
        path, target = self.samples[index]
        try:
            sample = self.loader(path)
            if transform is not None:
                sample = transform(sample)
        except (UnidentifiedImageError, OSError):
            print(f"⚠️ Skipping bad image: {path}")
            sample = torch.zeros(3, 300, 300)
        return sample, target

train_dataset = SafeImageFolder(train_dir, transform=transform)
val_dataset   = SafeImageFolder(val_dir, transform=transform)
test_dataset  = SafeImageFolder(test_dir, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader   = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
test_loader  = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = models.efficientnet_b3(pretrained=True)
num_features = model.classifier[1].in_features
model.classifier[1] = nn.Linear(num_features, len(train_dataset.classes))
model = model.to(device)

criterion = nn.CrossEntropyLoss()
#weghts=11 

optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

for epoch in range(num_epochs):
    model.train()
    running_loss, running_corrects = 0, 0

    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        _, preds = torch.max(outputs, 1)
        running_loss += loss.item() * inputs.size(0)
        running_corrects += torch.sum(preds == labels.data)

    epoch_loss = running_loss / len(train_dataset)
    epoch_acc = running_corrects.double() / len(train_dataset)

    model.eval()
    val_corrects = 0
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            val_corrects += torch.sum(preds == labels.data)

    val_acc = val_corrects.double() / len(val_dataset)

    print(f"Epoch {epoch+1}/{num_epochs} "
          f"Train Loss: {epoch_loss:.4f} "
          f"Train Acc: {epoch_acc:.4f} "
          f"Val Acc: {val_acc:.4f}")
    torch.save(model.state_dict(), "trash_classifier_17.pth")
    print("✅ Model saved as trash_classifier_17.pth")

torch.save(model.state_dict(), "trash_classifier_17.pth")
print("✅ Model saved as trash_classifier_17.pth")
