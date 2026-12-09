import numpy as np
import torch,torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from pathlib import Path

# read the dataset
dataset = Path("data/words")

# stores landmark recordings
sequences = []

# stores word identifier
labels = []

# finds folders inside data and sorts names
classes = sorted(folder.name for folder in dataset.iterdir() if folder.is_dir())

# assigns a number to each label
class_to_label = {
    word:idx for idx, word in enumerate(classes)
}

# load recordings
for word in classes:
    word_dir = dataset / word

    for file in word_dir.glob("*.npy"): # for every file inside the folder
        sequence = np.load(file) # load recording

        if sequence.shape != (40, 227):
            print("skipping invalid file")
            continue

        sequences.append(sequence)
        labels.append(class_to_label[word])

# convert recordings into arrays

# input data
X = np.array(sequences, dtype=np.float32)
# output label
y = np.array(labels, dtype=np.int64)

# split the dataset into training & test sets
indices = np.arange(len(X))
# splits data 70:30 for training
train_idx, temp_idx = train_test_split(
    indices, test_size=0.3, random_state=42, stratify=y
)

# splits remaining 30% in half for validation and test data
val_idx, test_idx = train_test_split(
    temp_idx, test_size=0.5, random_state=42, stratify=y[temp_idx]
)

X_train, y_train = X[train_idx], y[train_idx]
X_val, y_val = X[val_idx], y[val_idx]
X_test, y_test = X[test_idx], y[test_idx]


# convert data into pytorch tensors
train_data = TensorDataset(
    torch.tensor(X_train),
    torch.tensor(y_train)
)

val_data = TensorDataset(
    torch.tensor(X_val),
    torch.tensor(y_val)
)

test_data = TensorDataset(
    torch.tensor(X_test),
    torch.tensor(y_test)
)

# create dataloaders
train_loader = DataLoader(train_data, batch_size=16, shuffle=True)
val_loader = DataLoader(val_data, batch_size=16)
test_loader = DataLoader(test_data, batch_size=16)

# LSTM class
# 227 input
class LSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size = input_size,
            hidden_size = hidden_size,
            num_layers=2,
            batch_first=True,
            dropout=0.2
        )

        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        output, (hidden, cell) = self.lstm(x)

        last_output = output[:, -1, :]

        output = self.fc(last_output)

        return output

# create LSTM
model = LSTM(input_size=227, hidden_size=128, num_classes=len(classes))

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

epochs = 50
best_val_acc = 0.0

for epoch in range(epochs):
        # switch model to training mode
        model.train()

        total_loss = 0

        for inputs, targets in train_loader:
            # clear gradients from previous batch
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)

            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        # evaluate the model on test data
        # switch model to eval mode
        model.eval()

        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, targets in val_loader:
                outputs = model(inputs)
                predictions = torch.argmax(outputs, dim=1)

                correct += (predictions == targets).sum().item()
                total += targets.size(0)

        val_accuracy = correct/total
        avg_loss = total_loss/len(train_loader)
        if val_accuracy > best_val_acc:
            best_val_acc = val_accuracy
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "classes": classes,
                    "input_size": 227,
                    "hidden_size": 128
                }, "asl_lstm.pth"
            )
        

# test the model
checkpoint = torch.load("asl_lstm.pth", map_location="cpu", weights_only=True)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

correct = 0
total = 0

with torch.no_grad():
    for inputs, targets in test_loader:
        outputs = model(inputs)
        predictions = torch.argmax(outputs,dim=1)
        correct += (predictions == targets).sum().item()
        total += targets.size(0)

test_acc = correct / total
print(f"Test acc: {test_acc:.2%}")