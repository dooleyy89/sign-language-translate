import pandas as pd
import torch,torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

dataset = pd.read_csv("data/signs.csv")

X = dataset.drop(columns=["label"]).values.astype("float32")
y = dataset["label"].astype(str).str.strip().str.upper()

classes = sorted(y.unique())
class_to_index = {letter: i for i, letter in enumerate(classes)}

y = y.map(class_to_index).values

print("Letters:", classes)
print("Samples:", len(X))
print("Features per sample:", X.shape[1])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)

y_train = torch.tensor(y_train, dtype=torch.long)
y_test = torch.tensor(y_test, dtype=torch.long)

train_ds = TensorDataset(X_train, y_train)

train_loader = DataLoader(
    train_ds,
    batch_size=32,
    shuffle=True
)

class MLP(nn.Module):
    def __init__(self, input_size, num_classes):
        super().__init__()

        self.fc1 = nn.Linear(input_size, 128)
        self.relu1 = nn.ReLU()

        self.fc2 = nn.Linear(128, 64)
        self.relu2 = nn.ReLU()

        self.fc3 = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu1(x)

        x = self.fc2(x)
        x = self.relu2(x)

        x = self.fc3(x)

        return x

model = MLP(input_size=63, num_classes=len(classes))

def train_model(model, train_loader, X_test,
                 y_test, num_epochs=100, lr=1e-3):

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(num_epochs):
        model.train()

        loss_total = 0.0

        for inputs, labels in train_loader:
            outputs = model(inputs)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            loss_total += loss.item()

        model.eval()

        with torch.no_grad():
            outputs = model(X_test)
            predictions = torch.argmax(outputs, dim=1)

        acc = accuracy_score(y_test.numpy(), predictions.numpy())
        #print(f"test acc: {acc * 100:.2f}%")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "classes": classes,
            "input_size": X_test.shape[1]
        },
        "asl_model.pth"
    )

train_model(model, train_loader, X_test, y_test)