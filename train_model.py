import pandas as pd
import torch,torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# read the dataset
dataset = pd.read_csv("data/signs.csv")

# separate labels from features
# inputs
X = dataset.drop(columns=["label"]).values.astype("float32")

# correct labels
y = dataset["label"].astype(str).str.strip().str.upper()

# get each unique letter in the dataset
classes = sorted(y.unique())

# set the letter as the key, and the number as the value
# to learn which output corresponds to each letter
class_to_index = {letter: i for i, letter in enumerate(classes)}

# replace text labels to numbers (e.g. A = 0, B = 1)
y = y.map(class_to_index).values

# split the dataset into training & test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# convert data into pytorch tensors
# calculations require float point values
X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)

# classes are represented as integers
y_train = torch.tensor(y_train, dtype=torch.long)
y_test = torch.tensor(y_test, dtype=torch.long)

# organizes training input with correct label
train_ds = TensorDataset(X_train, y_train)

# grabs samples from train_dataset in batches
train_loader = DataLoader(
    train_ds,
    batch_size=32,
    shuffle=True
)

# MLP class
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

# create mlp
model = MLP(input_size=63, num_classes=len(classes))

# function that trains the model
def train_model(model, train_loader, X_test,
                 y_test, num_epochs=100, lr=1e-3):

    # loss function
    criterion = nn.CrossEntropyLoss()

    # updates parameters
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(num_epochs):
        # switch model to training mode
        model.train()

        # iterate through batches
        for inputs, labels in train_loader:
            # pass a batch, calculate loss 
            # to determine how parameters change
            outputs = model(inputs)
            loss = criterion(outputs, labels)

            # clear gradients from previous batch
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


        # evaluate the model on test data
        # switch model to eval mode
        model.eval()

        with torch.no_grad():
            outputs = model(X_test)
            predictions = torch.argmax(outputs, dim=1)

        acc = accuracy_score(y_test.numpy(), predictions.numpy())
        
    #print(f"test acc: {acc * 100:.2f}%")

    # save the trained model's information to .pth file
    torch.save(
        { # return model parameters (w&b), class names, size of input
            "model_state_dict": model.state_dict(),
            "classes": classes,
            "input_size": X_test.shape[1]
        },
        "asl_model.pth"
    )

# train the model
train_model(model, train_loader, X_test, y_test)