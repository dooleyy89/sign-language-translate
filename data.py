import csv
from pathlib import Path

data_dir = Path("data/signs.csv")

# save coordinates for each landmark
landmarks = []
counter = 0

# 21 landmarks, save each landmark's coordinate
for i in range(21):
    landmarks.extend([
        f'x{i}',
        f'y{i}',
        f'z{i}'
    ])

landmarks.append("label")
