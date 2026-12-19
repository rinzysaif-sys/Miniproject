"""Dataset is included in dataset/ folder. This script only prints its location."""
from pathlib import Path
p = Path(__file__).resolve().parent / "dataset" / "Crop recommendation dataset.csv"
if p.exists():
    print(f"Dataset is already included: {p}")
else:
    print("Dataset file is missing. Download it from: https://data.mendeley.com/datasets/vynxnppr7j/1")
