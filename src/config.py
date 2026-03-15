## 配置.py
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).parent

DATA_ROOT = PROJECT_ROOT / "../Pokemon Data"
CSV_INPUT = DATA_ROOT / "pokemon.csv"
CSV_OUTPUT = DATA_ROOT / "multilabel_data.csv"
IMAGE_ROOT = DATA_ROOT / "Original"
CLASSIFY_OUTPUT = DATA_ROOT / "Classify_type"
MODEL_SAVE_DIR = Path("models")
IMAGE_FOLDERS = ["Images", "Ex-images"]

TYPES = ['Normal', 'Fire', 'Water', 'Electric', 'Grass', 'Ice',
         'Fighting', 'Poison', 'Ground', 'Flying', 'Psychic', 'Bug',
         'Rock', 'Ghost', 'Dragon', 'Dark', 'Steel', 'Fairy']

MODEL_NAME = "ViT-B-32"
PRETRAINED = "openai"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BATCH_SIZE = 32
LR = 5e-4
EPOCHS = 50
VAL_SPLIT = 0.3
PATIENCE = 15
