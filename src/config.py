from pathlib import Path

RANDOM_STATE = 42
ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "dataset" / "home-credit-default-risk"
if not (DATA_DIR / "application_train.csv").exists():
    DATA_DIR = Path("/kaggle/input/home-credit-default-risk")

PROCESSED_DIR = ROOT / "dataset" / "processed"
MODELS_DIR = ROOT / "models"
FIG_DIR = ROOT / "reports" / "figures"
for d in (PROCESSED_DIR, MODELS_DIR / "baseline", FIG_DIR):
    d.mkdir(parents=True, exist_ok=True)