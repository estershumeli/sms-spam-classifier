import pandas as pd
import csv
from pathlib import Path
import urllib.request
import zipfile


class DataLoader:
    def __init__(self, file_path: str):
        self.file_path = file_path

    def _ensure_dataset(self) -> None:
        target = Path(self.file_path)

        if target.exists():
            return

        target.parent.mkdir(parents=True, exist_ok=True)

        url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"
        zip_path = target.parent / "smsspamcollection.zip"

        print("⬇ Dataset not found. Downloading from UCI...")
        urllib.request.urlretrieve(url, zip_path)

        print("📦 Extracting dataset...")
        with zipfile.ZipFile(zip_path, "r") as z:
            z.extractall(target.parent)

        extracted = target.parent / "SMSSpamCollection"
        if extracted != target:
            extracted.replace(target)

        try:
            zip_path.unlink()
        except Exception:
            pass

        print(f"✅ Dataset ready at: {target}")

    def load_data(self):
        # IMPORTANT: everything below must be indented INSIDE this method
        self._ensure_dataset()

        df = pd.read_csv(
            self.file_path,
            sep="\t",
            header=None,
            names=["label", "message"],
            encoding="utf-8",
            engine="python",
            quoting=csv.QUOTE_NONE,
            on_bad_lines="skip"
        )

        X = df["message"]
        y = df["label"].map({"ham": 0, "spam": 1})

        return X, y



