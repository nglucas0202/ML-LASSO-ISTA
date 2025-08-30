import numpy as np

from .lower_level_utils import get_homeworks_path
from pathlib import Path

def load_dataset(dataset: str, small: bool = False):
    # First check current directory
    data_path: Path = get_homeworks_path() / "data"

    if data_path is None:
        print("Could not find dataset. Please run from within 446 hw folder.")
        exit(0)

    if dataset.lower() == "crime":
        import pandas as pd
        df_train = pd.read_table(data_path / "crime-data" / "crime-train.txt")
        df_test = pd.read_table(data_path / "crime-data" / "crime-test.txt")
        return df_train, df_test
