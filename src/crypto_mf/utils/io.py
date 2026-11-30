"""表格读写：统一建父目录、统一 UTF-8。"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_csv(path: Path, **kw) -> pd.DataFrame:
    return pd.read_csv(path, **kw)


def save_csv(df: pd.DataFrame, path: Path, index: bool = False) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=index)
    return path
