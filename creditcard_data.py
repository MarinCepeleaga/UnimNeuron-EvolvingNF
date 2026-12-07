"""Load, audit, and scale the chronological Credit Card stream."""

import numpy as np
import pandas as pd

from experiment_io import digest


FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]


def load_data(path, *, allow_missing_features=False):
    df = pd.read_csv(path)
    if set(df.columns) != set(FEATURES + ["Time", "Class"]):
        raise ValueError("Unexpected CSV schema")
    if len(df) <= 10000 or not df.Class.isin([0, 1]).all():
        raise ValueError("Insufficient rows or invalid labels")
    required = df[["Time", "Class"]] if allow_missing_features else df
    if not np.isfinite(required.to_numpy(dtype=float)).all() or np.isinf(df.to_numpy(dtype=float)).any():
        raise ValueError("Missing/non-finite data: review before continuing")
    if (df.Amount < 0).any():
        raise ValueError("Negative Amount")
    report = dict(rows=len(df), columns=len(df.columns),
                  missing_values=int(df.isna().sum().sum()),
                  duplicate_rows=int(df.duplicated().sum()),
                  original_time_sorted=bool(df.Time.is_monotonic_increasing),
                  time_span_seconds=float(df.Time.max() - df.Time.min()),
                  sha256=digest(path), segments={})
    df["original_row"] = np.arange(1, len(df) + 1)
    df = df.sort_values("Time", kind="stable").reset_index(drop=True)
    for name, a, b in [("warmup", 0, 5000), ("calibration", 5000, 10000),
                       ("test", 10000, len(df))]:
        block = df.iloc[a:b]
        report["segments"][name] = dict(rows=len(block),
            normal=int((block.Class == 0).sum()), fraud=int(block.Class.sum()),
            first_position=a + 1, last_position=b)
    return df, report


def raw_features(df):
    x = df[FEATURES].to_numpy(dtype=float, copy=True)
    x[:, -1] = np.log1p(x[:, -1])
    return x


class FrozenScaler:
    def __init__(self, warm_normal):
        x = raw_features(warm_normal)
        if not len(x) or np.isnan(x).all(axis=0).any():
            raise ValueError("Warm-up needs at least one valid normal value for every feature")
        self.median = np.nanmedian(x, axis=0)
        self.scale = np.subtract(*np.nanpercentile(x, [75, 25], axis=0))
        self.scale = np.where(self.scale == 0, np.nanstd(x, axis=0), self.scale)
        self.scale = np.where(self.scale == 0, 1., self.scale)

    def transform(self, frame):
        x = raw_features(frame)
        x = np.where(np.isnan(x), self.median, x)
        return .5 + np.arctan((x - self.median) / self.scale) / np.pi
