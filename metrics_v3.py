"""Extended metrics without changing M6 output contracts."""
import numpy as np
from sklearn.metrics import roc_auc_score
from anomaly_metrics import summarize as original_summarize


def summarize(block, scope, scorers):
    for row in original_summarize(block, scope, scorers):
        row['roc_auc'] = (float(roc_auc_score(block.label, block[row['method']]))
                          if len(np.unique(block.label)) == 2 else None)
        yield row


def checkpoints(rows, size, scorers):
    for start in range(0, len(rows), size):
        end = min(start + size, len(rows))
        yield from summarize(rows.iloc[start:end], 'window', scorers)
        yield from summarize(rows.iloc[:end], 'cumulative', scorers)
