"""Compute predictive and rule metrics across stream phases and checkpoints."""

from sklearn.metrics import average_precision_score


def predictive_metrics(labels, scores, alerts):
    positive = labels == 1
    alerted = alerts == 1
    tp = int((positive & alerted).sum())
    fp = int((~positive & alerted).sum())
    fn = int(positive.sum()) - tp
    tn = len(labels) - tp - fp - fn
    f1_denominator = 2 * tp + fp + fn
    return dict(
        positives=tp + fn, prevalence=(tp + fn) / len(labels),
        ap=float(average_precision_score(labels, scores)) if tp + fn else None,
        precision=tp / (tp + fp) if tp + fp else None,
        recall=tp / (tp + fn) if tp + fn else None,
        f1=2 * tp / f1_denominator if f1_denominator else None,
        false_alarm_rate=fp / (fp + tn) if fp + tn else None,
        tp=tp, fp=fp, tn=tn, fn=fn,
    )


def summarize(block, scope, scorers):
    for name, (learner, _) in scorers.items():
        metrics = dict(scope=scope, method=name, rows=len(block),
                       first_position=int(block.position.iloc[0]), last_position=int(block.position.iloc[-1]))
        metrics.update(predictive_metrics(block.label, block[name], block[name + "_alert"]))
        metrics.update(score_seconds=float(block[name + "_score_seconds"].sum()),
                       update_model=learner, update_seconds=float(block[learner + "_update_seconds"].sum()))
        if learner == "unimneuron":
            created = int(block.rule_created.sum())
            metrics.update(rule_count=int(block.rule_count.iloc[-1]),
                           rule_creations=created, rule_creation_rate=created / len(block))
        yield metrics


def checkpoint_metrics(rows, size, scorers):
    for start in range(0, len(rows), size):
        end = min(start + size, len(rows))
        yield from summarize(rows.iloc[start:end], "window", scorers)
        yield from summarize(rows.iloc[:end], "cumulative", scorers)
