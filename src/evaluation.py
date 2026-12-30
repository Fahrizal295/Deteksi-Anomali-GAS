"""Binary confusion counts shared by research evaluation."""

from sklearn.metrics import confusion_matrix


def binary_confusion_counts(actual, predicted) -> tuple[int, int, int, int]:
    """Return TN, FP, FN, TP with normal first and anomaly second."""
    tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[False, True]).ravel()
    return int(tn), int(fp), int(fn), int(tp)
