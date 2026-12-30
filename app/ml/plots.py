import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve, auc, precision_recall_curve, ConfusionMatrixDisplay
from sklearn.preprocessing import label_binarize


def save_plots(metrics, y_true, y_pred, y_proba, plot_dir, tag, class_names=None):
    os.makedirs(plot_dir, exist_ok=True)
    paths = {}

    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(
        np.array(metrics["confusion_matrix"]),
        display_labels=class_names if class_names is not None else None,
    )
    disp.plot(ax=ax, cmap="Blues", values_format="d")
    ax.set_title("Confusion Matrix")
    p = os.path.join(plot_dir, f"{tag}_cm.png")
    fig.savefig(p, bbox_inches="tight", dpi=140)
    plt.close(fig)
    paths["confusion_matrix"] = p

    names = ["accuracy", "precision", "recall", "f1"]
    vals = [metrics[n] for n in names]
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(names, vals, color=["#2563EB", "#059669", "#7C3AED", "#0D9488"])
    ax.set_ylim(0, 1.08)
    ax.set_title("Classification Performance Metrics")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", fontsize=9)
    p = os.path.join(plot_dir, f"{tag}_metrics.png")
    fig.savefig(p, bbox_inches="tight", dpi=140)
    plt.close(fig)
    paths["metrics"] = p

    if y_proba is not None:
        n_classes = y_proba.shape[1]
        if n_classes == 2:
            fpr, tpr, _ = roc_curve(y_true, y_proba[:, 1])
            fig, ax = plt.subplots(figsize=(5, 5))
            ax.plot(fpr, tpr, label=f"AUC={auc(fpr, tpr):.3f}", lw=2)
            ax.plot([0, 1], [0, 1], "--", color="gray")
            ax.set_title("ROC Curve")
            ax.set_xlabel("False Positive Rate")
            ax.set_ylabel("True Positive Rate")
            ax.legend()
            p = os.path.join(plot_dir, f"{tag}_roc.png")
            fig.savefig(p, bbox_inches="tight", dpi=140)
            plt.close(fig)
            paths["roc"] = p

            prec, rec, _ = precision_recall_curve(y_true, y_proba[:, 1])
            fig, ax = plt.subplots(figsize=(5, 5))
            ax.plot(rec, prec, lw=2)
            ax.set_title("Precision-Recall Curve")
            ax.set_xlabel("Recall")
            ax.set_ylabel("Precision")
            p = os.path.join(plot_dir, f"{tag}_pr.png")
            fig.savefig(p, bbox_inches="tight", dpi=140)
            plt.close(fig)
            paths["pr"] = p
        elif n_classes > 2:
            y_bin = label_binarize(y_true, classes=list(range(n_classes)))
            fig, ax = plt.subplots(figsize=(6, 5))
            for i in range(n_classes):
                fpr, tpr, _ = roc_curve(y_bin[:, i], y_proba[:, i])
                lbl = class_names[i] if class_names is not None else f"Class {i}"
                ax.plot(fpr, tpr, lw=2, label=f"{lbl} (AUC={auc(fpr, tpr):.3f})")
            ax.plot([0, 1], [0, 1], "--", color="gray")
            ax.set_title("Multi-Class ROC Curve (OvR)")
            ax.set_xlabel("False Positive Rate")
            ax.set_ylabel("True Positive Rate")
            ax.legend(fontsize=8)
            p = os.path.join(plot_dir, f"{tag}_roc.png")
            fig.savefig(p, bbox_inches="tight", dpi=140)
            plt.close(fig)
            paths["roc"] = p

            fig, ax = plt.subplots(figsize=(6, 5))
            for i in range(n_classes):
                prec, rec, _ = precision_recall_curve(y_bin[:, i], y_proba[:, i])
                lbl = class_names[i] if class_names is not None else f"Class {i}"
                ax.plot(rec, prec, lw=2, label=lbl)
            ax.set_title("Multi-Class Precision-Recall Curve")
            ax.set_xlabel("Recall")
            ax.set_ylabel("Precision")
            ax.legend(fontsize=8)
            p = os.path.join(plot_dir, f"{tag}_pr.png")
            fig.savefig(p, bbox_inches="tight", dpi=140)
            plt.close(fig)
            paths["pr"] = p

    return paths
