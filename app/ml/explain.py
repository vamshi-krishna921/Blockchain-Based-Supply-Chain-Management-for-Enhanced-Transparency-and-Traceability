import os
import joblib
import numpy as np
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .preprocess import ID_COLUMNS


def shap_summary(model_path, pipe_path, X_sample, plot_dir, tag="shap", target_col="delay_risk"):
    model = joblib.load(model_path)
    pipe = joblib.load(pipe_path)
    drop_cols = [c for c in ([target_col] + list(ID_COLUMNS)) if c in X_sample.columns]
    X_clean = X_sample.drop(columns=drop_cols) if drop_cols else X_sample
    X_t = pipe.transform(X_clean)
    if hasattr(X_t, "toarray"):
        X_t = X_t.toarray()

    try:
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(X_t)
    except Exception:
        bg = X_t[: min(15, len(X_t))]
        explainer = shap.KernelExplainer(model.predict_proba, bg)
        sv = explainer.shap_values(X_t[: min(20, len(X_t))])
        X_t = X_t[: min(20, len(X_t))]

    try:
        names = [str(n) for n in pipe.get_feature_names_out()]
    except Exception:
        names = [f"f{i}" for i in range(X_t.shape[1])]

    # Normalize shap_values shape across binary / multiclass / 3D arrays
    if isinstance(sv, list):
        sv_arr = np.mean([np.abs(s) for s in sv], axis=0)
        sv_plot = sv[0]
    elif isinstance(sv, np.ndarray) and sv.ndim == 3:
        sv_arr = np.mean(np.abs(sv), axis=2)
        sv_plot = sv[:, :, 0]
    else:
        sv_arr = np.abs(sv)
        sv_plot = sv

    fig = plt.figure(figsize=(8, 5))
    shap.summary_plot(sv_plot, X_t, feature_names=names, show=False)
    os.makedirs(plot_dir, exist_ok=True)
    p = os.path.join(plot_dir, f"{tag}_summary.png")
    fig.savefig(p, bbox_inches="tight", dpi=140)
    plt.close(fig)

    mean_imp = np.abs(sv_arr).mean(axis=0)
    top = dict(sorted(zip(names, [float(v) for v in mean_imp]), key=lambda x: -x[1])[:15])
    return {"plot": p, "top_features": top}
