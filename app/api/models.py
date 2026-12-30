import os
import pandas as pd
from flask import Blueprint, request, jsonify, current_app, send_file
from ..extensions import db
from ..models.model import ModelVersion, ModelMetric
from ..models.dataset import DatasetVersion
from ..ml.explain import shap_summary
from ..utils.decorators import admin_required, user_required

bp = Blueprint("models", __name__)


@bp.get("/models")
@admin_required
def list_models():
    return jsonify([
        {
            "id": m.id,
            "name": m.name,
            "algorithm": m.algorithm,
            "status": m.status,
            "version": m.version,
            "chain_tx": m.chain_tx_hash,
        }
        for m in ModelVersion.query.all()
    ])


@bp.get("/models/compare")
@user_required
def compare():
    rows = db.session.query(ModelVersion, ModelMetric).join(ModelMetric).all()
    return jsonify([
        {
            "id": mv.id,
            "name": mv.name,
            "algorithm": mv.algorithm,
            "status": mv.status,
            "accuracy": m.accuracy,
            "precision": m.precision,
            "recall": m.recall,
            "f1": m.f1,
            "roc_auc": m.roc_auc,
            "cv_mean": sum(m.cv_scores) / len(m.cv_scores) if m.cv_scores else None,
        }
        for mv, m in rows
    ])


@bp.get("/models/<int:mid>/metrics")
@user_required
def metrics(mid):
    m = ModelMetric.query.filter_by(model_version_id=mid).first_or_404()
    return jsonify(
        accuracy=m.accuracy,
        precision=m.precision,
        recall=m.recall,
        f1=m.f1,
        roc_auc=m.roc_auc,
        confusion_matrix=m.confusion_matrix,
        classification_report=m.classification_report,
        cv_scores=m.cv_scores,
        plots=m.plot_paths,
    )


@bp.patch("/models/<int:mid>/status")
@admin_required
def set_status(mid):
    mv = ModelVersion.query.get_or_404(mid)
    new_status = (request.json or {}).get("status", "active")
    if new_status == "active":
        ModelVersion.query.filter(ModelVersion.id != mid, ModelVersion.status == "active").update(
            {"status": "trained"}
        )
    mv.status = new_status
    db.session.commit()
    return jsonify(status=mv.status)


@bp.get("/models/<int:mid>/plots/<plot_name>")
@user_required
def get_plot(mid, plot_name):
    m = ModelMetric.query.filter_by(model_version_id=mid).first_or_404()
    path = (m.plot_paths or {}).get(plot_name)
    if not path or not os.path.exists(path):
        return jsonify(error="Not found"), 404
    return send_file(os.path.abspath(path), mimetype="image/png")


@bp.get("/models/<int:mid>/explain")
@user_required
def explain(mid):
    mv = ModelVersion.query.get_or_404(mid)
    dv = DatasetVersion.query.get_or_404(mv.dataset_version_id)
    df = pd.read_csv(dv.file_path)
    X = df.sample(min(150, len(df)), random_state=1)
    target_col = (mv.params_json or {}).get("target_col", "delay_risk")
    result = shap_summary(
        mv.artifact_path,
        mv.pipeline_path,
        X,
        current_app.config["PLOT_FOLDER"],
        tag=f"shap_{mid}",
        target_col=target_col,
    )
    return jsonify(result)
