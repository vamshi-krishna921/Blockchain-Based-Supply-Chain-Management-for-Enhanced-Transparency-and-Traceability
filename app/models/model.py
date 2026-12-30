from datetime import datetime
from ..extensions import db


class ModelVersion(db.Model):
    __tablename__ = "model_versions"
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(120))
    algorithm = db.Column(db.String(60))
    version = db.Column(db.Integer, default=1)
    dataset_version_id = db.Column(db.Integer, db.ForeignKey("dataset_versions.id"))
    preprocessing_config_id = db.Column(db.Integer, db.ForeignKey("preprocessing_configs.id"))
    params_json = db.Column(db.JSON)
    artifact_path = db.Column(db.String(500))
    pipeline_path = db.Column(db.String(500))
    artifact_hash = db.Column(db.String(64))
    chain_tx_hash = db.Column(db.String(66))
    status = db.Column(db.String(20), default="trained")   # trained/active/deployed/inactive
    created_by = db.Column(db.Integer, db.ForeignKey("users.id"))
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    metrics = db.relationship("ModelMetric", backref="model", uselist=False)


class ModelMetric(db.Model):
    __tablename__ = "model_metrics"
    id = db.Column(db.Integer, primary_key=True)
    model_version_id = db.Column(db.Integer, db.ForeignKey("model_versions.id"))
    accuracy = db.Column(db.Float)
    precision = db.Column(db.Float)
    recall = db.Column(db.Float)
    f1 = db.Column(db.Float)
    roc_auc = db.Column(db.Float)
    confusion_matrix = db.Column(db.JSON)
    classification_report = db.Column(db.JSON)
    cv_scores = db.Column(db.JSON)
    plot_paths = db.Column(db.JSON)
