from datetime import datetime
from ..extensions import db


class Prediction(db.Model):
    __tablename__ = "predictions"
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"))
    model_version_id = db.Column(db.Integer, db.ForeignKey("model_versions.id"))
    input_json = db.Column(db.JSON)
    predicted_class = db.Column(db.String(80))
    confidence = db.Column(db.Float)
    status = db.Column(db.String(20), default="success")
    is_demo = db.Column(db.Boolean, default=False)
    batch_id = db.Column(db.String(36), index=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
