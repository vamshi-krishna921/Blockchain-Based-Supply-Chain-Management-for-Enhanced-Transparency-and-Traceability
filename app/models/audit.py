from datetime import datetime
from ..extensions import db


class AuditLog(db.Model):
    __tablename__ = "audit_logs"
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"))
    action = db.Column(db.String(80))
    resource = db.Column(db.String(120))
    details_json = db.Column(db.JSON)
    ip = db.Column(db.String(45))
    user_agent = db.Column(db.String(255))
    tx_hash = db.Column(db.String(66))
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
