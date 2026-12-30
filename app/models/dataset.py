from datetime import datetime
from ..extensions import db


class Dataset(db.Model):
    __tablename__ = "datasets"
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(120), nullable=False)
    description = db.Column(db.Text)
    owner_id = db.Column(db.Integer, db.ForeignKey("users.id"))
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    versions = db.relationship("DatasetVersion", backref="dataset", lazy="dynamic")


class DatasetVersion(db.Model):
    __tablename__ = "dataset_versions"
    id = db.Column(db.Integer, primary_key=True)
    dataset_id = db.Column(db.Integer, db.ForeignKey("datasets.id"), nullable=False)
    version_no = db.Column(db.Integer, nullable=False)
    file_path = db.Column(db.String(500), nullable=False)
    file_hash = db.Column(db.String(64), nullable=False)
    chain_tx_hash = db.Column(db.String(66))           # on-chain anchor
    rows = db.Column(db.Integer)
    cols = db.Column(db.Integer)
    schema_json = db.Column(db.JSON)
    status = db.Column(db.String(20), default="uploaded")
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    __table_args__ = (db.UniqueConstraint("dataset_id", "version_no"),)


class PreprocessingConfig(db.Model):
    __tablename__ = "preprocessing_configs"
    id = db.Column(db.Integer, primary_key=True)
    dataset_version_id = db.Column(db.Integer, db.ForeignKey("dataset_versions.id"))
    config_json = db.Column(db.JSON, nullable=False)
    status = db.Column(db.String(20), default="completed")
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
