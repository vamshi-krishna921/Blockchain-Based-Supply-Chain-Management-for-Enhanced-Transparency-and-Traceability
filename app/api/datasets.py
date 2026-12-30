import os
import pandas as pd
from flask import Blueprint, request, jsonify, current_app, send_file
from flask_jwt_extended import get_jwt
from ..extensions import db
from ..models.dataset import Dataset, DatasetVersion, PreprocessingConfig
from ..services.dataset_service import upload_dataset
from ..utils.decorators import admin_required, audit

bp = Blueprint("datasets", __name__)


@bp.post("/datasets/upload")
@admin_required
@audit("UPLOAD_DATASET")
def upload():
    file = request.files.get("file")
    name = request.form.get("name", file.filename if file else "")
    desc = request.form.get("description", "")
    try:
        dv = upload_dataset(
            name, desc, file, owner_id=int(get_jwt()["sub"]), chain=getattr(current_app, "chain", None)
        )
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    return (
        jsonify(
            id=dv.id,
            dataset_id=dv.dataset_id,
            version_no=dv.version_no,
            rows=dv.rows,
            cols=dv.cols,
            file_hash=dv.file_hash,
            chain_tx=dv.chain_tx_hash,
        ),
        201,
    )


@bp.get("/datasets")
@admin_required
def list_datasets():
    return jsonify([
        {
            "id": d.id,
            "name": d.name,
            "description": d.description,
            "versions": d.versions.count(),
            "created_at": d.created_at.isoformat(),
        }
        for d in Dataset.query.all()
    ])


@bp.get("/datasets/<int:ds_id>/versions")
@admin_required
def versions(ds_id):
    return jsonify([
        {
            "id": v.id,
            "version_no": v.version_no,
            "rows": v.rows,
            "cols": v.cols,
            "file_hash": v.file_hash,
            "status": v.status,
            "chain_tx": v.chain_tx_hash,
        }
        for v in DatasetVersion.query.filter_by(dataset_id=ds_id).all()
    ])


@bp.get("/datasets/<int:ds_id>/preview")
@admin_required
def preview(ds_id):
    dv = DatasetVersion.query.filter_by(dataset_id=ds_id).order_by(DatasetVersion.version_no.desc()).first_or_404()
    df = pd.read_csv(dv.file_path, nrows=25)
    return jsonify(columns=list(df.columns), rows=df.to_dict(orient="records"), total_rows=dv.rows)


@bp.get("/datasets/<int:ds_id>/download")
@admin_required
def download(ds_id):
    dv = DatasetVersion.query.filter_by(dataset_id=ds_id).order_by(DatasetVersion.version_no.desc()).first_or_404()
    if not os.path.exists(dv.file_path):
        return jsonify(error="File not found"), 404
    return send_file(os.path.abspath(dv.file_path), as_attachment=True)


@bp.post("/preprocessing")
@admin_required
@audit("CREATE_PREPROCESSING")
def create_preprocessing():
    d = request.json or {}
    pc = PreprocessingConfig(
        dataset_version_id=d["dataset_version_id"],
        config_json=d.get("config", {}),
        status="completed",
    )
    db.session.add(pc)
    db.session.commit()
    return jsonify(id=pc.id), 201
