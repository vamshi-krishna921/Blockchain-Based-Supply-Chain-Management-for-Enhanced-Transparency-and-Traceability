import hashlib
import os
import uuid
import pandas as pd
from flask import current_app
from ..extensions import db
from ..models.dataset import Dataset, DatasetVersion


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def register_existing_dataset(name: str, description: str, path: str, owner_id: int, chain=None):
    """Register an existing CSV file (e.g. generated datasets) into the database idempotently."""
    ds = Dataset.query.filter_by(name=name).first()
    if ds and ds.versions.count() > 0:
        return ds.versions.first()
    if not ds:
        ds = Dataset(name=name, description=description, owner_id=owner_id)
        db.session.add(ds)
        db.session.flush()

    df = pd.read_csv(path)
    schema = {c: str(df[c].dtype) for c in df.columns}
    fhash = sha256_file(path)

    tx_hash = None
    if chain:
        try:
            rcpt = chain.anchor_artifact(fhash, "dataset")
            tx_hash = rcpt.transactionHash.hex()
        except Exception as e:
            current_app.logger.warning(f"anchor failed: {e}")

    dv = DatasetVersion(
        dataset_id=ds.id,
        version_no=1,
        file_path=path,
        file_hash=fhash,
        chain_tx_hash=tx_hash,
        rows=len(df),
        cols=len(df.columns),
        schema_json=schema,
        status="validated",
    )
    db.session.add(dv)
    db.session.commit()
    return dv


def upload_dataset(name, description, file_storage, owner_id, chain=None):
    ds = Dataset.query.filter_by(name=name).first() or Dataset(
        name=name, description=description, owner_id=owner_id
    )
    db.session.add(ds)
    db.session.flush()
    next_ver = (ds.versions.count() or 0) + 1

    fname = f"{uuid.uuid4().hex}_{file_storage.filename}"
    path = os.path.join(current_app.config["UPLOAD_FOLDER"], fname)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    file_storage.save(path)

    df = pd.read_csv(path)
    schema = {c: str(df[c].dtype) for c in df.columns}
    fhash = sha256_file(path)

    tx_hash = None
    if chain:
        try:
            rcpt = chain.anchor_artifact(fhash, "dataset")
            tx_hash = rcpt.transactionHash.hex()
        except Exception as e:
            current_app.logger.warning(f"anchor failed: {e}")

    dv = DatasetVersion(
        dataset_id=ds.id,
        version_no=next_ver,
        file_path=path,
        file_hash=fhash,
        chain_tx_hash=tx_hash,
        rows=len(df),
        cols=len(df.columns),
        schema_json=schema,
        status="uploaded",
    )
    db.session.add(dv)
    db.session.commit()
    return dv
