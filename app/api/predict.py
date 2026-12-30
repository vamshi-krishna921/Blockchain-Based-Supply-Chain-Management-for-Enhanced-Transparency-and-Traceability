import io
import pandas as pd
from flask import Blueprint, request, jsonify, Response
from flask_jwt_extended import get_jwt
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from ..models.prediction import Prediction
from ..services.dataset_service import validate_csv_upload
from ..services.predict_service import predict_single, predict_bulk
from ..utils.decorators import user_required, audit

bp = Blueprint("predict", __name__)


@bp.post("/predict/single")
@user_required
@audit("PREDICT_SINGLE")
def predict_one():
    d = request.json or {}
    rec = predict_single(d["model_id"], d["input"], int(get_jwt()["sub"]))
    return jsonify(id=rec.id, predicted_class=rec.predicted_class, confidence=rec.confidence)


@bp.post("/predict/bulk")
@user_required
@audit("PREDICT_BULK")
def predict_many():
    model_id = int(request.form["model_id"])
    file = request.files.get("file")
    try:
        validate_csv_upload(file)
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    df = pd.read_csv(file)
    batch = predict_bulk(model_id, df, int(get_jwt()["sub"]))
    return jsonify(batch_id=batch, rows=len(df)), 201


@bp.get("/predictions")
@user_required
def history():
    uid = int(get_jwt()["sub"])
    rows = Prediction.query.filter_by(user_id=uid).order_by(Prediction.created_at.desc()).limit(200).all()
    return jsonify([
        {
            "id": r.id,
            "predicted_class": r.predicted_class,
            "confidence": r.confidence,
            "batch_id": r.batch_id,
            "is_demo": r.is_demo,
            "created_at": r.created_at.isoformat(),
        }
        for r in rows
    ])


@bp.get("/predictions/export/<batch_id>.<fmt>")
@user_required
def export(batch_id, fmt):
    claims = get_jwt()
    uid = int(claims["sub"])
    role = claims.get("role")
    q = Prediction.query.filter_by(batch_id=batch_id)
    if role != "admin":
        q = q.filter_by(user_id=uid)
    rows = q.all()
    if not rows:
        return jsonify(error="Prediction batch not found"), 404
    if fmt == "csv":
        df = pd.DataFrame([
            {
                "input": r.input_json,
                "predicted_class": r.predicted_class,
                "confidence": r.confidence,
                "is_demo": r.is_demo,
                "created_at": r.created_at,
            }
            for r in rows
        ])
        buf = io.StringIO()
        df.to_csv(buf, index=False)
        return Response(
            buf.getvalue(),
            mimetype="text/csv",
            headers={"Content-Disposition": f"attachment;filename={batch_id}.csv"},
        )
    if fmt == "pdf":
        buf = io.BytesIO()
        c = canvas.Canvas(buf, pagesize=letter)
        c.setFont("Helvetica-Bold", 14)
        c.drawString(50, 750, f"SCM Prediction Report — Batch {batch_id[:12]}")
        c.setFont("Helvetica", 10)
        y = 720
        for idx, r in enumerate(rows[:40], 1):
            conf_str = f"{r.confidence * 100:.1f}%" if r.confidence is not None else "N/A"
            c.drawString(50, y, f"{idx}. Class: {r.predicted_class} | Confidence: {conf_str} | {r.created_at}")
            y -= 18
            if y < 60:
                c.showPage()
                y = 750
        c.save()
        buf.seek(0)
        return Response(
            buf.getvalue(),
            mimetype="application/pdf",
            headers={"Content-Disposition": f"attachment;filename={batch_id}.pdf"},
        )
    return jsonify(error="Unsupported format"), 400
