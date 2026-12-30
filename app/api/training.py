import threading
import uuid
from flask import Blueprint, request, jsonify, current_app
from flask_jwt_extended import get_jwt
from ..tasks.training_tasks import train_model, run_training_pipeline
from ..tasks.celery_app import celery
from ..utils.decorators import admin_required, audit

bp = Blueprint("training", __name__)

_LOCAL_TASKS = {}


def _run_local_task(app, task_id, kwargs):
    _LOCAL_TASKS[task_id] = {"state": "PROGRESS", "info": {"step": "starting"}}
    try:
        res = run_training_pipeline(
            app,
            **kwargs,
            progress_cb=lambda step: _LOCAL_TASKS.update({task_id: {"state": "PROGRESS", "info": {"step": step}}}),
        )
        _LOCAL_TASKS[task_id] = {"state": "SUCCESS", "info": res}
    except Exception as e:
        _LOCAL_TASKS[task_id] = {"state": "FAILURE", "info": {"error": str(e)}}


@bp.post("/train")
@admin_required
@audit("TRAIN_MODEL")
def train():
    d = request.json or {}
    uid = int(get_jwt()["sub"])
    if train_model is not None and celery is not None:
        try:
            task = train_model.delay(
                d["dataset_version_id"],
                d.get("preprocessing_config_id"),
                d["algorithm"],
                d["target_col"],
                tune=d.get("tune", False),
                cv_folds=d.get("cv_folds", 5),
                user_id=uid,
            )
            return jsonify(task_id=task.id), 202
        except Exception:
            pass

    # Fallback local background thread when Redis/Celery is unavailable
    task_id = uuid.uuid4().hex
    app = current_app._get_current_object()
    kwargs = {
        "dataset_version_id": d["dataset_version_id"],
        "preprocessing_config_id": d.get("preprocessing_config_id"),
        "algorithm": d["algorithm"],
        "target_col": d["target_col"],
        "tune": d.get("tune", False),
        "cv_folds": d.get("cv_folds", 5),
        "user_id": uid,
    }
    t = threading.Thread(target=_run_local_task, args=(app, task_id, kwargs), daemon=True)
    t.start()
    return jsonify(task_id=task_id), 202


@bp.get("/tasks/<task_id>")
@admin_required
def task_status(task_id):
    if task_id in _LOCAL_TASKS:
        return jsonify(_LOCAL_TASKS[task_id])
    if celery is not None:
        res = celery.AsyncResult(task_id)
        return jsonify(state=res.state, info=res.info)
    return jsonify(state="PENDING", info={})
