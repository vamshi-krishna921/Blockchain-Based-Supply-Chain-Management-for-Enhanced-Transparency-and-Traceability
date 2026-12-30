import hashlib
import os
import uuid
import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder

from .celery_app import celery
from ..extensions import db
from ..ml.algorithms import ALGORITHMS, PARAM_GRIDS
from ..ml.plots import save_plots
from ..ml.preprocess import ID_COLUMNS, build_preprocessor, clean
from ..models.dataset import DatasetVersion, PreprocessingConfig
from ..models.model import ModelMetric, ModelVersion


def run_training_pipeline(
    app,
    dataset_version_id: int,
    preprocessing_config_id: int,
    algorithm: str,
    target_col: str,
    tune: bool = False,
    cv_folds: int = 5,
    user_id: int = None,
    progress_cb=None,
):
    """Execute end-to-end ML training, evaluation, plotting, and on-chain anchoring."""
    with app.app_context():
        if progress_cb:
            progress_cb("loading")
        dv = DatasetVersion.query.get_or_404(dataset_version_id)
        pc = PreprocessingConfig.query.get(preprocessing_config_id) if preprocessing_config_id else None
        cfg = (pc.config_json if pc else None) or {}

        df = clean(pd.read_csv(dv.file_path), cfg)
        drop_cols = [target_col] + [c for c in ID_COLUMNS if c in df.columns and c != target_col]
        X = df.drop(columns=drop_cols)
        y_raw = df[target_col]

        le = LabelEncoder()
        y = le.fit_transform(y_raw.astype(str))
        class_names = [str(c) for c in le.classes_]

        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y if len(class_names) < 20 else None
        )

        pre, _, _ = build_preprocessor(df, target_col, cfg)
        X_tr_t = pre.fit_transform(X_tr)
        X_te_t = pre.transform(X_te)

        if progress_cb:
            progress_cb("training")
        model = ALGORITHMS[algorithm]({})
        if tune and algorithm in PARAM_GRIDS:
            cv = StratifiedKFold(n_splits=min(cv_folds, 5), shuffle=True, random_state=42)
            gs = GridSearchCV(model, PARAM_GRIDS[algorithm], cv=cv, scoring="f1_weighted", n_jobs=-1)
            gs.fit(X_tr_t, y_tr)
            model, best_params = gs.best_estimator_, gs.best_params_
        else:
            model.fit(X_tr_t, y_tr)
            best_params = {}

        cv_obj = StratifiedKFold(n_splits=min(cv_folds, 5), shuffle=True, random_state=42)
        cv_scores = [float(s) for s in cross_val_score(model, X_tr_t, y_tr, cv=cv_obj, scoring="accuracy")]

        if progress_cb:
            progress_cb("evaluating")
        y_pred = model.predict(X_te_t)
        y_proba = model.predict_proba(X_te_t) if hasattr(model, "predict_proba") else None

        roc_val = None
        if y_proba is not None:
            try:
                if len(class_names) == 2:
                    roc_val = float(roc_auc_score(y_te, y_proba[:, 1]))
                else:
                    roc_val = float(roc_auc_score(y_te, y_proba, multi_class="ovr", average="weighted"))
            except Exception:
                roc_val = None

        metrics = {
            "accuracy": float(accuracy_score(y_te, y_pred)),
            "precision": float(precision_score(y_te, y_pred, average="weighted", zero_division=0)),
            "recall": float(recall_score(y_te, y_pred, average="weighted", zero_division=0)),
            "f1": float(f1_score(y_te, y_pred, average="weighted", zero_division=0)),
            "roc_auc": roc_val,
            "confusion_matrix": confusion_matrix(y_te, y_pred).tolist(),
            "classification_report": classification_report(
                y_te, y_pred, target_names=class_names, output_dict=True, zero_division=0
            ),
        }

        mid = uuid.uuid4().hex
        os.makedirs(app.config["MODEL_FOLDER"], exist_ok=True)
        mpath = os.path.join(app.config["MODEL_FOLDER"], f"{mid}_model.joblib")
        ppath = os.path.join(app.config["MODEL_FOLDER"], f"{mid}_pre.joblib")
        joblib.dump(model, mpath)
        joblib.dump(pre, ppath)

        if progress_cb:
            progress_cb("plots")
        plot_paths = save_plots(
            metrics, y_te, y_pred, y_proba, app.config["PLOT_FOLDER"], mid, class_names=class_names
        )

        with open(mpath, "rb") as f:
            mhash = hashlib.sha256(f.read()).hexdigest()
        tx_hash = None
        if getattr(app, "chain", None):
            try:
                rcpt = app.chain.anchor_artifact(mhash, "model")
                tx_hash = rcpt.transactionHash.hex()
            except Exception as e:
                app.logger.warning(f"model anchor failed: {e}")

        params_saved = dict(best_params)
        params_saved["label_classes"] = class_names
        params_saved["target_col"] = target_col

        existing_count = ModelVersion.query.filter_by(algorithm=algorithm).count()
        mv = ModelVersion(
            name=f"{algorithm}-v{existing_count + 1}",
            algorithm=algorithm,
            version=existing_count + 1,
            dataset_version_id=dataset_version_id,
            preprocessing_config_id=preprocessing_config_id,
            params_json=params_saved,
            artifact_path=mpath,
            pipeline_path=ppath,
            artifact_hash=mhash,
            chain_tx_hash=tx_hash,
            status="active" if ModelVersion.query.filter_by(status="active").count() == 0 else "trained",
            created_by=user_id,
        )
        db.session.add(mv)
        db.session.flush()
        db.session.add(
            ModelMetric(
                model_version_id=mv.id,
                accuracy=metrics["accuracy"],
                precision=metrics["precision"],
                recall=metrics["recall"],
                f1=metrics["f1"],
                roc_auc=metrics["roc_auc"],
                confusion_matrix=metrics["confusion_matrix"],
                classification_report=metrics["classification_report"],
                cv_scores=cv_scores,
                plot_paths=plot_paths,
            )
        )
        db.session.commit()
        return {
            "model_version_id": mv.id,
            "name": mv.name,
            "algorithm": algorithm,
            "metrics": metrics,
            "cv_scores": cv_scores,
            "plots": plot_paths,
            "chain_tx": tx_hash,
        }


if celery is not None:
    @celery.task(bind=True, name="train_model")
    def train_model(
        self,
        dataset_version_id,
        preprocessing_config_id,
        algorithm,
        target_col,
        tune=False,
        cv_folds=5,
        user_id=None,
    ):
        from .. import create_app
        app = create_app()
        return run_training_pipeline(
            app,
            dataset_version_id,
            preprocessing_config_id,
            algorithm,
            target_col,
            tune=tune,
            cv_folds=cv_folds,
            user_id=user_id,
            progress_cb=lambda step: self.update_state(state="PROGRESS", meta={"step": step}),
        )
else:
    train_model = None
