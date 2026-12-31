import hashlib
import io
import json
import os
import uuid
from datetime import datetime

import pandas as pd
import psutil
from flask import (
    Blueprint,
    Response,
    abort,
    current_app,
    flash,
    g,
    redirect,
    render_template,
    request,
    send_file,
    session,
    url_for,
)
from flask_wtf.csrf import generate_csrf
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from .extensions import db
from .ml.algorithms import ALGORITHMS
from .ml.explain import shap_summary
from .models.audit import AuditLog
from .models.dataset import Dataset, DatasetVersion, PreprocessingConfig
from .models.model import ModelMetric, ModelVersion
from .models.prediction import Prediction
from .models.supplychain import ChainEvent, Product
from .models.user import User
from .models.wallet import Wallet, WalletTransaction
from .services import auth_service
from .services.dataset_service import upload_dataset, validate_csv_upload
from .services.predict_service import convert_to_usd, predict_bulk, predict_single, resolve_distance_km
from .services.wallet_service import admin_credit_wallet, get_or_create_wallet
from .tasks.training_tasks import run_training_pipeline
from .utils.decorators import dashboard_endpoint_for_role, web_login_required

web_bp = Blueprint("web", __name__)


def _rotate_csrf_token() -> None:
    """Invalidate any pre-authentication CSRF token and issue a fresh one."""
    session.pop("csrf_token", None)
    if hasattr(g, "csrf_token"):
        delattr(g, "csrf_token")
    generate_csrf()


def _log_web_audit(action: str, resource: str, details: dict = None):
    try:
        db.session.add(
            AuditLog(
                user_id=session.get("user_id"),
                action=action,
                resource=resource,
                details_json=details,
                ip=request.remote_addr,
                user_agent=(request.user_agent.string or "")[:250],
            )
        )
        db.session.commit()
    except Exception:
        db.session.rollback()


@web_bp.app_context_processor
def inject_globals():
    uid = session.get("user_id")
    current_user = User.query.get(uid) if uid else None
    enable_demo = (
        current_app.config.get("FLASK_ENV") != "production"
        and current_app.config.get("ENABLE_DEMO_LOGIN", False)
    )
    return {
        "current_user": current_user,
        "enable_demo": enable_demo,
    }


# ---------------------------------------------------------------------------
# Public Landing & Auth
# ---------------------------------------------------------------------------
@web_bp.route("/favicon.ico")
def favicon():
    return Response(status=204)


@web_bp.route("/")
def index():
    stats = {
        "datasets": Dataset.query.count(),
        "models": ModelVersion.query.count(),
        "products": Product.query.count(),
        "predictions": Prediction.query.count(),
    }
    return render_template("landing.html", stats=stats)


@web_bp.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        ident = (request.form.get("identifier") or "").strip()
        pw = request.form.get("password") or ""
        u = User.query.filter((User.email == ident) | (User.username == ident)).first()
        if not u or not u.is_active or not u.check_password(pw):
            flash("Invalid email/username or password.", "danger")
            return render_template("auth/login.html"), 401
        u.last_login = datetime.utcnow()
        db.session.commit()
        _rotate_csrf_token()
        session["user_id"] = u.id
        session["user_role"] = u.role
        session["username"] = u.username
        _log_web_audit("WEB_LOGIN", "/login", {"role": u.role})
        flash(f"Welcome back, {u.username}.", "success")
        return redirect(url_for(dashboard_endpoint_for_role(u.role)))
    return render_template("auth/login.html")


@web_bp.route("/demo-login/<role>")
def demo_login(role):
    if (
        current_app.config.get("FLASK_ENV") == "production"
        or not current_app.config.get("ENABLE_DEMO_LOGIN", False)
    ):
        abort(403, description="Demo login is disabled.")
    role_emails = {
        "admin": "admin@academicsuccess.com",
        "sender": "sender@academicsuccess.com",
        "transporter": "transporter@academicsuccess.com",
        "receiver": "receiver@academicsuccess.com",
        "user": "demo@academicsuccess.com",
    }
    target_email = role_emails.get(role, "demo@academicsuccess.com")
    u = User.query.filter_by(email=target_email).first()
    if not u:
        flash("Demo account not seeded. Run seed command.", "danger")
        return redirect(url_for("web.login"))
    u.last_login = datetime.utcnow()
    db.session.commit()
    _rotate_csrf_token()
    session["user_id"] = u.id
    session["user_role"] = u.role
    session["username"] = u.username
    _log_web_audit("DEMO_LOGIN", f"/demo-login/{role}", {"email": target_email})
    flash(f"Signed in as Demo {u.role.title()} ({u.email}).", "info")
    return redirect(url_for(dashboard_endpoint_for_role(u.role)))


@web_bp.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = (request.form.get("username") or "").strip()
        email = (request.form.get("email") or "").strip()
        mobile = (request.form.get("mobile") or "").strip()
        pw = request.form.get("password") or ""
        role = (request.form.get("role") or "sender").strip().lower()
        if role not in ("sender", "transporter", "receiver"):
            role = "sender"
        if not username or not email or len(pw) < 6:
            flash("Please provide username, valid email, and password (min 6 chars).", "danger")
            return render_template("auth/register.html"), 400
        if User.query.filter((User.email == email) | (User.username == username)).first():
            flash("An account with that email or username already exists.", "warning")
            return render_template("auth/register.html"), 409
        auth_service.create_user(username, email, pw, mobile=mobile, role=role)
        flash("Registration successful! Please sign in.", "success")
        return redirect(url_for("web.login"))
    return render_template("auth/register.html")


@web_bp.route("/forgot-password", methods=["GET", "POST"])
def forgot_password():
    if request.method == "POST":
        email = (request.form.get("email") or "").strip()
        u = User.query.filter_by(email=email).first()
        if u:
            auth_service.make_reset_token(u)
        flash("If that email is registered, a password reset link has been issued.", "info")
    return render_template("auth/forgot_password.html")


@web_bp.route("/reset-password/<token>", methods=["GET", "POST"])
def reset_password(token):
    u = auth_service.verify_reset_token(token)
    if not u:
        flash("Invalid or expired reset token.", "danger")
        return redirect(url_for("web.login"))
    if request.method == "POST":
        pw = request.form.get("new_password") or ""
        if len(pw) < 6:
            flash("Password must be at least 6 characters.", "danger")
        elif auth_service.consume_reset_token(token, pw):
            flash("Password updated successfully. Please sign in.", "success")
            return redirect(url_for("web.login"))
        else:
            flash("Invalid or expired reset token.", "danger")
            return redirect(url_for("web.login"))
    return render_template("auth/reset_password.html", token=token)


@web_bp.route("/logout", methods=["POST"])
def logout():
    _log_web_audit("WEB_LOGOUT", "/logout")
    session.clear()
    flash("You have been securely logged out.", "info")
    return redirect(url_for("web.login"))


# ---------------------------------------------------------------------------
# Plot Image Serving
# ---------------------------------------------------------------------------
@web_bp.route("/plots/<int:mid>/<plot_name>")
@web_login_required()
def serve_plot(mid, plot_name):
    m = ModelMetric.query.filter_by(model_version_id=mid).first_or_404()
    path = (m.plot_paths or {}).get(plot_name)
    if not path or not os.path.exists(path):
        return "Plot not found", 404
    return send_file(os.path.abspath(path), mimetype="image/png")


@web_bp.route("/plots/shap/<int:mid>")
@web_login_required()
def serve_shap_plot(mid):
    p = os.path.join(current_app.config["PLOT_FOLDER"], f"shap_{mid}_summary.png")
    if not os.path.exists(p):
        return "SHAP plot not found", 404
    return send_file(os.path.abspath(p), mimetype="image/png")


# ---------------------------------------------------------------------------
# Admin Dashboard & Modules
# ---------------------------------------------------------------------------
@web_bp.route("/admin/dashboard")
@web_login_required("admin")
def admin_dashboard():
    stats = {
        "datasets": Dataset.query.count(),
        "dataset_versions": DatasetVersion.query.count(),
        "models": ModelVersion.query.count(),
        "active_models": ModelVersion.query.filter_by(status="active").count(),
        "users": User.query.filter_by(role="user").count(),
        "predictions": Prediction.query.count(),
        "products": Product.query.count(),
        "audits": AuditLog.query.count(),
    }
    recent_audits = AuditLog.query.order_by(AuditLog.created_at.desc()).limit(8).all()
    models = db.session.query(ModelVersion, ModelMetric).outerjoin(ModelMetric).order_by(ModelVersion.created_at.desc()).limit(6).all()
    return render_template("admin/dashboard.html", stats=stats, recent_audits=recent_audits, models=models)


@web_bp.route("/admin/datasets", methods=["GET", "POST"])
@web_login_required("admin")
def admin_datasets():
    if request.method == "POST":
        action = request.form.get("action", "upload")
        if action == "upload":
            f = request.files.get("file")
            name = (request.form.get("name") or (f.filename if f else "")).strip()
            desc = (request.form.get("description") or "").strip()
            try:
                dv = upload_dataset(name, desc, f, session["user_id"], chain=getattr(current_app, "chain", None))
                _log_web_audit("UPLOAD_DATASET", "/admin/datasets", {"dataset_version_id": dv.id})
                flash(f"Dataset '{name}' v{dv.version_no} uploaded ({dv.rows} rows).", "success")
            except ValueError as exc:
                flash(str(exc), "danger")
        elif action == "edit":
            ds_id = int(request.form.get("dataset_id"))
            ds = Dataset.query.get_or_404(ds_id)
            ds.name = (request.form.get("name") or ds.name).strip()
            ds.description = (request.form.get("description") or "").strip()
            db.session.commit()
            _log_web_audit("EDIT_DATASET", "/admin/datasets", {"dataset_id": ds_id})
            flash(f"Dataset '{ds.name}' updated.", "success")
        elif action == "delete":
            ds_id = int(request.form.get("dataset_id"))
            ds = Dataset.query.get_or_404(ds_id)
            DatasetVersion.query.filter_by(dataset_id=ds.id).delete()
            db.session.delete(ds)
            db.session.commit()
            _log_web_audit("DELETE_DATASET", "/admin/datasets", {"dataset_id": ds_id})
            flash("Dataset deleted.", "info")
        return redirect(url_for("web.admin_datasets"))

    datasets = Dataset.query.order_by(Dataset.created_at.desc()).all()
    preview_id = request.args.get("preview", type=int)
    preview_data = None
    if preview_id:
        dv = DatasetVersion.query.filter_by(dataset_id=preview_id).order_by(DatasetVersion.version_no.desc()).first()
        if dv and os.path.exists(dv.file_path):
            df = pd.read_csv(dv.file_path, nrows=15)
            preview_data = {"dv": dv, "columns": list(df.columns), "rows": df.to_dict(orient="records")}
    return render_template("admin/datasets.html", datasets=datasets, preview_data=preview_data)


@web_bp.route("/admin/datasets/<int:ds_id>/download")
@web_login_required("admin")
def admin_dataset_download(ds_id):
    dv = DatasetVersion.query.filter_by(dataset_id=ds_id).order_by(DatasetVersion.version_no.desc()).first_or_404()
    return send_file(os.path.abspath(dv.file_path), as_attachment=True)


@web_bp.route("/admin/preprocessing", methods=["GET", "POST"])
@web_login_required("admin")
def admin_preprocessing():
    if request.method == "POST":
        dv_id = int(request.form.get("dataset_version_id"))
        cfg = {
            "num_impute": request.form.get("num_impute", "median"),
            "normalize": request.form.get("normalize") == "on",
            "drop_duplicates": request.form.get("drop_duplicates") == "on",
            "drop_na_rows": request.form.get("drop_na_rows") == "on",
        }
        pc = PreprocessingConfig(dataset_version_id=dv_id, config_json=cfg, status="completed")
        db.session.add(pc)
        db.session.commit()
        _log_web_audit("PREPROCESSING_CONFIG", "/admin/preprocessing", {"id": pc.id})
        flash(f"Preprocessing pipeline #{pc.id} saved and ready for training.", "success")
        return redirect(url_for("web.admin_preprocessing"))

    versions = DatasetVersion.query.order_by(DatasetVersion.created_at.desc()).all()
    configs = PreprocessingConfig.query.order_by(PreprocessingConfig.created_at.desc()).all()
    return render_template("admin/preprocessing.html", versions=versions, configs=configs)


@web_bp.route("/admin/training", methods=["GET", "POST"])
@web_login_required("admin")
def admin_training():
    if request.method == "POST":
        dv_id = int(request.form.get("dataset_version_id"))
        pc_id = request.form.get("preprocessing_config_id", type=int)
        algos = request.form.getlist("algorithms")
        target_col = request.form.get("target_col", "delay_risk")
        tune = request.form.get("tune") == "on"
        cv_folds = int(request.form.get("cv_folds", 5))
        if not algos:
            flash("Select at least one algorithm to train.", "warning")
            return redirect(url_for("web.admin_training"))

        trained = []
        for algo in algos:
            res = run_training_pipeline(
                current_app._get_current_object(),
                dv_id,
                pc_id,
                algo,
                target_col,
                tune=tune,
                cv_folds=cv_folds,
                user_id=session["user_id"],
            )
            trained.append(f"{algo} ({res['metrics']['accuracy']*100:.1f}%)")
        _log_web_audit("TRAIN_MODELS", "/admin/training", {"algorithms": algos})
        flash("Trained: " + ", ".join(trained), "success")
        return redirect(url_for("web.admin_models"))

    versions = DatasetVersion.query.order_by(DatasetVersion.created_at.desc()).all()
    configs = PreprocessingConfig.query.order_by(PreprocessingConfig.created_at.desc()).all()
    return render_template("admin/training.html", versions=versions, configs=configs, algorithms=list(ALGORITHMS.keys()))


@web_bp.route("/admin/models", methods=["GET", "POST"])
@web_login_required("admin")
def admin_models():
    if request.method == "POST":
        mid = int(request.form.get("model_id"))
        status = request.form.get("status", "active")
        mv = ModelVersion.query.get_or_404(mid)
        if status == "active":
            ModelVersion.query.filter(ModelVersion.id != mid, ModelVersion.status == "active").update(
                {"status": "trained"}
            )
        mv.status = status
        db.session.commit()
        _log_web_audit("MODEL_STATUS", "/admin/models", {"model_id": mid, "status": status})
        flash(f"Model {mv.name} status set to '{status}'.", "success")
        return redirect(url_for("web.admin_models"))

    rows = db.session.query(ModelVersion, ModelMetric).outerjoin(ModelMetric).order_by(ModelVersion.created_at.desc()).all()
    return render_template("admin/models.html", rows=rows)


@web_bp.route("/admin/results")
@web_login_required("admin")
def admin_results():
    rows = db.session.query(ModelVersion, ModelMetric).join(ModelMetric).order_by(ModelVersion.created_at.desc()).all()
    selected_id = request.args.get("model_id", type=int)
    selected = None
    if selected_id:
        selected = db.session.query(ModelVersion, ModelMetric).join(ModelMetric).filter(ModelVersion.id == selected_id).first()
    elif rows:
        selected = rows[0]
    return render_template("admin/results.html", rows=rows, selected=selected)


@web_bp.route("/admin/supplychain", methods=["GET", "POST"])
@web_login_required("admin")
def admin_supplychain():
    if request.method == "POST":
        action = request.form.get("action")
        if action == "register":
            serial = request.form.get("serial", "").strip()
            receiver_username = (request.form.get("receiver_username") or "").strip() or None
            meta = {
                "origin": request.form.get("origin", "Shanghai"),
                "destination": request.form.get("destination", "Rotterdam"),
                "category": request.form.get("category", "Electronics"),
            }
            if Product.query.filter_by(serial=serial).first():
                flash("Product serial already exists.", "warning")
            else:
                mhash = hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()
                tx = "0x" + hashlib.sha256(f"reg:{serial}:{mhash}".encode()).hexdigest()
                db.session.add(Product(
                    serial=serial,
                    metadata_hash=mhash,
                    metadata_json=meta,
                    status="Manufactured",
                    current_owner=session["username"],
                    sender_username=session["username"],
                    receiver_username=receiver_username,
                    is_locked=True,
                    tx_hash=tx,
                ))
                db.session.add(ChainEvent(
                    event_type="Registered",
                    serial=serial,
                    from_address=session["username"],
                    to_address=receiver_username or session["username"],
                    actor_role="admin",
                    reason="Registered by Admin",
                    tx_hash=tx,
                ))
                db.session.commit()
                _log_web_audit("PRODUCT_REGISTER", "/admin/supplychain", {"serial": serial})
                flash(f"Product {serial} registered & anchored on-chain.", "success")
        elif action == "transfer":
            serial = request.form.get("serial", "").strip()
            new_owner = request.form.get("new_owner", "").strip()
            status = request.form.get("status", "In Transit")
            reason = (request.form.get("reason") or "").strip()
            if not reason:
                flash("Please provide a reason for modifying tracking details (visible to receiver).", "danger")
                return redirect(url_for("web.admin_supplychain"))
            p = Product.query.filter_by(serial=serial).first_or_404()
            prev = p.current_owner
            meta = dict(p.metadata_json or {})
            if request.form.get("origin"):
                meta["origin"] = request.form.get("origin").strip()
            if request.form.get("destination"):
                meta["destination"] = request.form.get("destination").strip()
            new_mhash = hashlib.sha256(json.dumps({**meta, "status": status, "owner": new_owner}, sort_keys=True).encode()).hexdigest()
            tx = "0x" + hashlib.sha256(f"xfer:{serial}:{new_owner}:{uuid.uuid4().hex}".encode()).hexdigest()
            p.prev_metadata_hash = p.metadata_hash
            p.metadata_hash = new_mhash
            p.metadata_json = meta
            p.current_owner = new_owner
            p.status = status
            p.admin_modified = True
            p.admin_change_reason = reason
            p.tx_hash = tx
            db.session.add(ChainEvent(
                event_type="AdminOverride",
                serial=serial,
                from_address=prev,
                to_address=new_owner,
                actor_role="admin",
                reason=reason,
                tx_hash=tx,
            ))
            db.session.commit()
            _log_web_audit("PRODUCT_TRANSFER", "/admin/supplychain", {"serial": serial, "to": new_owner, "reason": reason})
            flash(f"Product {serial} updated by Admin with recorded reason.", "success")
        return redirect(url_for("web.admin_supplychain"))

    products = Product.query.order_by(Product.updated_at.desc()).all()
    events = ChainEvent.query.order_by(ChainEvent.created_at.desc()).limit(25).all()
    return render_template("admin/supplychain.html", products=products, events=events)


@web_bp.route("/admin/users", methods=["GET", "POST"])
@web_login_required("admin")
def admin_users():
    if request.method == "POST":
        uid = int(request.form.get("user_id"))
        action = request.form.get("action")
        u = User.query.get_or_404(uid)
        if action == "toggle":
            u.is_active = not u.is_active
            db.session.commit()
            flash(f"User {u.username} {'activated' if u.is_active else 'deactivated'}.", "info")
        elif action == "delete" and u.id != session["user_id"]:
            Prediction.query.filter_by(user_id=u.id).delete()
            db.session.delete(u)
            db.session.commit()
            flash(f"User {u.username} deleted.", "warning")
        return redirect(url_for("web.admin_users"))

    users = User.query.order_by(User.created_at.desc()).all()
    predictions = db.session.query(Prediction, User).join(User, Prediction.user_id == User.id).order_by(Prediction.created_at.desc()).limit(50).all()
    return render_template("admin/users.html", users=users, predictions=predictions)


@web_bp.route("/admin/monitoring")
@web_login_required("admin")
def admin_monitoring():
    sys_metrics = {
        "cpu": psutil.cpu_percent(interval=0.1),
        "memory": psutil.virtual_memory().percent,
        "disk": psutil.disk_usage("/").percent,
    }
    audits = AuditLog.query.order_by(AuditLog.created_at.desc()).limit(60).all()
    return render_template("admin/monitoring.html", sys_metrics=sys_metrics, audits=audits)


@web_bp.route("/admin/splits")
@web_login_required("admin")
def admin_splits():
    versions = DatasetVersion.query.order_by(DatasetVersion.created_at.desc()).all()
    selected_id = request.args.get("dv_id", type=int) or (versions[0].id if versions else None)
    split_info = None
    if selected_id:
        dv = DatasetVersion.query.get(selected_id)
        if dv and os.path.exists(dv.file_path):
            df = pd.read_csv(dv.file_path)
            train_n = int(len(df) * 0.8)
            test_n = len(df) - train_n
            split_info = {
                "dv": dv,
                "total": len(df),
                "train_count": train_n,
                "test_count": test_n,
                "train_preview": df.head(8).to_dict(orient="records"),
                "test_preview": df.tail(8).to_dict(orient="records"),
                "columns": list(df.columns),
            }
    return render_template("admin/splits.html", versions=versions, split_info=split_info)


@web_bp.route("/admin/graphs")
@web_login_required("admin")
def admin_graphs():
    rows = db.session.query(ModelVersion, ModelMetric).join(ModelMetric).order_by(ModelVersion.created_at.desc()).all()
    # Compute real dataset & prediction distributions for the 10 interactive charts
    dv = DatasetVersion.query.first()
    class_dist = {}
    mode_dist = {}
    bc_dist = {}
    if dv and os.path.exists(dv.file_path):
        df = pd.read_csv(dv.file_path)
        if "delay_risk" in df.columns:
            class_dist = {str(k): int(v) for k, v in df["delay_risk"].value_counts().items()}
        if "transport_mode" in df.columns:
            mode_dist = {str(k): int(v) for k, v in df["transport_mode"].value_counts().items()}
        if "blockchain_verified" in df.columns:
            bc_dist = {str(k): int(v) for k, v in df["blockchain_verified"].value_counts().items()}
    preds = Prediction.query.order_by(Prediction.created_at.asc()).limit(30).all()
    pred_confs = [round((p.confidence or 0) * 100, 1) for p in preds]
    pred_labels = [f"#{p.id}" for p in preds]
    return render_template(
        "admin/graphs.html",
        rows=rows,
        class_dist=class_dist,
        mode_dist=mode_dist,
        bc_dist=bc_dist,
        pred_confs=pred_confs,
        pred_labels=pred_labels,
    )


@web_bp.route("/admin/settings", methods=["GET", "POST"])
@web_login_required("admin")
def admin_settings():
    admin_user = User.query.get_or_404(session["user_id"])
    if request.method == "POST":
        action = request.form.get("action")
        if action == "profile":
            admin_user.mobile = request.form.get("mobile", admin_user.mobile)
            admin_user.wallet_address = request.form.get("wallet_address", admin_user.wallet_address)
            new_pw = (request.form.get("new_password") or "").strip()
            if len(new_pw) >= 6:
                admin_user.set_password(new_pw)
            db.session.commit()
            _log_web_audit("ADMIN_PROFILE_UPDATE", "/admin/settings")
            flash("Admin profile updated.", "success")
        return redirect(url_for("web.admin_settings"))
    return render_template("admin/settings.html", admin_user=admin_user)


@web_bp.route("/admin/wallets")
@web_login_required("admin")
def admin_wallets():
    users = User.query.order_by(User.id.asc()).all()
    wallets = {u.id: get_or_create_wallet(u.id) for u in users}
    recent_txns = (
        db.session.query(WalletTransaction, Wallet, User)
        .join(Wallet, WalletTransaction.wallet_id == Wallet.id)
        .join(User, Wallet.user_id == User.id)
        .order_by(WalletTransaction.created_at.desc(), WalletTransaction.id.desc())
        .limit(40)
        .all()
    )
    return render_template("admin/wallets.html", users=users, wallets=wallets, recent_txns=recent_txns)


@web_bp.route("/admin/wallets/<int:user_id>/credit", methods=["POST"])
@web_login_required("admin")
def admin_wallet_credit(user_id):
    amount = request.form.get("amount", "")
    description = request.form.get("description", "")
    idem_key = (request.form.get("idempotency_key") or "").strip() or f"admin-credit-{user_id}-{uuid.uuid4().hex[:12]}"
    try:
        txn = admin_credit_wallet(
            admin_id=session["user_id"],
            user_id=user_id,
            amount=amount,
            description=description,
            idempotency_key=idem_key,
        )
        _log_web_audit(
            "ADMIN_WALLET_CREDIT",
            f"/admin/wallets/{user_id}/credit",
            {"amount": str(txn.amount), "idempotency_key": txn.idempotency_key},
        )
        flash(f"Credited {txn.amount} SIM_INR to user #{user_id}.", "success")
    except (ValueError, LookupError, PermissionError) as exc:
        flash(str(exc), "danger")
    return redirect(url_for("web.admin_wallets"))


# ---------------------------------------------------------------------------
# User Dashboard & Modules
# ---------------------------------------------------------------------------
@web_bp.route("/user/dashboard")
@web_login_required("user", "sender", "receiver", "admin")
def user_dashboard():
    uid = session["user_id"]
    total_preds = Prediction.query.filter_by(user_id=uid).count()
    demo_preds = Prediction.query.filter_by(user_id=uid, is_demo=True).count()
    recent = Prediction.query.filter_by(user_id=uid).order_by(Prediction.created_at.desc()).limit(8).all()
    active_model = ModelVersion.query.filter_by(status="active").first() or ModelVersion.query.first()
    return render_template(
        "user/dashboard.html",
        total_preds=total_preds,
        demo_preds=demo_preds,
        recent=recent,
        active_model=active_model,
    )


@web_bp.route("/user/profile", methods=["GET", "POST"])
@web_login_required("user", "sender", "receiver", "admin")
def user_profile():
    u = User.query.get_or_404(session["user_id"])
    if request.method == "POST":
        u.mobile = request.form.get("mobile", u.mobile)
        u.wallet_address = request.form.get("wallet_address", u.wallet_address)
        db.session.commit()
        flash("Profile updated.", "success")
        return redirect(url_for("web.user_profile"))
    return render_template("user/profile.html", user=u)


@web_bp.route("/user/predict", methods=["GET", "POST"])
@web_login_required("user", "sender", "receiver", "admin")
def user_predict():
    models = ModelVersion.query.filter(ModelVersion.status.in_(["active", "deployed", "trained"])).all()
    result = None
    batch_id = None
    form_data = None

    if request.method == "POST":
        mode = request.form.get("mode", "single")
        model_id = int(request.form.get("model_id"))
        if mode == "single":
            form_data = request.form
            cargo_currency = request.form.get("cargo_value_currency", "USD")
            cargo_value_usd = convert_to_usd(float(request.form.get("cargo_value_usd", 45000)), cargo_currency)
            raw_distance = (request.form.get("distance_km") or "").strip()
            distance_km = resolve_distance_km(
                request.form.get("origin_region"),
                request.form.get("destination_region"),
                raw_distance if raw_distance else None,
            )
            payload = {
                "origin_region": request.form.get("origin_region"),
                "destination_region": request.form.get("destination_region"),
                "transport_mode": request.form.get("transport_mode"),
                "carrier_tier": request.form.get("carrier_tier"),
                "blockchain_verified": request.form.get("blockchain_verified"),
                "smart_contract_sla": request.form.get("smart_contract_sla"),
                "temperature_controlled": request.form.get("temperature_controlled"),
                "distance_km": distance_km,
                "cargo_weight_kg": float(request.form.get("cargo_weight_kg", 1200)),
                "cargo_value_usd": cargo_value_usd,
                "customs_clearance_hours": float(request.form.get("customs_clearance_hours", 14)),
                "weather_risk_index": float(request.form.get("weather_risk_index", 3.5)),
                "port_congestion_index": float(request.form.get("port_congestion_index", 4.2)),
                "lead_time_days": int(request.form.get("lead_time_days", 12)),
            }
            try:
                result = predict_single(model_id, payload, session["user_id"])
                _log_web_audit("USER_PREDICT_SINGLE", "/user/predict", {"prediction_id": result.id})
                flash(f"Prediction completed: {result.predicted_class}", "success")
            except ValueError as exc:
                flash(str(exc), "danger")
        elif mode == "bulk":
            f = request.files.get("file")
            try:
                validate_csv_upload(f)
                df = pd.read_csv(f)
                batch_id = predict_bulk(model_id, df, session["user_id"])
                _log_web_audit("USER_PREDICT_BULK", "/user/predict", {"batch_id": batch_id, "rows": len(df)})
                flash(f"Bulk prediction complete ({len(df)} rows).", "success")
            except ValueError as exc:
                flash(str(exc), "danger")

    return render_template("user/predict.html", models=models, result=result, batch_id=batch_id, form_data=form_data)


@web_bp.route("/user/history")
@web_login_required("user", "sender", "receiver", "admin")
def user_history():
    rows = Prediction.query.filter_by(user_id=session["user_id"]).order_by(Prediction.id.asc()).limit(200).all()
    return render_template("user/history.html", rows=rows)


@web_bp.route("/user/history/export/<fmt>")
@web_login_required("user", "sender", "receiver", "admin")
def user_export_history(fmt):
    rows = Prediction.query.filter_by(user_id=session["user_id"]).order_by(Prediction.created_at.desc()).all()
    if fmt == "csv":
        df = pd.DataFrame([
            {
                "id": r.id,
                "predicted_class": r.predicted_class,
                "confidence": r.confidence,
                "is_demo": r.is_demo,
                "created_at": r.created_at.isoformat(),
            }
            for r in rows
        ])
        buf = io.StringIO()
        df.to_csv(buf, index=False)
        return Response(
            buf.getvalue(),
            mimetype="text/csv",
            headers={"Content-Disposition": "attachment;filename=prediction_history.csv"},
        )
    if fmt == "pdf":
        buf = io.BytesIO()
        c = canvas.Canvas(buf, pagesize=letter)
        c.setFont("Helvetica-Bold", 14)
        c.drawString(50, 750, "SCM Supply Chain Prediction History Report")
        c.setFont("Helvetica", 10)
        y = 720
        for r in rows[:40]:
            conf = f"{r.confidence * 100:.1f}%" if r.confidence else "N/A"
            tag = "[DEMO]" if r.is_demo else "[LIVE]"
            c.drawString(50, y, f"#{r.id} {tag} | {r.predicted_class} | Confidence: {conf} | {r.created_at}")
            y -= 18
            if y < 60:
                c.showPage()
                y = 750
        c.save()
        buf.seek(0)
        return Response(
            buf.getvalue(),
            mimetype="application/pdf",
            headers={"Content-Disposition": "attachment;filename=prediction_history.pdf"},
        )
    return "Unsupported format", 400


@web_bp.route("/user/performance")
@web_login_required("user", "sender", "receiver", "admin")
def user_performance():
    rows = db.session.query(ModelVersion, ModelMetric).join(ModelMetric).order_by(ModelVersion.created_at.desc()).all()
    selected_id = request.args.get("model_id", type=int)
    selected = None
    if selected_id:
        selected = db.session.query(ModelVersion, ModelMetric).join(ModelMetric).filter(ModelVersion.id == selected_id).first()
    elif rows:
        selected = rows[0]
    return render_template("user/performance.html", rows=rows, selected=selected)


@web_bp.route("/user/explain")
@web_login_required("user", "sender", "receiver", "admin")
def user_explain():
    models = ModelVersion.query.all()
    selected_id = request.args.get("model_id", type=int) or (models[0].id if models else None)
    shap_data = None
    selected_model = None
    if selected_id:
        mv = ModelVersion.query.get(selected_id)
        if mv and mv.dataset_version_id:
            selected_model = mv
            dv = DatasetVersion.query.get(mv.dataset_version_id)
            if dv and os.path.exists(dv.file_path):
                df = pd.read_csv(dv.file_path)
                X = df.sample(min(120, len(df)), random_state=1)
                target_col = (mv.params_json or {}).get("target_col", "delay_risk")
                shap_data = shap_summary(
                    mv.artifact_path,
                    mv.pipeline_path,
                    X,
                    current_app.config["PLOT_FOLDER"],
                    tag=f"shap_{mv.id}",
                    target_col=target_col,
                )
    return render_template("user/explain.html", models=models, selected_model=selected_model, shap_data=shap_data)


@web_bp.route("/user/supplychain", methods=["GET", "POST"])
@web_login_required("user", "sender", "receiver", "admin")
def user_supplychain():
    user_role = session.get("user_role", "user")
    status_code = 200
    if request.method == "POST":
        action = request.form.get("action", "create_shipment")
        if user_role == "receiver":
            flash("Receivers have read-only tracking access and cannot create or alter shipments.", "danger")
            status_code = 403
        elif action != "create_shipment" and user_role != "admin":
            flash(
                "Shipment details are locked on the blockchain once entered by the sender and cannot be altered. "
                "Only an Admin can modify tracking details with a recorded reason.",
                "danger",
            )
            status_code = 403
        elif action == "create_shipment":
            serial = (request.form.get("serial") or "").strip()
            receiver_username = (request.form.get("receiver_username") or "").strip() or None
            status = (request.form.get("status") or "In Transit").strip()
            meta = {
                "origin": (request.form.get("origin") or "Shanghai Port").strip(),
                "destination": (request.form.get("destination") or "Rotterdam Hub").strip(),
                "category": (request.form.get("category") or "General Cargo").strip(),
            }
            if not serial:
                flash("Shipment serial is required.", "danger")
            elif Product.query.filter_by(serial=serial).first():
                flash("Shipment serial already exists and is locked on the blockchain.", "warning")
            else:
                mhash = hashlib.sha256(
                    json.dumps({**meta, "sender": session["username"], "receiver": receiver_username}, sort_keys=True).encode()
                ).hexdigest()
                tx = "0x" + hashlib.sha256(f"sender_reg:{serial}:{mhash}".encode()).hexdigest()
                db.session.add(Product(
                    serial=serial,
                    metadata_hash=mhash,
                    metadata_json=meta,
                    status=status,
                    current_owner=session["username"],
                    sender_username=session["username"],
                    receiver_username=receiver_username,
                    is_locked=True,
                    tx_hash=tx,
                ))
                db.session.add(ChainEvent(
                    event_type="Registered",
                    serial=serial,
                    from_address=session["username"],
                    to_address=receiver_username or session["username"],
                    actor_role=user_role,
                    reason="Initial shipment anchored by sender (immutable)",
                    tx_hash=tx,
                ))
                db.session.commit()
                _log_web_audit("SENDER_SHIPMENT_LOCKED", "/user/supplychain", {"serial": serial, "receiver": receiver_username})
                flash(f"Shipment {serial} anchored on-chain and locked against alteration.", "success")
            return redirect(url_for("web.user_supplychain"))

    if user_role == "admin":
        products = Product.query.order_by(Product.updated_at.desc()).all()
        events = ChainEvent.query.order_by(ChainEvent.created_at.desc()).limit(40).all()
    else:
        uname = session.get("username")
        products = (
            Product.query.filter(
                (Product.sender_username == uname)
                | (Product.receiver_username == uname)
                | (Product.current_owner == uname)
            )
            .order_by(Product.updated_at.desc())
            .all()
        )
        serials = [p.serial for p in products]
        events = (
            ChainEvent.query.filter(ChainEvent.serial.in_(serials))
            .order_by(ChainEvent.created_at.desc())
            .limit(40)
            .all()
            if serials
            else []
        )
    receivers = User.query.filter(User.role == "receiver").order_by(User.username.asc()).all()
    return render_template(
        "user/supplychain.html",
        products=products,
        events=events,
        receivers=receivers,
        user_role=user_role,
    ), status_code
