import hashlib
import os
from flask import Flask
from .config import Config, validate_security_config
from .extensions import cors, csrf, db, jwt, limiter, migrate


def create_app(config_object=Config):
    app = Flask(__name__)
    app.config.from_object(config_object)
    validate_security_config(app.config)

    db.init_app(app)
    migrate.init_app(app, db)
    jwt.init_app(app)
    limiter.init_app(app)
    cors.init_app(app)
    csrf.init_app(app)

    # API Blueprints (stateless JWT — exempt from session CSRFProtect)
    from .api.auth import bp as auth_bp
    from .api.datasets import bp as ds_bp
    from .api.models import bp as models_bp
    from .api.predict import bp as pred_bp
    from .api.supplychain import bp as sc_bp
    from .api.system import bp as sys_bp
    from .api.training import bp as train_bp
    from .web import web_bp
    from .sender import sender_bp
    from .transporter import transporter_bp
    from .receiver import receiver_bp

    for bp in (auth_bp, sc_bp, ds_bp, train_bp, models_bp, pred_bp, sys_bp):
        csrf.exempt(bp)
        app.register_blueprint(bp, url_prefix="/api")
    app.register_blueprint(web_bp)
    app.register_blueprint(sender_bp)
    app.register_blueprint(transporter_bp)
    app.register_blueprint(receiver_bp)

    from .models.user import TokenBlocklist

    @jwt.token_in_blocklist_loader
    def _revoked(h, p):
        return TokenBlocklist.query.filter_by(jti=p["jti"]).first() is not None

    try:
        from .services.chain_service import ChainService
        app.chain = ChainService(app.config)
    except Exception as e:
        app.logger.info(f"Chain service in offline/local-anchor mode: {e}")
        app.chain = None

    try:
        from .services.chain_service import ShipmentRegistryClient
        app.shipment_chain = ShipmentRegistryClient(app.config)
    except Exception as e:
        app.logger.info(f"Shipment registry in offline mode: {e}")
        app.shipment_chain = None

    for d in (app.config["UPLOAD_FOLDER"], app.config["MODEL_FOLDER"], app.config["PLOT_FOLDER"]):
        os.makedirs(d, exist_ok=True)

    from . import models  # noqa: F401

    with app.app_context():
        db.create_all()
        _ensure_supplychain_columns()
        if app.config.get("ENABLE_DEMO_LOGIN", False):
            seed_demo_data(app)

    return app


def _ensure_supplychain_columns():
    """Add new supply-chain transparency columns to existing SQLite tables if missing."""
    from sqlalchemy import inspect, text

    inspector = inspect(db.engine)
    table_cols = {
        "products": {
            "sender_username": "VARCHAR(80)",
            "receiver_username": "VARCHAR(80)",
            "is_locked": "BOOLEAN DEFAULT 1",
            "admin_modified": "BOOLEAN DEFAULT 0",
            "admin_change_reason": "TEXT",
            "prev_metadata_hash": "VARCHAR(128)",
        },
        "chain_events": {
            "actor_role": "VARCHAR(20)",
            "reason": "TEXT",
        },
    }
    for table, cols in table_cols.items():
        if not inspector.has_table(table):
            continue
        existing = {c["name"] for c in inspector.get_columns(table)}
        for col_name, col_type in cols.items():
            if col_name not in existing:
                db.session.execute(text(f"ALTER TABLE {table} ADD COLUMN {col_name} {col_type}"))
    db.session.commit()


def seed_demo_data(app):
    """Idempotent development seed for demo accounts, 3 SCM datasets, sample products & demo predictions."""
    from .models.prediction import Prediction
    from .models.supplychain import ChainEvent, Product
    from .models.user import User
    from .services.dataset_service import register_existing_dataset
    from .services.shipment_service import seed_sample_hubs

    # 1. Admin Demo Account
    admin = User.query.filter_by(email="admin@academicsuccess.com").first()
    if not admin:
        admin = User(
            username="admin",
            email="admin@academicsuccess.com",
            role="admin",
            wallet_address="0xA11CE00000000000000000000000000000000001",
            is_demo=True,
        )
        admin.set_password("Admin@12345")
        db.session.add(admin)

    # 2. User Demo Account (kept for backward compatibility)
    demo_user = User.query.filter_by(email="demo@academicsuccess.com").first()
    if not demo_user:
        demo_user = User(
            username="demo_user",
            email="demo@academicsuccess.com",
            role="user",
            wallet_address="0xB0B0000000000000000000000000000000000002",
            is_demo=True,
        )
        demo_user.set_password("Demo@12345")
        db.session.add(demo_user)

    # 2b. Sender & Receiver Demo Accounts
    demo_sender = User.query.filter_by(email="sender@academicsuccess.com").first()
    if not demo_sender:
        demo_sender = User(
            username="demo_sender",
            email="sender@academicsuccess.com",
            role="sender",
            wallet_address="0x5E4D000000000000000000000000000000000003",
            is_demo=True,
        )
        demo_sender.set_password("Sender@12345")
        db.session.add(demo_sender)

    demo_receiver = User.query.filter_by(email="receiver@academicsuccess.com").first()
    if not demo_receiver:
        demo_receiver = User(
            username="demo_receiver",
            email="receiver@academicsuccess.com",
            role="receiver",
            wallet_address="0x9EC1000000000000000000000000000000000004",
            is_demo=True,
        )
        demo_receiver.set_password("Receiver@12345")
        db.session.add(demo_receiver)

    demo_transporter = User.query.filter_by(email="transporter@academicsuccess.com").first()
    if not demo_transporter:
        demo_transporter = User(
            username="demo_transporter",
            email="transporter@academicsuccess.com",
            role="transporter",
            wallet_address="0x79A5000000000000000000000000000000000005",
            is_demo=True,
        )
        demo_transporter.set_password("Transporter@12345")
        db.session.add(demo_transporter)

    db.session.commit()

    # 3. Register the 3 generated SCM datasets if present
    generated_specs = [
        ("SCM Primary Global Logistics (2,000)", "Balanced global multi-modal supply chain dataset", "data/generated/dataset_1/scm_primary_logistics.csv"),
        ("SCM Cold-Chain & High-Value (1,800)", "Cold-chain air & multimodal pharma logistics dataset", "data/generated/dataset_2/scm_coldchain_pharma.csv"),
        ("SCM Cross-Border Congestion (1,500)", "Maritime & rail port congestion stress-test dataset", "data/generated/dataset_3/scm_crossborder_extended.csv"),
    ]
    for name, desc, path in generated_specs:
        if os.path.exists(path):
            register_existing_dataset(name, desc, path, owner_id=admin.id, chain=getattr(app, "chain", None))

    # 4. Seed sample blockchain-tracked supply chain products
    if Product.query.count() == 0:
        sample_products = [
            ("SCM-BATCH-2026-001", "In Transit", "Rotterdam Hub", {"origin": "Shanghai", "destination": "Rotterdam", "category": "Medical Cold-Chain"}),
            ("SCM-BATCH-2026-002", "Customs Cleared", "Newark Port", {"origin": "Hamburg", "destination": "New York", "category": "Precision Electronics"}),
            ("SCM-BATCH-2026-003", "Delivered", "Singapore DC", {"origin": "Tokyo", "destination": "Singapore", "category": "Semiconductors"}),
        ]
        for serial, status, owner, meta in sample_products:
            mhash = hashlib.sha256(str(meta).encode()).hexdigest()
            tx = "0x" + hashlib.sha256(f"seed:{serial}:{mhash}".encode()).hexdigest()
            db.session.add(Product(serial=serial, metadata_hash=mhash, metadata_json=meta,
                                   status=status, current_owner=owner,
                                   sender_username="demo_sender", receiver_username="demo_receiver",
                                   is_locked=True, tx_hash=tx))
            db.session.add(ChainEvent(event_type="Registered", serial=serial,
                                      from_address="demo_sender", to_address=owner,
                                      actor_role="sender", tx_hash=tx))
        db.session.commit()

    seed_sample_hubs()

    # 5. Seed sample demo predictions for demo_user (clearly flagged is_demo=True)
    if Prediction.query.filter_by(user_id=demo_user.id).count() == 0:
        samples = [
            ({"origin_region": "Asia-Pacific", "destination_region": "Europe", "transport_mode": "Sea Freight", "distance_km": 9400}, "Delayed", 0.81),
            ({"origin_region": "Europe", "destination_region": "North America", "transport_mode": "Air Freight", "distance_km": 6200}, "On-Time", 0.92),
            ({"origin_region": "Middle East", "destination_region": "Asia-Pacific", "transport_mode": "Multimodal", "distance_km": 5400}, "Critical Risk", 0.77),
        ]
        for inp, cls, conf in samples:
            db.session.add(
                Prediction(
                    user_id=demo_user.id,
                    model_version_id=None,
                    input_json=inp,
                    predicted_class=cls,
                    confidence=conf,
                    status="success",
                    is_demo=True,
                )
            )
        db.session.commit()
