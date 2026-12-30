import os
import json
import pytest
from app import create_app
from app.config import Config


class TestConfig(Config):
    TESTING = True
    SQLALCHEMY_DATABASE_URI = "sqlite:///:memory:"
    ENABLE_DEMO_LOGIN = True
    SECRET_KEY = "test-secret-key-for-pytest-only-must-be-long-enough-32chars"
    JWT_SECRET_KEY = "test-jwt-key-for-pytest-only-must-be-long-enough-32chars"


def _csrf(c, url="/login"):
    c.get(url)
    with c.session_transaction() as sess:
        return sess.get("_csrf_token")


@pytest.fixture
def client():
    app = create_app(TestConfig)
    with app.test_client() as client:
        yield client, app


def test_generated_datasets_exist():
    with open("data/metadata/dataset_validation_report.json", "r", encoding="utf-8") as f:
        report = json.load(f)
    assert report["overall_status"] == "PASSED"
    assert [d["rows"] for d in report["datasets"]] == [2000, 1800, 1500]


def test_landing_and_themes(client):
    c, _ = client
    res = c.get("/")
    assert res.status_code == 200
    html = res.get_data(as_text=True)
    assert "ChainPulse SCM" in html
    assert "academic-blue" in html
    assert "cyber-neon" in html
    for cls in ("font-allura", "font-great-vibes", "font-ballet", "font-pinyon", "font-dancing", "font-brittany"):
        assert cls in html


def test_demo_rbac_and_e2e_workflow(client):
    c, app = client

    # 1. User demo login cannot access /admin/dashboard
    res = c.get("/demo-login/user", follow_redirects=True)
    assert res.status_code == 200
    assert b"DEMO ACCOUNT" in res.data
    admin_res = c.get("/admin/dashboard", follow_redirects=False)
    assert admin_res.status_code == 302

    # 2. Admin demo login & full ML + Supply Chain workflow
    c.get("/logout")
    res = c.get("/demo-login/admin", follow_redirects=True)
    assert res.status_code == 200
    assert b"Admin Command Center" in res.data

    # Train logistic & random_forest on Dataset 1
    train_res = c.post(
        "/admin/training",
        data={
            "csrf_token": _csrf(c, "/admin/training"),
            "dataset_version_id": "1",
            "target_col": "delay_risk",
            "cv_folds": "3",
            "algorithms": ["logistic", "random_forest"],
        },
        follow_redirects=True,
    )
    assert train_res.status_code == 200
    assert b"Trained:" in train_res.data

    # View results & plots
    assert c.get("/admin/results").status_code == 200
    assert c.get("/plots/1/confusion_matrix").status_code == 200

    # Register product in supply chain
    sc_res = c.post(
        "/admin/supplychain",
        data={
            "csrf_token": _csrf(c, "/admin/supplychain"),
            "action": "register",
            "serial": "SCM-TEST-999",
            "origin": "Busan",
            "destination": "LA",
            "category": "EV",
        },
        follow_redirects=True,
    )
    assert b"SCM-TEST-999" in sc_res.data

    # 3. User prediction + SHAP + export
    c.get("/logout")
    c.get("/demo-login/user", follow_redirects=True)
    tok = _csrf(c, "/user/predict")
    pred_res = c.post(
        "/user/predict",
        data={
            "csrf_token": tok,
            "mode": "single",
            "model_id": "1",
            "origin_region": "Asia-Pacific",
            "destination_region": "Europe",
            "transport_mode": "Sea Freight",
            "carrier_tier": "Tier 1",
            "blockchain_verified": "Yes",
            "smart_contract_sla": "Yes",
            "temperature_controlled": "No",
            "distance_km": "9200",
            "cargo_weight_kg": "2400",
            "cargo_value_usd": "65000",
            "customs_clearance_hours": "18",
            "weather_risk_index": "4.2",
            "port_congestion_index": "5.5",
            "lead_time_days": "16",
        },
        follow_redirects=True,
    )
    assert pred_res.status_code == 200
    assert b"Prediction completed:" in pred_res.data

    # Verify INR & Euro currency conversion in /user/predict
    from app.models.prediction import Prediction
    pred_inr = c.post(
        "/user/predict",
        data={
            "csrf_token": tok,
            "mode": "single",
            "model_id": "1",
            "origin_region": "Asia-Pacific",
            "destination_region": "Europe",
            "transport_mode": "Sea Freight",
            "carrier_tier": "Tier 1",
            "blockchain_verified": "Yes",
            "smart_contract_sla": "Yes",
            "temperature_controlled": "No",
            "distance_km": "9200",
            "cargo_weight_kg": "2400",
            "cargo_value_usd": "83500",
            "cargo_value_currency": "INR",
            "customs_clearance_hours": "18",
            "weather_risk_index": "4.2",
            "port_congestion_index": "5.5",
            "lead_time_days": "16",
        },
        follow_redirects=True,
    )
    assert pred_inr.status_code == 200
    assert b"Prediction completed:" in pred_inr.data
    assert b'value="83500"' in pred_inr.data
    assert b'<option value="INR" selected>' in pred_inr.data

    pred_eur = c.post(
        "/user/predict",
        data={
            "csrf_token": tok,
            "mode": "single",
            "model_id": "1",
            "origin_region": "Asia-Pacific",
            "destination_region": "Europe",
            "transport_mode": "Sea Freight",
            "carrier_tier": "Tier 1",
            "blockchain_verified": "Yes",
            "smart_contract_sla": "Yes",
            "temperature_controlled": "No",
            "distance_km": "9200",
            "cargo_weight_kg": "2400",
            "cargo_value_usd": "1000",
            "cargo_value_currency": "EUR",
            "customs_clearance_hours": "18",
            "weather_risk_index": "4.2",
            "port_congestion_index": "5.5",
            "lead_time_days": "16",
        },
        follow_redirects=True,
    )
    assert pred_eur.status_code == 200
    assert b"Prediction completed:" in pred_eur.data

    # Verify impossible overland route (North America -> Asia-Pacific by Road) is rejected
    pred_invalid_route = c.post(
        "/user/predict",
        data={
            "csrf_token": tok,
            "mode": "single",
            "model_id": "1",
            "origin_region": "North America",
            "destination_region": "Asia-Pacific",
            "transport_mode": "Road",
            "carrier_tier": "Tier 1",
            "blockchain_verified": "Yes",
            "smart_contract_sla": "Yes",
            "temperature_controlled": "No",
            "distance_km": "9200",
            "cargo_weight_kg": "2400",
            "cargo_value_usd": "65000",
            "cargo_value_currency": "USD",
            "customs_clearance_hours": "18",
            "weather_risk_index": "4.2",
            "port_congestion_index": "5.5",
            "lead_time_days": "16",
        },
        follow_redirects=True,
    )
    assert pred_invalid_route.status_code == 200
    assert b"Road transport is not possible between North America and Asia-Pacific" in pred_invalid_route.data
    assert b"Prediction completed:" not in pred_invalid_route.data

    with app.app_context():
        recent = Prediction.query.order_by(Prediction.id.desc()).limit(2).all()
        assert recent[0].input_json["cargo_value_usd"] == 1080.0
        assert recent[1].input_json["cargo_value_usd"] == 1000.0

    # Verify optional distance_km falls back to fixed region-pair distance
    pred_auto_dist = c.post(
        "/user/predict",
        data={
            "csrf_token": tok,
            "mode": "single",
            "model_id": "1",
            "origin_region": "Asia-Pacific",
            "destination_region": "Europe",
            "transport_mode": "Sea Freight",
            "carrier_tier": "Tier 1",
            "blockchain_verified": "Yes",
            "smart_contract_sla": "Yes",
            "temperature_controlled": "No",
            "distance_km": "",
            "cargo_weight_kg": "2400",
            "cargo_value_usd": "65000",
            "cargo_value_currency": "USD",
            "customs_clearance_hours": "18",
            "weather_risk_index": "4.2",
            "port_congestion_index": "5.5",
            "lead_time_days": "20",
        },
        follow_redirects=True,
    )
    assert pred_auto_dist.status_code == 200
    assert b"Prediction completed:" in pred_auto_dist.data
    with app.app_context():
        latest = Prediction.query.order_by(Prediction.id.desc()).first()
        assert latest.input_json["distance_km"] == 9500.0

    hist_res = c.get("/user/history")
    assert hist_res.status_code == 200
    hist_html = hist_res.get_data(as_text=True)
    import re
    ids = [int(x) for x in re.findall(r"<td>#(\d+)</td>", hist_html)]
    assert len(ids) >= 3
    assert ids == sorted(ids)

    assert c.get("/user/history/export/csv").status_code == 200
    assert c.get("/user/history/export/pdf").status_code == 200
    perf_res = c.get("/user/performance")
    assert perf_res.status_code == 200
    assert b"Model Performance Summary" in perf_res.data
    assert c.get("/user/explain").status_code == 200


def test_rest_api_flow(client):
    c, _ = client
    login = c.post("/api/auth/login", json={"identifier": "admin@academicsuccess.com", "password": "Admin@12345"})
    assert login.status_code == 200
    token = login.get_json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    assert c.get("/api/products", headers=headers).status_code == 200
    assert c.get("/api/datasets", headers=headers).status_code == 200
    assert c.get("/api/system/metrics", headers=headers).status_code == 200
    assert c.get("/api/audit-logs", headers=headers).status_code == 200


def test_currency_conversion_and_user_predict(client):
    from app.services.predict_service import calibrate_prediction, convert_to_usd

    assert convert_to_usd(65000, "USD") == 65000.0
    assert convert_to_usd(83500, "INR") == 1000.0
    assert convert_to_usd(1000, "EUR") == 1080.0
    assert convert_to_usd(1000, "Euro") == 1080.0
    with pytest.raises(ValueError):
        convert_to_usd(100, "GBP")

    # Tight/impossible Sea Freight (8200 km in 2 days) should not stay 97% On-Time
    lbl, conf = calibrate_prediction(
        [0.001, 0.029, 0.97],
        ["Critical Risk", "Delayed", "On-Time"],
        {
            "transport_mode": "Sea Freight",
            "distance_km": 8200,
            "lead_time_days": 2,
            "customs_clearance_hours": 18,
            "weather_risk_index": 4.2,
            "port_congestion_index": 5.5,
        },
    )
    assert lbl in ("Delayed", "Critical Risk")
    assert conf < 0.90


def test_sender_receiver_blockchain_transparency(client):
    c, _ = client

    # 1. Sender logs in and creates & locks a shipment on-chain
    res = c.get("/demo-login/sender", follow_redirects=True)
    assert res.status_code == 200
    tok = _csrf(c, "/user/supplychain")
    create_res = c.post(
        "/user/supplychain",
        data={
            "csrf_token": tok,
            "action": "create_shipment",
            "serial": "SCM-CHAIN-777",
            "receiver_username": "demo_receiver",
            "origin": "Singapore",
            "destination": "Hamburg",
            "category": "Pharma",
            "status": "In Transit",
        },
        follow_redirects=True,
    )
    assert create_res.status_code == 200
    assert b"SCM-CHAIN-777" in create_res.data
    assert b"Immutable (Sender Locked)" in create_res.data

    # 2. Sender cannot alter or overwrite the locked shipment
    alter_res = c.post(
        "/user/supplychain",
        data={"csrf_token": tok, "action": "edit", "serial": "SCM-CHAIN-777"},
        follow_redirects=False,
    )
    assert alter_res.status_code == 403
    assert b"locked on the blockchain" in alter_res.data

    # 3. Receiver cannot create/alter shipments (read-only)
    c.get("/logout")
    c.get("/demo-login/receiver", follow_redirects=True)
    recv_tok = _csrf(c, "/user/supplychain")
    recv_post = c.post(
        "/user/supplychain",
        data={"csrf_token": recv_tok, "action": "create_shipment", "serial": "SCM-RECV-NO"},
        follow_redirects=False,
    )
    assert recv_post.status_code == 403

    # 4. Admin updates tracking details with a required reason
    c.get("/logout")
    c.get("/demo-login/admin", follow_redirects=True)
    adm_tok = _csrf(c, "/admin/supplychain")
    no_reason = c.post(
        "/admin/supplychain",
        data={"csrf_token": adm_tok, "action": "transfer", "serial": "SCM-CHAIN-777", "new_owner": "Customs Hub", "status": "Delayed", "reason": ""},
        follow_redirects=True,
    )
    assert b"Please provide a reason" in no_reason.data

    with_reason = c.post(
        "/admin/supplychain",
        data={
            "csrf_token": adm_tok,
            "action": "transfer",
            "serial": "SCM-CHAIN-777",
            "new_owner": "Hamburg Port",
            "status": "Delayed",
            "reason": "Port customs inspection delay",
        },
        follow_redirects=True,
    )
    assert with_reason.status_code == 200
    assert b"updated by Admin with recorded reason" in with_reason.data

    # 5. Receiver tracks the shipment and sees Admin modified it + the exact reason
    c.get("/logout")
    c.get("/demo-login/receiver", follow_redirects=True)
    track_res = c.get("/user/supplychain")
    assert track_res.status_code == 200
    assert b"Modified by Admin" in track_res.data
    assert b"Port customs inspection delay" in track_res.data


def test_security_config_and_repo_hygiene():
    import subprocess
    from app.config import Config, validate_security_config

    # Demo login disabled by default on Config
    assert Config.ENABLE_DEMO_LOGIN is False

    # Production startup rejects placeholder/missing secrets
    with pytest.raises(RuntimeError):
        validate_security_config({"FLASK_ENV": "production", "SECRET_KEY": "change-me", "JWT_SECRET_KEY": "x"})

    # Demo login endpoint blocked when ENABLE_DEMO_LOGIN is False
    class ProdLikeConfig(TestConfig):
        ENABLE_DEMO_LOGIN = False

    app = create_app(ProdLikeConfig)
    with app.test_client() as c:
        assert c.get("/demo-login/user").status_code == 403
        assert c.get("/demo-login/admin").status_code == 403

    # .env and instance/master.db are no longer tracked in Git
    tracked = subprocess.check_output(["git", "ls-files", ".env", "instance/master.db"], text=True).strip()
    assert tracked == ""


def test_password_reset_security(client):
    from datetime import datetime, timedelta
    from app.extensions import db
    from app.models.user import PasswordResetToken, User
    from app.services import auth_service

    c, app = client
    with app.app_context():
        u = auth_service.create_user("reset_user", "reset_user@example.com", "OldPass123", role="sender")
        uid = u.id

    # Unknown email must not reveal account existence or token
    r_unk = c.post("/api/auth/forgot-password", json={"email": "nobody@example.com"})
    assert r_unk.status_code == 200
    assert "reset_token" not in r_unk.get_json()

    # Known email must NOT expose reset_token in API or HTML response
    r_known = c.post("/api/auth/forgot-password", json={"email": "reset_user@example.com"})
    assert r_known.status_code == 200
    assert "reset_token" not in r_known.get_json()

    tok_web = _csrf(c, "/forgot-password")
    w_known = c.post("/forgot-password", data={"csrf_token": tok_web, "email": "reset_user@example.com"}, follow_redirects=True)
    assert w_known.status_code == 200
    assert b"reset_token" not in w_known.data

    # Invalid token rejected
    assert c.post("/api/auth/reset-password", json={"token": "invalid-tok", "new_password": "NewPass123"}).status_code == 400

    # Expired token rejected
    with app.app_context():
        u = User.query.get(uid)
        exp_tok = auth_service.make_reset_token(u, ttl_seconds=-10)
    assert c.post("/api/auth/reset-password", json={"token": exp_tok, "new_password": "NewPass123"}).status_code == 400

    # Valid token works once, then reuse is rejected
    with app.app_context():
        u = User.query.get(uid)
        valid_tok = auth_service.make_reset_token(u, ttl_seconds=600)
    assert c.post("/api/auth/reset-password", json={"token": valid_tok, "new_password": "NewPass123"}).status_code == 200
    assert c.post("/api/auth/reset-password", json={"token": valid_tok, "new_password": "AnotherPass123"}).status_code == 400

    # New password works for login
    login_res = c.post("/api/auth/login", json={"identifier": "reset_user", "password": "NewPass123"})
    assert login_res.status_code == 200


def test_csrf_protection(client):
    c, _ = client

    # Missing CSRF token rejected
    r_missing = c.post("/login", data={"identifier": "demo@academicsuccess.com", "password": "Demo@12345"})
    assert r_missing.status_code == 400

    # Invalid CSRF token rejected
    _csrf(c, "/login")
    r_bad = c.post("/login", data={"csrf_token": "wrong-token", "identifier": "demo@academicsuccess.com", "password": "Demo@12345"})
    assert r_bad.status_code == 400

    # Valid CSRF token accepted
    good_tok = _csrf(c, "/login")
    r_good = c.post("/login", data={"csrf_token": good_tok, "identifier": "demo@academicsuccess.com", "password": "Demo@12345"}, follow_redirects=True)
    assert r_good.status_code == 200

    # Stateless JWT API remains unaffected by session CSRF
    api_login = c.post("/api/auth/login", json={"identifier": "demo@academicsuccess.com", "password": "Demo@12345"})
    assert api_login.status_code == 200


def test_prediction_export_idor_and_resource_auth(client):
    import io
    from app.extensions import db
    from app.models.prediction import Prediction
    from app.models.supplychain import Product
    from app.services import auth_service

    c, app = client
    with app.app_context():
        ua = auth_service.create_user("user_a", "user_a@example.com", "PassA12345", role="sender")
        ub = auth_service.create_user("user_b", "user_b@example.com", "PassB12345", role="receiver")
        db.session.add(Prediction(user_id=ua.id, model_version_id=1, input_json={"k": 1}, predicted_class="On-Time", confidence=0.8, batch_id="batch-owner-a"))
        db.session.add(Product(serial="SCM-OWN-A", metadata_hash="h1", metadata_json={"origin": "A"}, status="In Transit", current_owner="user_a", sender_username="user_a", receiver_username="demo_receiver", is_locked=True, tx_hash="0x111"))
        db.session.commit()

    tok_a = c.post("/api/auth/login", json={"identifier": "user_a", "password": "PassA12345"}).get_json()["access_token"]
    tok_b = c.post("/api/auth/login", json={"identifier": "user_b", "password": "PassB12345"}).get_json()["access_token"]
    tok_adm = c.post("/api/auth/login", json={"identifier": "admin", "password": "Admin@12345"}).get_json()["access_token"]

    # Owner can export own batch; another user gets 404; admin can export
    assert c.get("/api/predictions/export/batch-owner-a.csv", headers={"Authorization": f"Bearer {tok_a}"}).status_code == 200
    assert c.get("/api/predictions/export/batch-owner-a.csv", headers={"Authorization": f"Bearer {tok_b}"}).status_code == 404
    assert c.get("/api/predictions/export/batch-owner-a.csv", headers={"Authorization": f"Bearer {tok_adm}"}).status_code == 200

    # Object-level product authorization: user_b cannot read user_a's product
    assert c.get("/api/products/SCM-OWN-A", headers={"Authorization": f"Bearer {tok_a}"}).status_code == 200
    assert c.get("/api/products/SCM-OWN-A", headers={"Authorization": f"Bearer {tok_b}"}).status_code == 403

    # Upload validation rejects non-CSV files
    bad_upload = c.post(
        "/api/predict/bulk",
        data={"model_id": "1", "file": (io.BytesIO(b"MZ..."), "malware.exe")},
        content_type="multipart/form-data",
        headers={"Authorization": f"Bearer {tok_a}"},
    )
    assert bad_upload.status_code == 400
