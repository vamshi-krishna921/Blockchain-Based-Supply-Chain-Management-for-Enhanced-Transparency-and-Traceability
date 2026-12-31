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
    import re
    res = c.get(url)
    html = res.get_data(as_text=True)
    m = re.search(r'<meta name="csrf-token" content="([^"]+)"', html)
    if m:
        return m.group(1)
    m = re.search(r'name="csrf_token" value="([^"]+)"', html)
    return m.group(1) if m else ""


def _logout(c):
    tok = _csrf(c, "/login")
    return c.post("/logout", data={"csrf_token": tok}, follow_redirects=False)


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
    _logout(c)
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
    _logout(c)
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
    _logout(c)
    c.get("/demo-login/receiver", follow_redirects=True)
    recv_tok = _csrf(c, "/user/supplychain")
    recv_post = c.post(
        "/user/supplychain",
        data={"csrf_token": recv_tok, "action": "create_shipment", "serial": "SCM-RECV-NO"},
        follow_redirects=False,
    )
    assert recv_post.status_code == 403

    # 4. Admin updates tracking details with a required reason
    _logout(c)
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
    _logout(c)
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


def test_phase1_1_hardening_regressions(client, tmp_path):
    import io
    from concurrent.futures import ThreadPoolExecutor
    from app.extensions import db
    from app.models.prediction import Prediction
    from app.models.supplychain import Product
    from app.models.user import User
    from app.services import auth_service

    c, app = client
    with app.app_context():
        ua = auth_service.create_user("p11_user_a", "p11_a@example.com", "PassA12345", role="sender")
        ub = auth_service.create_user("p11_user_b", "p11_b@example.com", "PassB12345", role="receiver")
        uc = auth_service.create_user("p11_inactive", "p11_inact@example.com", "PassC12345", role="sender")
        uc.is_active = False
        db.session.add(Prediction(user_id=ua.id, model_version_id=1, input_json={"k": 1}, predicted_class="On-Time", confidence=0.85, batch_id="p11-batch-a"))
        db.session.add(Product(serial="SCM-P11-A", metadata_hash="h1", metadata_json={"origin": "A"}, status="In Transit", current_owner="p11_user_a", sender_username="p11_user_a", receiver_username="demo_receiver", is_locked=True, tx_hash="0xaaa"))
        db.session.add(Product(serial="SCM-P11-B", metadata_hash="h2", metadata_json={"origin": "B"}, status="In Transit", current_owner="p11_user_b", sender_username="demo_sender", receiver_username="p11_user_b", is_locked=True, tx_hash="0xbbb"))
        db.session.commit()
        ua_id = ua.id
        inact_id = uc.id

    tok_a = c.post("/api/auth/login", json={"identifier": "p11_user_a", "password": "PassA12345"}).get_json()["access_token"]
    tok_b = c.post("/api/auth/login", json={"identifier": "p11_user_b", "password": "PassB12345"}).get_json()["access_token"]
    tok_adm = c.post("/api/auth/login", json={"identifier": "admin", "password": "Admin@12345"}).get_json()["access_token"]

    # 1. PDF prediction export IDOR
    assert c.get("/api/predictions/export/p11-batch-a.pdf", headers={"Authorization": f"Bearer {tok_a}"}).status_code == 200
    assert c.get("/api/predictions/export/p11-batch-a.pdf", headers={"Authorization": f"Bearer {tok_b}"}).status_code == 404
    assert c.get("/api/predictions/export/p11-batch-a.pdf", headers={"Authorization": f"Bearer {tok_adm}"}).status_code == 200

    # 2. Product-list filtering between two users
    list_a = c.get("/api/products", headers={"Authorization": f"Bearer {tok_a}"}).get_json()
    list_b = c.get("/api/products", headers={"Authorization": f"Bearer {tok_b}"}).get_json()
    assert any(p["serial"] == "SCM-P11-A" for p in list_a)
    assert all(p["serial"] != "SCM-P11-B" for p in list_a)
    assert any(p["serial"] == "SCM-P11-B" for p in list_b)
    assert all(p["serial"] != "SCM-P11-A" for p in list_b)

    # 3. create_app() fails when production secrets are weak or Redis is missing
    class WeakProdConfig(TestConfig):
        FLASK_ENV = "production"
        SECRET_KEY = "change-me"
        JWT_SECRET_KEY = "change-me"

    with pytest.raises(RuntimeError):
        create_app(WeakProdConfig)

    class NoRedisProdConfig(TestConfig):
        FLASK_ENV = "production"
        RATELIMIT_STORAGE_URI = "memory://"

    with pytest.raises(RuntimeError):
        create_app(NoRedisProdConfig)

    # 4. CSRF validation through X-CSRFToken header
    hdr_tok = _csrf(c, "/login")
    hdr_res = c.post(
        "/login",
        data={"identifier": "p11_user_a", "password": "PassA12345"},
        headers={"X-CSRFToken": hdr_tok},
        follow_redirects=True,
    )
    assert hdr_res.status_code == 200

    # 5. CSRF token rotation after login and after demo login
    pre_tok = _csrf(c, "/login")
    c.post("/login", data={"csrf_token": pre_tok, "identifier": "p11_user_a", "password": "PassA12345"}, follow_redirects=True)
    post_login_tok = _csrf(c, "/user/profile")
    assert post_login_tok != pre_tok

    _logout(c)
    pre_demo_tok = _csrf(c, "/login")
    c.get("/demo-login/user", follow_redirects=True)
    post_demo_tok = _csrf(c, "/user/profile")
    assert post_demo_tok != pre_demo_tok

    # 6. POST logout CSRF protection (GET -> 405, POST without CSRF -> 400, POST with CSRF -> 302)
    assert c.get("/logout").status_code == 405
    assert c.post("/logout").status_code == 400
    assert _logout(c).status_code == 302

    # 7. Non-CSV upload rejection on admin dataset upload API
    bad_ds = c.post(
        "/api/datasets/upload",
        data={"name": "bad", "file": (io.BytesIO(b"not-csv"), "evil.txt")},
        content_type="multipart/form-data",
        headers={"Authorization": f"Bearer {tok_adm}"},
    )
    assert bad_ds.status_code == 400

    # 8. Web password-reset form security (single-use)
    with app.app_context():
        ua_db = db.session.get(User, ua_id)
        web_tok = auth_service.make_reset_token(ua_db, ttl_seconds=600)
    csrf_r = _csrf(c, f"/reset-password/{web_tok}")
    assert c.post(f"/reset-password/{web_tok}", data={"csrf_token": csrf_r, "new_password": "NewPassA123"}, follow_redirects=True).status_code == 200
    # Reusing the same web token redirects to login with invalid/expired
    reuse_r = c.get(f"/reset-password/{web_tok}", follow_redirects=False)
    assert reuse_r.status_code == 302

    # 9. Inactive user password-reset rejection
    with app.app_context():
        inact_u = db.session.get(User, inact_id)
        inact_tok = auth_service.make_reset_token(inact_u, ttl_seconds=600)
        assert auth_service.verify_reset_token(inact_tok) is None
        assert auth_service.consume_reset_token(inact_tok, "ValidPass123") is False

    # 10. Concurrent token consumption: only 1 of N concurrent attempts succeeds
    db_file = tmp_path / "concurrent_reset.db"

    class FileTestConfig(TestConfig):
        SQLALCHEMY_DATABASE_URI = f"sqlite:///{db_file}"
        ENABLE_DEMO_LOGIN = False

    f_app = create_app(FileTestConfig)
    with f_app.app_context():
        cu = auth_service.create_user("conc_user", "conc@example.com", "InitPass123", role="sender")
        conc_tok = auth_service.make_reset_token(cu, ttl_seconds=600)

    def _try_consume(idx):
        with f_app.app_context():
            return auth_service.consume_reset_token(conc_tok, f"UpdatedPass{idx}!")

    with ThreadPoolExecutor(max_workers=4) as pool:
        outcomes = list(pool.map(_try_consume, range(4)))
    assert sum(1 for ok in outcomes if ok) == 1


def test_phase2b_database_foundation(client):
    from datetime import datetime
    from sqlalchemy.exc import IntegrityError
    from app.extensions import db
    from app.models import (
        Hub,
        RouteSegment,
        Shipment,
        ShipmentEvent,
        ShipmentItem,
        TransporterAssignment,
        User,
    )
    from app.models.shipment import GENESIS_EVENT_HASH, compute_shipment_event_hash
    from app.services import auth_service

    c, app = client

    # 1. Existing legacy user authentication still works
    legacy_login = c.post("/api/auth/login", json={"identifier": "demo@academicsuccess.com", "password": "Demo@12345"})
    assert legacy_login.status_code == 200

    with app.app_context():
        # 2. Creating a transporter user (11-char role)
        t_user = auth_service.create_user("transporter_1", "trans1@example.com", "TransPass123", role="transporter")
        assert t_user.role == "transporter"
        sender = User.query.filter_by(username="demo_sender").first()
        receiver = User.query.filter_by(username="demo_receiver").first()

        # 3. Hub creation & FK references
        h1 = Hub(hub_name="Shanghai Port Hub", city="Shanghai", region="Asia-Pacific")
        h2 = Hub(hub_name="Jebel Ali Hub", city="Dubai", region="Middle East")
        h3 = Hub(hub_name="Rotterdam Europort", city="Rotterdam", region="Europe")
        db.session.add_all([h1, h2, h3])
        db.session.flush()

        # 4. Shipment creation + multiple ShipmentItems
        ship = Shipment(
            tracking_number="SHP-2026-0001",
            sender_id=sender.id,
            receiver_id=receiver.id,
            source="Shanghai",
            destination="Rotterdam",
            status="CREATED",
        )
        db.session.add(ship)
        db.session.flush()

        item1 = ShipmentItem(shipment_id=ship.id, product_name="Cold-Chain Vaccines", quantity=120, declared_value=45000.0)
        item2 = ShipmentItem(shipment_id=ship.id, product_name="Thermal Sensors", quantity=24, declared_value=3600.0)
        db.session.add_all([item1, item2])

        # 5. Multiple ordered RouteSegments with Hub FKs
        seg1 = RouteSegment(shipment_id=ship.id, sequence_number=1, source_hub_id=h1.id, destination_hub_id=h2.id, status="PENDING")
        seg2 = RouteSegment(shipment_id=ship.id, sequence_number=2, source_hub_id=h2.id, destination_hub_id=h3.id, status="PENDING")
        db.session.add_all([seg1, seg2])
        db.session.commit()

        assert len(ship.items) == 2
        assert len(ship.segments) == 2
        assert ship.segments[0].source_hub.hub_name == "Shanghai Port Hub"
        assert ship.segments[1].destination_hub.hub_name == "Rotterdam Europort"

        # Unique constraint on (shipment_id, sequence_number) for RouteSegment
        db.session.add(RouteSegment(shipment_id=ship.id, sequence_number=1, source_hub_id=h1.id, destination_hub_id=h3.id))
        with pytest.raises(IntegrityError):
            db.session.commit()
        db.session.rollback()


def test_phase3b_blockchain_event_anchoring(client):
    from types import SimpleNamespace
    from app.extensions import db
    from app.models import Shipment, ShipmentEvent, User
    from app.models.shipment import compute_shipment_event_hash
    from app.services.chain_service import (
        ShipmentRegistryClient,
        record_shipment_event,
        retry_shipment_event,
        verify_shipment_event,
    )

    class MockShipmentRegistry:
        """Simulates ShipmentEventRegistry.sol sequential, duplicate, timeout & mined-receipt rules."""

        def __init__(self, fail_once=False, timeout_once=False):
            self.last_seq = {}
            self.events = {}
            self.receipts = {}
            self.block_no = 100
            self.fail_once = fail_once
            self.timeout_once = timeout_once
            self.submit_calls = 0

        def send_event_tx(self, shipment_id, sequence_number, event_hash):
            self.submit_calls += 1
            if self.fail_once:
                self.fail_once = False
                raise RuntimeError("Simulated Ganache RPC error")
            expected_seq = self.last_seq.get(shipment_id, 0) + 1
            if sequence_number != expected_seq:
                raise RuntimeError("Invalid sequence")
            key = (shipment_id, sequence_number)
            if key in self.events:
                raise RuntimeError("Duplicate event")
            self.last_seq[shipment_id] = sequence_number
            self.events[key] = event_hash
            self.block_no += 1
            tx_hex = f"0x{self.block_no:064x}"
            self.receipts[tx_hex] = SimpleNamespace(status=1, blockNumber=self.block_no)
            return tx_hex

        def wait_for_receipt(self, tx_hex, timeout=120):
            if self.timeout_once:
                self.timeout_once = False
                raise TimeoutError("Transaction confirmation timed out")
            return self.receipts[tx_hex]

        def get_receipt_if_mined(self, tx_hex):
            return self.receipts.get(tx_hex)

        def verify_event(self, shipment_id, sequence_number, expected_hash):
            return self.events.get((shipment_id, sequence_number)) == expected_hash

    _, app = client
    with app.app_context():
        # 1. bytes32 conversion check
        dummy_client = object.__new__(ShipmentRegistryClient)
        b32 = dummy_client._to_bytes32("a" * 64)
        assert isinstance(b32, bytes) and len(b32) == 32
        with pytest.raises(ValueError):
            dummy_client._to_bytes32("short")

        sender = User.query.filter_by(username="demo_sender").first()
        receiver = User.query.filter_by(username="demo_receiver").first()
        ship = Shipment(
            tracking_number="SHP-P3B-001",
            sender_id=sender.id,
            receiver_id=receiver.id,
            source="Shanghai",
            destination="Rotterdam",
            status="CREATED",
        )
        db.session.add(ship)
        db.session.commit()

        registry = MockShipmentRegistry()

        # 2. Successful event hash submission & sequential recording (seq 1, then seq 2)
        ev1 = record_shipment_event(ship.id, sender.id, "ShipmentCreated", "Created", registry=registry)
        assert ev1.sequence_number == 1
        assert ev1.blockchain_status == "CONFIRMED"
        assert ev1.blockchain_tx_hash.startswith("0x")
        assert ev1.block_number == 101

        ev2 = record_shipment_event(ship.id, sender.id, "Dispatched", "Dispatched", registry=registry)
        assert ev2.sequence_number == 2
        assert ev2.previous_event_hash == ev1.event_hash
        assert ev2.blockchain_status == "CONFIRMED"

        # 3. Duplicate & out-of-sequence enforcement on contract
        with pytest.raises(RuntimeError, match="Invalid sequence"):
            registry.send_event_tx(ship.id, 4, ev2.event_hash)
        with pytest.raises(RuntimeError, match="Invalid sequence"):
            registry.send_event_tx(ship.id, 1, ev1.event_hash)

        # 4. Successful on-chain verification
        v1 = verify_shipment_event(ev1.id, registry=registry)
        v2 = verify_shipment_event(ev2.id, registry=registry)
        assert v1["valid"] is True and v1["status"] == "VALID"
        assert v2["valid"] is True and v2["status"] == "VALID"

        # 5. Offline / Ganache unavailable handling (no fake tx_hash)
        ev_off = record_shipment_event(ship.id, sender.id, "InTransit", "Offline node", registry=None)
        assert ev_off.sequence_number == 3
        assert ev_off.blockchain_status == "FAILED"
        assert ev_off.blockchain_tx_hash is None
        v_off = verify_shipment_event(ev_off.id, registry=None)
        assert v_off["valid"] is False and v_off["status"] == "OFFCHAIN_ONLY"

        # 6. Transaction timeout handling + safe retry of already-submitted PENDING tx
        timeout_registry = MockShipmentRegistry(timeout_once=True)
        timeout_registry.block_no = 200
        timeout_registry.last_seq[ship.id] = 3
        timeout_registry.events[(ship.id, 1)] = ev1.event_hash
        timeout_registry.events[(ship.id, 2)] = ev2.event_hash
        timeout_registry.events[(ship.id, 3)] = ev_off.event_hash

        ev_to = record_shipment_event(ship.id, sender.id, "Arrived", "At hub", registry=timeout_registry)
        assert ev_to.sequence_number == 4
        assert ev_to.blockchain_status == "PENDING"
        assert ev_to.blockchain_tx_hash is not None
        calls_after_submit = timeout_registry.submit_calls

        # Retry checks existing tx_hash/on-chain record without submitting a duplicate tx
        retried_to = retry_shipment_event(ev_to.id, registry=timeout_registry)
        assert timeout_registry.submit_calls == calls_after_submit
        assert retried_to.blockchain_status == "CONFIRMED"

        # 7. Definite submission failure and retry without duplicate DB row
        flaky_registry = MockShipmentRegistry(fail_once=True)
        flaky_registry.block_no = 300
        flaky_registry.last_seq[ship.id] = 4
        flaky_registry.events[(ship.id, 1)] = ev1.event_hash
        flaky_registry.events[(ship.id, 2)] = ev2.event_hash
        flaky_registry.events[(ship.id, 3)] = ev_off.event_hash
        flaky_registry.events[(ship.id, 4)] = retried_to.event_hash

        ev_fail = record_shipment_event(ship.id, sender.id, "Delivered", "Delivered", registry=flaky_registry)
        assert ev_fail.sequence_number == 5
        assert ev_fail.blockchain_status == "FAILED"
        assert ev_fail.blockchain_tx_hash is None

        count_before = ShipmentEvent.query.filter_by(shipment_id=ship.id).count()
        retried_fail = retry_shipment_event(ev_fail.id, registry=flaky_registry)
        count_after = ShipmentEvent.query.filter_by(shipment_id=ship.id).count()
        assert count_before == count_after == 5
        assert retried_fail.blockchain_status == "CONFIRMED"

        # 8. Database event tampering detection
        ev1.description = "TAMPERED DESCRIPTION"
        db.session.commit()
        v_tamp = verify_shipment_event(ev1.id, registry=registry)
        assert v_tamp["valid"] is False
        assert v_tamp["status"] == "TAMPERED"

        # 9. Previous-hash chain discontinuity detection
        ev2.previous_event_hash = "f" * 64
        ev2.event_hash = compute_shipment_event_hash(
            ev2.shipment_id,
            ev2.sequence_number,
            ev2.actor_id,
            ev2.event_type,
            ev2.description,
            ev2.timestamp,
            ev2.route_segment_id,
            ev2.previous_event_hash,
        )
        db.session.commit()
        v_broken = verify_shipment_event(ev2.id, registry=registry)
        assert v_broken["valid"] is False
        assert v_broken["status"] == "CHAIN_BROKEN"


def test_phase4b1_sender_portal_and_auth(client):
    from app.models import Hub, Shipment, User
    from app.models.shipment import GENESIS_EVENT_HASH
    from app.services import auth_service

    c, app = client

    # 1. Transporter registration via /register
    reg_tok = _csrf(c, "/register")
    reg_res = c.post(
        "/register",
        data={
            "csrf_token": reg_tok,
            "username": "new_transporter",
            "email": "new_trans@example.com",
            "mobile": "+91 9876543210",
            "role": "transporter",
            "password": "TransPass123",
        },
        follow_redirects=False,
    )
    assert reg_res.status_code == 302
    with app.app_context():
        tu = User.query.filter_by(username="new_transporter").first()
        assert tu is not None and tu.role == "transporter"
        # Seeded Indian hubs exist and are idempotent (5 hubs)
        assert Hub.query.count() == 5

    # Transporter login redirects to /transporter/dashboard
    t_tok = _csrf(c, "/login")
    t_login = c.post(
        "/login",
        data={"csrf_token": t_tok, "identifier": "new_transporter", "password": "TransPass123"},
        follow_redirects=False,
    )
    assert t_login.status_code == 302
    assert "/transporter/dashboard" in t_login.headers["Location"]
    _logout(c)

    # 2. Legacy user & Admin dashboards remain functional
    u_tok = _csrf(c, "/login")
    u_login = c.post("/login", data={"csrf_token": u_tok, "identifier": "demo_user", "password": "Demo@12345"}, follow_redirects=False)
    assert "/user/dashboard" in u_login.headers["Location"]
    _logout(c)

    a_tok = _csrf(c, "/login")
    a_login = c.post("/login", data={"csrf_token": a_tok, "identifier": "admin", "password": "Admin@12345"}, follow_redirects=False)
    assert "/admin/dashboard" in a_login.headers["Location"]
    _logout(c)

    # 3. Sender login redirects to /sender/dashboard
    s_tok = _csrf(c, "/login")
    s_login = c.post(
        "/login",
        data={"csrf_token": s_tok, "identifier": "sender@academicsuccess.com", "password": "Sender@12345"},
        follow_redirects=False,
    )
    assert s_login.status_code == 302
    assert "/sender/dashboard" in s_login.headers["Location"]

    dash = c.get("/sender/dashboard")
    assert dash.status_code == 200
    assert b"Sender Portal Dashboard" in dash.data

    with app.app_context():
        recv = User.query.filter_by(role="receiver").first()
        non_recv = User.query.filter_by(username="demo_user").first()
        hubs = Hub.query.order_by(Hub.id.asc()).all()
        recv_id, non_recv_id = recv.id, non_recv.id
        h1_id, h2_id, h3_id = hubs[0].id, hubs[1].id, hubs[2].id

    # 4. Receiver validation rejects non-receiver user
    new_tok = _csrf(c, "/sender/shipments/new")
    bad_recv = c.post(
        "/sender/shipments/new",
        data={
            "csrf_token": new_tok,
            "receiver_id": str(non_recv_id),
            "source": "Mumbai",
            "destination": "Bengaluru",
            "product_name[]": ["Widget"],
            "quantity[]": ["5"],
            "declared_value[]": ["1000"],
            "source_hub_id[]": [str(h1_id)],
            "destination_hub_id[]": [str(h2_id)],
        },
        follow_redirects=True,
    )
    assert bad_recv.status_code == 200
    assert b"active receiver account" in bad_recv.data

    # 5. Create shipment with multiple items and multiple ordered segments
    ok_res = c.post(
        "/sender/shipments/new",
        data={
            "csrf_token": new_tok,
            "receiver_id": str(recv_id),
            "source": "Mumbai",
            "destination": "Bengaluru",
            "product_name[]": ["Pharma Box", "Thermal Pack"],
            "quantity[]": ["10", "20"],
            "declared_value[]": ["5000", ""],
            "source_hub_id[]": [str(h1_id), str(h2_id)],
            "destination_hub_id[]": [str(h2_id), str(h3_id)],
        },
        follow_redirects=True,
    )
    assert ok_res.status_code == 200
    assert b"Pharma Box" in ok_res.data
    assert b"Thermal Pack" in ok_res.data
    assert b"ShipmentCreated" in ok_res.data
    assert b"FAILED (Offline)" in ok_res.data

    # Create second shipment and verify unique tracking numbers + event hash chain
    ok_res2 = c.post(
        "/sender/shipments/new",
        data={
            "csrf_token": new_tok,
            "receiver_id": str(recv_id),
            "source": "Chennai",
            "destination": "Kolkata",
            "product_name[]": ["Electronics"],
            "quantity[]": ["3"],
            "declared_value[]": ["2500"],
            "source_hub_id[]": [str(h1_id)],
            "destination_hub_id[]": [str(h3_id)],
        },
        follow_redirects=True,
    )
    assert ok_res2.status_code == 200

    with app.app_context():
        ships = Shipment.query.order_by(Shipment.id.asc()).all()
        assert len(ships) == 2
        assert ships[0].tracking_number != ships[1].tracking_number
        assert len(ships[0].items) == 2
        assert [sg.sequence_number for sg in ships[0].segments] == [1, 2]
        ev = ships[0].events[0]
        assert ev.sequence_number == 1
        assert ev.previous_event_hash == GENESIS_EVENT_HASH
        assert len(ev.event_hash) == 64
        assert ev.blockchain_status == "FAILED"
        assert ev.blockchain_tx_hash is None
        ship1_id = ships[0].id

        # Create a second sender who must NOT access ship1_id
        auth_service.create_user("other_sender", "other_sender@example.com", "OtherPass123", role="sender")

    # 6. Sender can view own shipment
    assert c.get(f"/sender/shipments/{ship1_id}").status_code == 200

    # 7. Another sender gets 403
    _logout(c)
    o_tok = _csrf(c, "/login")
    c.post("/login", data={"csrf_token": o_tok, "identifier": "other_sender", "password": "OtherPass123"}, follow_redirects=True)
    assert c.get(f"/sender/shipments/{ship1_id}").status_code == 403


def test_phase4b2_transporter_portal(client):
    from app.extensions import db
    from app.models import Hub, Shipment, TransporterAssignment, User
    from app.models.shipment import GENESIS_EVENT_HASH
    from app.services import auth_service

    c, app = client
    with app.app_context():
        t1 = auth_service.create_user("trans_p4b2_1", "tp4b2_1@example.com", "TransPass123", role="transporter")
        t2 = auth_service.create_user("trans_p4b2_2", "tp4b2_2@example.com", "TransPass123", role="transporter")
        recv = User.query.filter_by(role="receiver").first()
        hubs = Hub.query.order_by(Hub.id.asc()).all()
        t1_id, t2_id, recv_id = t1.id, t2.id, recv.id
        h1_id, h2_id = hubs[0].id, hubs[1].id

    # Sender creates a shipment
    s_tok = _csrf(c, "/login")
    c.post("/login", data={"csrf_token": s_tok, "identifier": "sender@academicsuccess.com", "password": "Sender@12345"}, follow_redirects=True)
    new_tok = _csrf(c, "/sender/shipments/new")
    c.post(
        "/sender/shipments/new",
        data={
            "csrf_token": new_tok,
            "receiver_id": str(recv_id),
            "source": "Mumbai",
            "destination": "New Delhi",
            "product_name[]": ["Medical Kit"],
            "quantity[]": ["5"],
            "declared_value[]": ["2500"],
            "source_hub_id[]": [str(h1_id)],
            "destination_hub_id[]": [str(h2_id)],
        },
        follow_redirects=True,
    )

    with app.app_context():
        ship = Shipment.query.order_by(Shipment.id.desc()).first()
        ship_id = ship.id
        seg_id = ship.segments[0].id

    # Sender assigns Transporter 1 to Segment 1
    asg_tok = _csrf(c, f"/sender/shipments/{ship_id}")
    asg_res = c.post(
        f"/sender/shipments/{ship_id}/assign",
        data={"csrf_token": asg_tok, "segment_id": str(seg_id), "transporter_id": str(t1_id)},
        follow_redirects=True,
    )
    assert asg_res.status_code == 200
    assert b"Transporter assigned to segment." in asg_res.data
    _logout(c)

    with app.app_context():
        a1_id = TransporterAssignment.query.filter_by(route_segment_id=seg_id, transporter_id=t1_id).first().id

    # Transporter 1 logs in -> dashboard shows assignment
    t1_tok = _csrf(c, "/login")
    c.post("/login", data={"csrf_token": t1_tok, "identifier": "trans_p4b2_1", "password": "TransPass123"}, follow_redirects=True)
    dash1 = c.get("/transporter/dashboard")
    assert dash1.status_code == 200
    assert b"Transporter Portal Dashboard" in dash1.data
    assert b"PENDING" in dash1.data

    # Reject without reason fails validation; reject with reason preserves row
    det_tok = _csrf(c, f"/transporter/assignments/{a1_id}")
    bad_rej = c.post(
        f"/transporter/assignments/{a1_id}/respond",
        data={"csrf_token": det_tok, "decision": "reject", "reason": ""},
        follow_redirects=True,
    )
    assert b"rejection reason is required" in bad_rej.data

    ok_rej = c.post(
        f"/transporter/assignments/{a1_id}/respond",
        data={"csrf_token": det_tok, "decision": "reject", "reason": "Truck under maintenance"},
        follow_redirects=True,
    )
    assert b"Assignment marked as REJECTED." in ok_rej.data
    _logout(c)

    # Sender reassigns Segment 1 to Transporter 2 (preserving t1's REJECTED history)
    s_tok2 = _csrf(c, "/login")
    c.post("/login", data={"csrf_token": s_tok2, "identifier": "sender@academicsuccess.com", "password": "Sender@12345"}, follow_redirects=True)
    asg_tok2 = _csrf(c, f"/sender/shipments/{ship_id}")
    c.post(
        f"/sender/shipments/{ship_id}/assign",
        data={"csrf_token": asg_tok2, "segment_id": str(seg_id), "transporter_id": str(t2_id)},
        follow_redirects=True,
    )
    _logout(c)

    with app.app_context():
        all_asgs = TransporterAssignment.query.filter_by(route_segment_id=seg_id).order_by(TransporterAssignment.id.asc()).all()
        assert len(all_asgs) == 2
        assert all_asgs[0].assignment_status == "REJECTED"
        assert all_asgs[1].assignment_status == "PENDING"
        a2_id = all_asgs[1].id

    # Transporter 1 cannot view t2's assignment or update t2's segment (403)
    t1_tok2 = _csrf(c, "/login")
    c.post("/login", data={"csrf_token": t1_tok2, "identifier": "trans_p4b2_1", "password": "TransPass123"}, follow_redirects=True)
    assert c.get(f"/transporter/assignments/{a2_id}").status_code == 403
    t1_ev_tok = _csrf(c, "/transporter/dashboard")
    assert c.post(
        f"/transporter/segments/{seg_id}/event",
        data={"csrf_token": t1_ev_tok, "event_type": "PickupConfirmed"},
    ).status_code == 403
    _logout(c)

    # Transporter 2 logs in: cannot update milestone while PENDING
    t2_tok = _csrf(c, "/login")
    c.post("/login", data={"csrf_token": t2_tok, "identifier": "trans_p4b2_2", "password": "TransPass123"}, follow_redirects=True)
    t2_det_tok = _csrf(c, f"/transporter/assignments/{a2_id}")
    assert c.post(
        f"/transporter/segments/{seg_id}/event",
        data={"csrf_token": t2_det_tok, "assignment_id": str(a2_id), "event_type": "PickupConfirmed"},
    ).status_code == 403

    # Transporter 2 accepts and records milestones sequentially
    acc_res = c.post(
        f"/transporter/assignments/{a2_id}/respond",
        data={"csrf_token": t2_det_tok, "decision": "accept"},
        follow_redirects=True,
    )
    assert b"Assignment marked as ACCEPTED." in acc_res.data

    for ev_name in ("PickupConfirmed", "InTransit", "ArrivedAtHub"):
        m_res = c.post(
            f"/transporter/segments/{seg_id}/event",
            data={"csrf_token": t2_det_tok, "assignment_id": str(a2_id), "event_type": ev_name, "description": f"Note {ev_name}"},
            follow_redirects=True,
        )
        assert ev_name.encode() in m_res.data

    # Duplicate milestone is rejected
    dup_res = c.post(
        f"/transporter/segments/{seg_id}/event",
        data={"csrf_token": t2_det_tok, "assignment_id": str(a2_id), "event_type": "PickupConfirmed"},
        follow_redirects=True,
    )
    assert b"already been recorded" in dup_res.data

    # Complete segment; further updates blocked
    comp_res = c.post(
        f"/transporter/segments/{seg_id}/event",
        data={"csrf_token": t2_det_tok, "assignment_id": str(a2_id), "event_type": "SegmentCompleted"},
        follow_redirects=True,
    )
    assert b"SegmentCompleted" in comp_res.data
    after_comp = c.post(
        f"/transporter/segments/{seg_id}/event",
        data={"csrf_token": t2_det_tok, "assignment_id": str(a2_id), "event_type": "InTransit"},
        follow_redirects=True,
    )
    assert b"Completed segments cannot be updated again" in after_comp.data

    # Verify hash-chain continuity & honest offline blockchain status across all events
    with app.app_context():
        ship = db.session.get(Shipment, ship_id)
        evs = ship.events
        assert [e.sequence_number for e in evs] == list(range(1, len(evs) + 1))
        assert evs[0].previous_event_hash == GENESIS_EVENT_HASH
        for i in range(1, len(evs)):
            assert evs[i].previous_event_hash == evs[i - 1].event_hash
            assert evs[i].blockchain_status == "FAILED"
            assert evs[i].blockchain_tx_hash is None


def test_phase4b3_receiver_portal(client):
    from types import SimpleNamespace
    from app.extensions import db
    from app.models import Hub, Shipment, User
    from app.models.shipment import compute_shipment_event_hash
    from app.services import auth_service
    from app.services.shipment_service import (
        assign_transporter_to_segment,
        create_sender_shipment,
        respond_to_assignment,
        update_segment_milestone,
    )

    class MockChain:
        def __init__(self):
            self.events = {}
            self.block_no = 500

        def send_event_tx(self, shipment_id, sequence_number, event_hash):
            self.block_no += 1
            self.events[(shipment_id, sequence_number)] = event_hash
            return f"0x{self.block_no:064x}"

        def wait_for_receipt(self, tx_hex, timeout=120):
            return SimpleNamespace(status=1, blockNumber=self.block_no)

        def get_receipt_if_mined(self, tx_hex):
            return SimpleNamespace(status=1, blockNumber=self.block_no)

        def verify_event(self, shipment_id, sequence_number, expected_hash):
            return self.events.get((shipment_id, sequence_number)) == expected_hash

    c, app = client
    with app.app_context():
        sender = User.query.filter_by(username="demo_sender").first()
        r1 = User.query.filter_by(username="demo_receiver").first()
        r2 = auth_service.create_user("other_receiver", "other_recv@example.com", "RecvPass123", role="receiver")
        tr = auth_service.create_user("recv_test_trans", "rtrans@example.com", "TransPass123", role="transporter")
        hubs = Hub.query.order_by(Hub.id.asc()).all()

        # Shipment 1 for r1 (with mocked chain -> VALID)
        mock_chain = MockChain()
        app.shipment_chain = mock_chain
        s1 = create_sender_shipment(
            sender_id=sender.id,
            receiver_id=r1.id,
            source="Mumbai",
            destination="Bengaluru",
            items=[{"product_name": "MRI Coil", "quantity": 2, "declared_value": 15000}],
            segments=[{"source_hub_id": hubs[0].id, "destination_hub_id": hubs[2].id}],
            registry=mock_chain,
        )
        asg1 = assign_transporter_to_segment(s1.id, sender.id, s1.segments[0].id, tr.id, registry=mock_chain)
        respond_to_assignment(asg1.id, tr.id, "accept", registry=mock_chain)

        # Shipment 2 for r2 (to verify isolation)
        s2 = create_sender_shipment(
            sender_id=sender.id,
            receiver_id=r2.id,
            source="Chennai",
            destination="Kolkata",
            items=[{"product_name": "Server Rack", "quantity": 1, "declared_value": 9000}],
            segments=[{"source_hub_id": hubs[3].id, "destination_hub_id": hubs[4].id}],
            registry=None,
        )
        sender_id, r1_id = sender.id, r1.id
        s1_id, s2_id = s1.id, s2.id
        s1_seg_id, tr_id = s1.segments[0].id, tr.id
        s1_track, s2_track = s1.tracking_number, s2.tracking_number

    # 1. Receiver r1 logs in -> redirects to /receiver/dashboard & sees only s1
    # Quick sanity check on transporter demo login redirect
    dt_res = c.get("/demo-login/transporter", follow_redirects=False)
    assert dt_res.status_code == 302
    assert "/transporter/dashboard" in dt_res.headers["Location"]
    _logout(c)

    r_tok = _csrf(c, "/login")
    r_login = c.post(
        "/login",
        data={"csrf_token": r_tok, "identifier": "receiver@academicsuccess.com", "password": "Receiver@12345"},
        follow_redirects=False,
    )
    assert r_login.status_code == 302
    assert "/receiver/dashboard" in r_login.headers["Location"]

    dash = c.get("/receiver/dashboard")
    assert dash.status_code == 200
    assert s1_track.encode() in dash.data
    assert s2_track.encode() not in dash.data

    # 2. r1 cannot access r2's shipment (403)
    assert c.get(f"/receiver/shipments/{s2_id}").status_code == 403
    conf_tok = _csrf(c, f"/receiver/shipments/{s1_id}")
    assert c.post(f"/receiver/shipments/{s2_id}/confirm", data={"csrf_token": conf_tok}).status_code == 403

    # 3. Tracking detail shows items, segments, assignments, and VALID verification
    det = c.get(f"/receiver/shipments/{s1_id}")
    assert det.status_code == 200
    assert b"MRI Coil" in det.data
    assert b"VALID" in det.data

    # 4. Delivery confirmation blocked before all segments are COMPLETED
    early_conf = c.post(
        f"/receiver/shipments/{s1_id}/confirm",
        data={"csrf_token": conf_tok, "comments": "Early"},
        follow_redirects=True,
    )
    assert b"after all route segments are completed" in early_conf.data

    # Complete segment, then fund invoice escrow and confirm delivery -> DELIVERED + DeliveryConfirmed
    with app.app_context():
        update_segment_milestone(s1_seg_id, tr_id, "SegmentCompleted", "Arrived at Bengaluru", registry=app.shipment_chain)
        from app.services.wallet_service import admin_credit_wallet, configure_shipment_payments, fund_invoice_escrow
        adm = User.query.filter_by(role="admin").first()
        admin_credit_wallet(adm.id, r1_id, "15000.00", "Receiver topup", f"p4b3-topup-{s1_id}")
        configure_shipment_payments(s1_id, sender_id, "15000.00", {s1_seg_id: "0.00"})
        fund_invoice_escrow(s1_id, r1_id)

    ok_conf = c.post(
        f"/receiver/shipments/{s1_id}/confirm",
        data={"csrf_token": conf_tok, "comments": "Received intact"},
        follow_redirects=True,
    )
    assert ok_conf.status_code == 200
    assert b"Delivery confirmed for shipment" in ok_conf.data
    assert b"DeliveryConfirmed" in ok_conf.data

    # 5. Duplicate delivery confirmation blocked
    dup_conf = c.post(
        f"/receiver/shipments/{s1_id}/confirm",
        data={"csrf_token": conf_tok, "comments": "Again"},
        follow_redirects=True,
    )
    assert b"already been confirmed" in dup_conf.data

    # 6. Offline verification status (OFFCHAIN_ONLY) for s2 when logged in as r2
    _logout(c)
    r2_tok = _csrf(c, "/login")
    c.post("/login", data={"csrf_token": r2_tok, "identifier": "other_receiver", "password": "RecvPass123"}, follow_redirects=True)
    app.shipment_chain = None
    det2 = c.get(f"/receiver/shipments/{s2_id}")
    assert det2.status_code == 200
    assert b"OFFCHAIN_ONLY" in det2.data

    # 7. Tampered event & broken hash-chain detection on receiver tracking page
    with app.app_context():
        ship1 = db.session.get(Shipment, s1_id)
        ev1 = ship1.events[0]
        ev2 = ship1.events[1]
        ev1.description = "TAMPERED_BY_DB"
        ev2.previous_event_hash = "e" * 64
        ev2.event_hash = compute_shipment_event_hash(
            ev2.shipment_id,
            ev2.sequence_number,
            ev2.actor_id,
            ev2.event_type,
            ev2.description,
            ev2.timestamp,
            ev2.route_segment_id,
            ev2.previous_event_hash,
        )
        db.session.commit()

    _logout(c)
    r1_tok2 = _csrf(c, "/login")
    c.post("/login", data={"csrf_token": r1_tok2, "identifier": "receiver@academicsuccess.com", "password": "Receiver@12345"}, follow_redirects=True)
    det_tamp = c.get(f"/receiver/shipments/{s1_id}")
    assert b"TAMPERED" in det_tamp.data
    assert b"CHAIN_BROKEN" in det_tamp.data


def test_phase4c_e2e_multi_segment_lifecycle(client):
    from app.extensions import db
    from app.models import Hub, Shipment, TransporterAssignment, User
    from app.models.shipment import GENESIS_EVENT_HASH
    from app.services import auth_service
    from app.services.shipment_service import verify_shipment_history

    c, app = client
    with app.app_context():
        t1 = auth_service.create_user("e2e_t1", "e2e_t1@example.com", "TransPass123", role="transporter")
        t2_rej = auth_service.create_user("e2e_t2_rej", "e2e_t2r@example.com", "TransPass123", role="transporter")
        t2 = auth_service.create_user("e2e_t2", "e2e_t2@example.com", "TransPass123", role="transporter")
        recv = User.query.filter_by(role="receiver").first()
        other_recv = auth_service.create_user("e2e_other_recv", "e2e_or@example.com", "RecvPass123", role="receiver")
        hubs = Hub.query.order_by(Hub.id.asc()).all()
        t1_id, t2_rej_id, t2_id = t1.id, t2_rej.id, t2.id
        recv_id, other_recv_id = recv.id, other_recv.id
        h1_id, h2_id, h3_id = hubs[0].id, hubs[1].id, hubs[2].id

    # A. Sender creates a 2-segment shipment with 2 items
    s_tok = _csrf(c, "/login")
    c.post("/login", data={"csrf_token": s_tok, "identifier": "sender@academicsuccess.com", "password": "Sender@12345"}, follow_redirects=True)
    new_tok = _csrf(c, "/sender/shipments/new")
    c.post(
        "/sender/shipments/new",
        data={
            "csrf_token": new_tok,
            "receiver_id": str(recv_id),
            "source": "Mumbai",
            "destination": "Bengaluru",
            "product_name[]": ["Vaccine Batch A", "Cold Box"],
            "quantity[]": ["50", "10"],
            "declared_value[]": ["20000", "4000"],
            "source_hub_id[]": [str(h1_id), str(h2_id)],
            "destination_hub_id[]": [str(h2_id), str(h3_id)],
        },
        follow_redirects=True,
    )

    with app.app_context():
        ship = Shipment.query.order_by(Shipment.id.desc()).first()
        assert ship.status == "CREATED"
        assert len(ship.items) == 2
        assert [sg.sequence_number for sg in ship.segments] == [1, 2]
        assert ship.events[0].event_type == "ShipmentCreated"
        ship_id = ship.id
        seg1_id, seg2_id = ship.segments[0].id, ship.segments[1].id

    # B. Assign t1 to Seg 1 and t2_rej to Seg 2
    asg_tok = _csrf(c, f"/sender/shipments/{ship_id}")
    c.post(f"/sender/shipments/{ship_id}/assign", data={"csrf_token": asg_tok, "segment_id": str(seg1_id), "transporter_id": str(t1_id)}, follow_redirects=True)
    c.post(f"/sender/shipments/{ship_id}/assign", data={"csrf_token": asg_tok, "segment_id": str(seg2_id), "transporter_id": str(t2_rej_id)}, follow_redirects=True)
    _logout(c)

    with app.app_context():
        a1_id = TransporterAssignment.query.filter_by(route_segment_id=seg1_id, transporter_id=t1_id).first().id
        a2_rej_id = TransporterAssignment.query.filter_by(route_segment_id=seg2_id, transporter_id=t2_rej_id).first().id

    # C. t1 accepts Seg 1 -> shipment stays ASSIGNED because Seg 2 is still PENDING
    t1_tok = _csrf(c, "/login")
    c.post("/login", data={"csrf_token": t1_tok, "identifier": "e2e_t1", "password": "TransPass123"}, follow_redirects=True)
    t1_det_tok = _csrf(c, f"/transporter/assignments/{a1_id}")
    c.post(f"/transporter/assignments/{a1_id}/respond", data={"csrf_token": t1_det_tok, "decision": "accept"}, follow_redirects=True)
    with app.app_context():
        assert db.session.get(Shipment, ship_id).status == "ASSIGNED"

    # t1 cannot access a2_rej or update Seg 2
    assert c.get(f"/transporter/assignments/{a2_rej_id}").status_code == 403
    assert c.post(f"/transporter/segments/{seg2_id}/event", data={"csrf_token": t1_det_tok, "event_type": "PickupConfirmed"}).status_code == 403
    _logout(c)

    # D. t2_rej rejects Seg 2 -> Sender reassigns to t2 -> t2 accepts -> shipment becomes ACCEPTED
    tr_tok = _csrf(c, "/login")
    c.post("/login", data={"csrf_token": tr_tok, "identifier": "e2e_t2_rej", "password": "TransPass123"}, follow_redirects=True)
    tr_det_tok = _csrf(c, f"/transporter/assignments/{a2_rej_id}")
    c.post(f"/transporter/assignments/{a2_rej_id}/respond", data={"csrf_token": tr_det_tok, "decision": "reject", "reason": "Route unavailable"}, follow_redirects=True)
    _logout(c)

    s_tok2 = _csrf(c, "/login")
    c.post("/login", data={"csrf_token": s_tok2, "identifier": "sender@academicsuccess.com", "password": "Sender@12345"}, follow_redirects=True)
    asg_tok2 = _csrf(c, f"/sender/shipments/{ship_id}")
    c.post(f"/sender/shipments/{ship_id}/assign", data={"csrf_token": asg_tok2, "segment_id": str(seg2_id), "transporter_id": str(t2_id)}, follow_redirects=True)
    _logout(c)

    with app.app_context():
        seg2_asgs = TransporterAssignment.query.filter_by(route_segment_id=seg2_id).order_by(TransporterAssignment.id.asc()).all()
        assert [a.assignment_status for a in seg2_asgs] == ["REJECTED", "PENDING"]
        a2_id = seg2_asgs[1].id

    t2_tok = _csrf(c, "/login")
    c.post("/login", data={"csrf_token": t2_tok, "identifier": "e2e_t2", "password": "TransPass123"}, follow_redirects=True)
    t2_det_tok = _csrf(c, f"/transporter/assignments/{a2_id}")
    c.post(f"/transporter/assignments/{a2_id}/respond", data={"csrf_token": t2_det_tok, "decision": "accept"}, follow_redirects=True)
    with app.app_context():
        assert db.session.get(Shipment, ship_id).status == "ACCEPTED"

    # t2 cannot start Seg 2 before Seg 1 is COMPLETED
    early_seg2 = c.post(
        f"/transporter/segments/{seg2_id}/event",
        data={"csrf_token": t2_det_tok, "assignment_id": str(a2_id), "event_type": "PickupConfirmed"},
        follow_redirects=True,
    )
    assert b"Previous route segment must be completed" in early_seg2.data
    _logout(c)

    # E. t1 completes Seg 1 -> Seg 2 stays PENDING, shipment becomes IN_TRANSIT
    t1_tok2 = _csrf(c, "/login")
    c.post("/login", data={"csrf_token": t1_tok2, "identifier": "e2e_t1", "password": "TransPass123"}, follow_redirects=True)
    t1_det_tok2 = _csrf(c, f"/transporter/assignments/{a1_id}")
    for ev_name in ("PickupConfirmed", "InTransit", "ArrivedAtHub", "SegmentCompleted"):
        c.post(f"/transporter/segments/{seg1_id}/event", data={"csrf_token": t1_det_tok2, "assignment_id": str(a1_id), "event_type": ev_name}, follow_redirects=True)
    _logout(c)

    with app.app_context():
        ship = db.session.get(Shipment, ship_id)
        assert ship.segments[0].status == "COMPLETED"
        assert ship.segments[1].status == "PENDING"
        assert ship.status == "IN_TRANSIT"

    # F. Receiver cannot confirm delivery while Seg 2 is incomplete; other receiver gets 403
    r_tok = _csrf(c, "/login")
    c.post("/login", data={"csrf_token": r_tok, "identifier": "receiver@academicsuccess.com", "password": "Receiver@12345"}, follow_redirects=True)
    r_det_tok = _csrf(c, f"/receiver/shipments/{ship_id}")
    early_deliv = c.post(f"/receiver/shipments/{ship_id}/confirm", data={"csrf_token": r_det_tok}, follow_redirects=True)
    assert b"after all route segments are completed" in early_deliv.data
    _logout(c)

    or_tok = _csrf(c, "/login")
    c.post("/login", data={"csrf_token": or_tok, "identifier": "e2e_other_recv", "password": "RecvPass123"}, follow_redirects=True)
    assert c.get(f"/receiver/shipments/{ship_id}").status_code == 403
    _logout(c)

    # G. t2 completes Seg 2 -> Receiver funds invoice & confirms delivery -> DELIVERED + full hash chain intact
    t2_tok2 = _csrf(c, "/login")
    c.post("/login", data={"csrf_token": t2_tok2, "identifier": "e2e_t2", "password": "TransPass123"}, follow_redirects=True)
    t2_det_tok2 = _csrf(c, f"/transporter/assignments/{a2_id}")
    for ev_name in ("PickupConfirmed", "InTransit", "ArrivedAtHub", "SegmentCompleted"):
        c.post(f"/transporter/segments/{seg2_id}/event", data={"csrf_token": t2_det_tok2, "assignment_id": str(a2_id), "event_type": ev_name}, follow_redirects=True)
    _logout(c)

    with app.app_context():
        from app.services.wallet_service import admin_credit_wallet, configure_shipment_payments, fund_invoice_escrow
        adm = User.query.filter_by(role="admin").first()
        ship_obj = db.session.get(Shipment, ship_id)
        admin_credit_wallet(adm.id, recv_id, "24000.00", "E2E receiver topup", f"p4c-topup-{ship_id}")
        configure_shipment_payments(ship_id, ship_obj.sender_id, "24000.00", {seg1_id: "0.00", seg2_id: "0.00"})
        fund_invoice_escrow(ship_id, recv_id)

    r_tok2 = _csrf(c, "/login")
    c.post("/login", data={"csrf_token": r_tok2, "identifier": "receiver@academicsuccess.com", "password": "Receiver@12345"}, follow_redirects=True)
    r_det_tok2 = _csrf(c, f"/receiver/shipments/{ship_id}")
    ok_deliv = c.post(f"/receiver/shipments/{ship_id}/confirm", data={"csrf_token": r_det_tok2, "comments": "All intact"}, follow_redirects=True)
    assert b"Delivery confirmed for shipment" in ok_deliv.data

    # Duplicate confirmation prevented
    dup_deliv = c.post(f"/receiver/shipments/{ship_id}/confirm", data={"csrf_token": r_det_tok2}, follow_redirects=True)
    assert b"already been confirmed" in dup_deliv.data

    # Verify complete hash-chain integrity & offline blockchain status
    with app.app_context():
        ship = db.session.get(Shipment, ship_id)
        assert ship.status == "DELIVERED"
        evs = ship.events
        assert [e.sequence_number for e in evs] == list(range(1, len(evs) + 1))
        assert evs[0].previous_event_hash == GENESIS_EVENT_HASH
        for i in range(1, len(evs)):
            assert evs[i].previous_event_hash == evs[i - 1].event_hash
            assert evs[i].blockchain_status == "FAILED"
            assert evs[i].blockchain_tx_hash is None
        ver = verify_shipment_history(ship, registry=None)
        assert all(v["checks"]["db_hash_matches"] and v["checks"]["sequence_continuous"] and v["checks"]["previous_hash_continuous"] for v in ver.values())


def test_phase5b1_wallet_and_admin_funding(client):
    from decimal import Decimal
    from sqlalchemy.exc import IntegrityError
    from app.extensions import db
    from app.models import User, Wallet, WalletTransaction
    from app.services.wallet_service import (
        admin_credit_wallet,
        get_or_create_wallet,
        get_wallet_balance,
        list_wallet_transactions,
    )

    c, app = client
    with app.app_context():
        admin_u = User.query.filter_by(role="admin").first()
        sender_u = User.query.filter_by(username="demo_sender").first()
        recv_u = User.query.filter_by(username="demo_receiver").first()

        # 1. Wallet creation & default 0.00 balance
        w = get_or_create_wallet(sender_u.id)
        assert w.balance == Decimal("0.00")
        assert w.currency == "SIM_INR"
        assert get_wallet_balance(sender_u.id) == Decimal("0.00")

        # 2. One-wallet-per-user constraint
        db.session.add(Wallet(user_id=sender_u.id, balance=Decimal("10.00")))
        with pytest.raises(IntegrityError):
            db.session.commit()
        db.session.rollback()

        # 3. Negative balance blocked by DB CHECK constraint
        w = get_or_create_wallet(sender_u.id)
        w.balance = Decimal("-1.00")
        with pytest.raises(IntegrityError):
            db.session.commit()
        db.session.rollback()

        # 4. Admin credit success + transaction record
        txn = admin_credit_wallet(
            admin_id=admin_u.id,
            user_id=sender_u.id,
            amount="1500.50",
            description="Initial demo credit",
            idempotency_key="p5b1-credit-1",
        )
        assert txn.txn_type == "ADMIN_CREDIT"
        assert txn.amount == Decimal("1500.50")
        assert txn.balance_after == Decimal("1500.50")
        assert get_wallet_balance(sender_u.id) == Decimal("1500.50")
        assert len(list_wallet_transactions(sender_u.id)) == 1

        # 5. Duplicate idempotency key prevented
        with pytest.raises(ValueError, match="Duplicate idempotency key"):
            admin_credit_wallet(
                admin_id=admin_u.id,
                user_id=sender_u.id,
                amount="500.00",
                description="Retry",
                idempotency_key="p5b1-credit-1",
            )
        assert get_wallet_balance(sender_u.id) == Decimal("1500.50")

        # 6. Negative, zero, and invalid decimal inputs rejected
        for bad_amt in ("0", "0.00", "-100", "abc", 12.34, "NaN", ""):
            with pytest.raises(ValueError):
                admin_credit_wallet(admin_u.id, sender_u.id, bad_amt, "Bad", f"bad-{bad_amt}")

        # 7. Non-admin cannot credit wallets (service layer)
        with pytest.raises(PermissionError):
            admin_credit_wallet(recv_u.id, sender_u.id, "100.00", "Hack", "non-admin-1")

        # 8. Rollback when ledger insertion fails (balance must remain unchanged)
        orig_commit = db.session.commit
        def _fail_commit():
            raise RuntimeError("Simulated DB commit failure")
        db.session.commit = _fail_commit
        try:
            with pytest.raises(RuntimeError, match="Simulated DB commit failure"):
                admin_credit_wallet(admin_u.id, sender_u.id, "250.00", "Should rollback", "rollback-1")
        finally:
            db.session.commit = orig_commit
        assert get_wallet_balance(sender_u.id) == Decimal("1500.50")
        assert WalletTransaction.query.filter_by(idempotency_key="rollback-1").first() is None

        sender_id = sender_u.id

    # 9. Unauthorized wallet access & non-admin POST blocked via web routes
    s_tok = _csrf(c, "/login")
    c.post("/login", data={"csrf_token": s_tok, "identifier": "sender@academicsuccess.com", "password": "Sender@12345"}, follow_redirects=True)
    assert c.get("/admin/wallets").status_code == 302
    w_tok = _csrf(c, "/sender/dashboard")
    unauth_post = c.post(f"/admin/wallets/{sender_id}/credit", data={"csrf_token": w_tok, "amount": "500", "description": "Self credit"}, follow_redirects=False)
    assert unauth_post.status_code == 302
    _logout(c)

    # 10. Admin web UI (/admin/wallets + POST credit)
    a_tok = _csrf(c, "/login")
    c.post("/login", data={"csrf_token": a_tok, "identifier": "admin", "password": "Admin@12345"}, follow_redirects=True)
    page = c.get("/admin/wallets")
    assert page.status_code == 200
    assert b"SIMULATED PAYMENT" in page.data
    adm_tok = _csrf(c, "/admin/wallets")
    cr_res = c.post(
        f"/admin/wallets/{sender_id}/credit",
        data={"csrf_token": adm_tok, "amount": "250.00", "description": "Admin UI topup"},
        follow_redirects=True,
    )
    assert cr_res.status_code == 200
    assert b"Credited 250.00 SIM_INR" in cr_res.data
    with app.app_context():
        assert get_wallet_balance(sender_id) == Decimal("1750.50")


def test_phase5b2_simulated_payment_workflow(client):
    from decimal import Decimal
    from app.extensions import db
    from app.models import Hub, RouteSegment, Shipment, ShipmentEscrow, User, WalletTransaction
    from app.services import auth_service
    from app.services.shipment_service import (
        assign_transporter_to_segment,
        confirm_shipment_delivery,
        create_sender_shipment,
        respond_to_assignment,
        update_segment_milestone,
    )
    from app.services.wallet_service import (
        admin_credit_wallet,
        configure_shipment_payments,
        fund_invoice_escrow,
        fund_transport_escrow,
        get_wallet_balance,
        payout_segment_in_tx,
    )

    c, app = client
    with app.app_context():
        adm = User.query.filter_by(role="admin").first()
        sender = User.query.filter_by(username="demo_sender").first()
        other_sender = auth_service.create_user("p5b2_other_s", "p5b2_os@example.com", "Pass12345", role="sender")
        recv = User.query.filter_by(role="receiver").first()
        t_rej = auth_service.create_user("p5b2_trej", "p5b2_tr@example.com", "Pass12345", role="transporter")
        t1 = auth_service.create_user("p5b2_t1", "p5b2_t1@example.com", "Pass12345", role="transporter")
        t2 = auth_service.create_user("p5b2_t2", "p5b2_t2@example.com", "Pass12345", role="transporter")
        hubs = Hub.query.order_by(Hub.id.asc()).all()

        # Create 3-segment shipment (Seg1=500, Seg2=0 zero-fee, Seg3=700)
        ship = create_sender_shipment(
            sender_id=sender.id,
            receiver_id=recv.id,
            source="Mumbai",
            destination="Chennai",
            items=[{"product_name": "Turbine", "quantity": 1, "declared_value": 10000}],
            segments=[
                {"source_hub_id": hubs[0].id, "destination_hub_id": hubs[1].id},
                {"source_hub_id": hubs[1].id, "destination_hub_id": hubs[2].id},
                {"source_hub_id": hubs[2].id, "destination_hub_id": hubs[3].id},
            ],
        )
        s_id = ship.id
        seg1_id, seg2_id, seg3_id = [s.id for s in ship.segments]

        # 1. Another sender cannot configure payments (PermissionError)
        with pytest.raises(PermissionError):
            configure_shipment_payments(s_id, other_sender.id, "5000.00", {seg1_id: "500.00", seg2_id: "0.00", seg3_id: "700.00"})

        # 2. Sender configures invoice (5000) and segment fees (500 + 0 + 700 = 1200)
        esc = configure_shipment_payments(s_id, sender.id, "5000.00", {seg1_id: "500.00", seg2_id: "0.00", seg3_id: "700.00"})
        assert esc.invoice_amount == Decimal("5000.00")
        assert esc.transport_amount == Decimal("1200.00")

        # 3. Insufficient Sender balance rejected
        with pytest.raises(ValueError, match="Insufficient wallet balance"):
            fund_transport_escrow(s_id, sender.id)

        # Fund Sender & Receiver wallets via Admin
        admin_credit_wallet(adm.id, sender.id, "2000.00", "Sender transport fund", "p5b2-adm-s")
        admin_credit_wallet(adm.id, recv.id, "3000.00", "Partial receiver fund", "p5b2-adm-r1")

        # 4. Sender funds transport escrow; duplicate funding prevented / idempotent
        esc = fund_transport_escrow(s_id, sender.id)
        assert esc.transport_status == "LOCKED"
        assert get_wallet_balance(sender.id) == Decimal("800.00")
        # Idempotent replay does not double-debit
        fund_transport_escrow(s_id, sender.id, idempotency_key=f"transport-lock-{s_id}")
        assert get_wallet_balance(sender.id) == Decimal("800.00")
        # Different key when already LOCKED is rejected
        with pytest.raises(ValueError, match="already funded"):
            fund_transport_escrow(s_id, sender.id, idempotency_key="transport-lock-retry-2")

        # Cannot modify segment fees after transport escrow is LOCKED
        with pytest.raises(ValueError, match="Cannot modify segment transport fees"):
            configure_shipment_payments(s_id, sender.id, "5000.00", {seg1_id: "600.00", seg2_id: "0.00", seg3_id: "700.00"})

        # 5. Insufficient Receiver balance rejected
        with pytest.raises(ValueError, match="Insufficient wallet balance"):
            fund_invoice_escrow(s_id, recv.id)

        admin_credit_wallet(adm.id, recv.id, "3000.00", "Remaining receiver fund", "p5b2-adm-r2")
        esc = fund_invoice_escrow(s_id, recv.id)
        assert esc.invoice_status == "LOCKED"
        assert get_wallet_balance(recv.id) == Decimal("1000.00")
        with pytest.raises(ValueError, match="already funded"):
            fund_invoice_escrow(s_id, recv.id, idempotency_key="invoice-lock-retry-2")

        # 6. Assign t_rej to Seg 1 -> reject -> reassign to t1; assign t1 to Seg 2; t2 to Seg 3
        a_rej = assign_transporter_to_segment(s_id, sender.id, seg1_id, t_rej.id)
        respond_to_assignment(a_rej.id, t_rej.id, "reject", "Unavailable")
        a1 = assign_transporter_to_segment(s_id, sender.id, seg1_id, t1.id)
        a2 = assign_transporter_to_segment(s_id, sender.id, seg2_id, t1.id)
        a3 = assign_transporter_to_segment(s_id, sender.id, seg3_id, t2.id)
        respond_to_assignment(a1.id, t1.id, "accept")
        respond_to_assignment(a2.id, t1.id, "accept")
        respond_to_assignment(a3.id, t2.id, "accept")

        # Segment cannot be paid before completion
        with pytest.raises(ValueError, match="COMPLETED"):
            payout_segment_in_tx(db.session.get(RouteSegment, seg1_id), t1.id)
        db.session.rollback()
        assert db.session.get(RouteSegment, seg1_id).payment_status == "UNPAID"

        # 7. t1 completes Seg 1 -> only t1 gets 500.00 (t_rej gets 0), transport_status = PARTIAL
        update_segment_milestone(seg1_id, t1.id, "SegmentCompleted", "Seg 1 done")
        assert get_wallet_balance(t_rej.id) == Decimal("0.00")
        assert get_wallet_balance(t1.id) == Decimal("500.00")
        assert db.session.get(RouteSegment, seg1_id).payment_status == "PAID"
        assert db.session.get(ShipmentEscrow, s_id).transport_status == "PARTIAL"

        # Duplicate payout prevented
        with pytest.raises(ValueError, match="already been paid"):
            payout_segment_in_tx(db.session.get(RouteSegment, seg1_id), t1.id)
        db.session.rollback()

        # 8. t1 completes zero-fee Seg 2 -> no zero-value ledger txn created
        txn_count_before = WalletTransaction.query.count()
        update_segment_milestone(seg2_id, t1.id, "SegmentCompleted", "Zero-fee seg done")
        assert WalletTransaction.query.count() == txn_count_before
        assert db.session.get(RouteSegment, seg2_id).payment_status == "UNPAID"

        # 9. Delivery blocked until all segments completed
        with pytest.raises(ValueError, match="all route segments are completed"):
            confirm_shipment_delivery(s_id, recv.id, "Too early")

        # 10. t2 completes Seg 3 -> t2 gets 700.00, transport_status = SETTLED
        update_segment_milestone(seg3_id, t2.id, "SegmentCompleted", "Seg 3 done")
        assert get_wallet_balance(t2.id) == Decimal("700.00")
        assert db.session.get(ShipmentEscrow, s_id).transport_status == "SETTLED"

        # 11. Failed delivery transaction rolls back all financial & shipment changes
        orig_commit = db.session.commit
        def _boom():
            raise RuntimeError("Simulated delivery commit crash")
        db.session.commit = _boom
        try:
            with pytest.raises(RuntimeError, match="Simulated delivery commit crash"):
                confirm_shipment_delivery(s_id, recv.id, "Should rollback")
        finally:
            db.session.commit = orig_commit

        assert db.session.get(Shipment, s_id).status != "DELIVERED"
        assert db.session.get(ShipmentEscrow, s_id).invoice_status == "LOCKED"
        assert get_wallet_balance(sender.id) == Decimal("800.00")

        # 12. Successful delivery releases 5000.00 invoice escrow to Sender
        confirm_shipment_delivery(s_id, recv.id, "All good")
        assert db.session.get(Shipment, s_id).status == "DELIVERED"
        assert db.session.get(ShipmentEscrow, s_id).invoice_status == "RELEASED"
        assert get_wallet_balance(sender.id) == Decimal("5800.00")

        # 13. Duplicate delivery confirmation cannot release funds twice
        with pytest.raises(ValueError, match="already been confirmed"):
            confirm_shipment_delivery(s_id, recv.id, "Duplicate")
        assert get_wallet_balance(sender.id) == Decimal("5800.00")

        # 14. Delivery blocked when invoice escrow is not LOCKED (separate shipment)
        ship2 = create_sender_shipment(
            sender_id=sender.id,
            receiver_id=recv.id,
            source="Delhi",
            destination="Kolkata",
            items=[{"product_name": "Box", "quantity": 1}],
            segments=[{"source_hub_id": hubs[1].id, "destination_hub_id": hubs[4].id}],
        )
        asg2 = assign_transporter_to_segment(ship2.id, sender.id, ship2.segments[0].id, t1.id)
        respond_to_assignment(asg2.id, t1.id, "accept")
        update_segment_milestone(ship2.segments[0].id, t1.id, "SegmentCompleted", "Done")
        with pytest.raises(ValueError, match="must be LOCKED"):
            confirm_shipment_delivery(ship2.id, recv.id, "Unfunded invoice")


def test_phase4b1_sender_portal_and_auth(client):
    from app.models import Hub, Shipment, User
    from app.models.shipment import GENESIS_EVENT_HASH
    from app.services import auth_service

    c, app = client

    # 1. Transporter registration via /register
    reg_tok = _csrf(c, "/register")
    reg_res = c.post(
        "/register",
        data={
            "csrf_token": reg_tok,
            "username": "new_transporter",
            "email": "new_trans@example.com",
            "mobile": "+91 9876543210",
            "role": "transporter",
            "password": "TransPass123",
        },
        follow_redirects=False,
    )
    assert reg_res.status_code == 302
    with app.app_context():
        tu = User.query.filter_by(username="new_transporter").first()
        assert tu is not None and tu.role == "transporter"
        # Seeded Indian hubs exist and are idempotent (5 hubs)
        assert Hub.query.count() == 5

    # Transporter login redirects to /transporter/dashboard
    t_tok = _csrf(c, "/login")
    t_login = c.post(
        "/login",
        data={"csrf_token": t_tok, "identifier": "new_transporter", "password": "TransPass123"},
        follow_redirects=False,
    )
    assert t_login.status_code == 302
    assert "/transporter/dashboard" in t_login.headers["Location"]
    _logout(c)

    # 2. Legacy user & Admin dashboards remain functional
    u_tok = _csrf(c, "/login")
    u_login = c.post("/login", data={"csrf_token": u_tok, "identifier": "demo_user", "password": "Demo@12345"}, follow_redirects=False)
    assert "/user/dashboard" in u_login.headers["Location"]
    _logout(c)

    a_tok = _csrf(c, "/login")
    a_login = c.post("/login", data={"csrf_token": a_tok, "identifier": "admin", "password": "Admin@12345"}, follow_redirects=False)
    assert "/admin/dashboard" in a_login.headers["Location"]
    _logout(c)

    # 3. Sender login redirects to /sender/dashboard
    s_tok = _csrf(c, "/login")
    s_login = c.post(
        "/login",
        data={"csrf_token": s_tok, "identifier": "sender@academicsuccess.com", "password": "Sender@12345"},
        follow_redirects=False,
    )
    assert s_login.status_code == 302
    assert "/sender/dashboard" in s_login.headers["Location"]

    dash = c.get("/sender/dashboard")
    assert dash.status_code == 200
    assert b"Sender Portal Dashboard" in dash.data

    with app.app_context():
        recv = User.query.filter_by(role="receiver").first()
        non_recv = User.query.filter_by(username="demo_user").first()
        hubs = Hub.query.order_by(Hub.id.asc()).all()
        recv_id, non_recv_id = recv.id, non_recv.id
        h1_id, h2_id, h3_id = hubs[0].id, hubs[1].id, hubs[2].id

    # 4. Receiver validation rejects non-receiver user
    new_tok = _csrf(c, "/sender/shipments/new")
    bad_recv = c.post(
        "/sender/shipments/new",
        data={
            "csrf_token": new_tok,
            "receiver_id": str(non_recv_id),
            "source": "Mumbai",
            "destination": "Bengaluru",
            "product_name[]": ["Widget"],
            "quantity[]": ["5"],
            "declared_value[]": ["1000"],
            "source_hub_id[]": [str(h1_id)],
            "destination_hub_id[]": [str(h2_id)],
        },
        follow_redirects=True,
    )
    assert bad_recv.status_code == 200
    assert b"active receiver account" in bad_recv.data

    # 5. Create shipment with multiple items and multiple ordered segments
    ok_res = c.post(
        "/sender/shipments/new",
        data={
            "csrf_token": new_tok,
            "receiver_id": str(recv_id),
            "source": "Mumbai",
            "destination": "Bengaluru",
            "product_name[]": ["Pharma Box", "Thermal Pack"],
            "quantity[]": ["10", "20"],
            "declared_value[]": ["5000", ""],
            "source_hub_id[]": [str(h1_id), str(h2_id)],
            "destination_hub_id[]": [str(h2_id), str(h3_id)],
        },
        follow_redirects=True,
    )
    assert ok_res.status_code == 200
    assert b"Pharma Box" in ok_res.data
    assert b"Thermal Pack" in ok_res.data
    assert b"ShipmentCreated" in ok_res.data
    assert b"FAILED (Offline)" in ok_res.data

    # Create second shipment and verify unique tracking numbers + event hash chain
    ok_res2 = c.post(
        "/sender/shipments/new",
        data={
            "csrf_token": new_tok,
            "receiver_id": str(recv_id),
            "source": "Chennai",
            "destination": "Kolkata",
            "product_name[]": ["Electronics"],
            "quantity[]": ["3"],
            "declared_value[]": ["2500"],
            "source_hub_id[]": [str(h1_id)],
            "destination_hub_id[]": [str(h3_id)],
        },
        follow_redirects=True,
    )
    assert ok_res2.status_code == 200

    with app.app_context():
        ships = Shipment.query.order_by(Shipment.id.asc()).all()
        assert len(ships) == 2
        assert ships[0].tracking_number != ships[1].tracking_number
        assert len(ships[0].items) == 2
        assert [sg.sequence_number for sg in ships[0].segments] == [1, 2]
        ev = ships[0].events[0]
        assert ev.sequence_number == 1
        assert ev.previous_event_hash == GENESIS_EVENT_HASH
        assert len(ev.event_hash) == 64
        assert ev.blockchain_status == "FAILED"
        assert ev.blockchain_tx_hash is None
        ship1_id = ships[0].id

        # Create a second sender who must NOT access ship1_id
        auth_service.create_user("other_sender", "other_sender@example.com", "OtherPass123", role="sender")

    # 6. Sender can view own shipment
    assert c.get(f"/sender/shipments/{ship1_id}").status_code == 200

    # 7. Another sender gets 403
    _logout(c)
    o_tok = _csrf(c, "/login")
    c.post("/login", data={"csrf_token": o_tok, "identifier": "other_sender", "password": "OtherPass123"}, follow_redirects=True)
    assert c.get(f"/sender/shipments/{ship1_id}").status_code == 403


def test_phase4b2_transporter_portal(client):
    from app.extensions import db
    from app.models import Hub, Shipment, TransporterAssignment, User
    from app.models.shipment import GENESIS_EVENT_HASH
    from app.services import auth_service

    c, app = client
    with app.app_context():
        t1 = auth_service.create_user("trans_p4b2_1", "tp4b2_1@example.com", "TransPass123", role="transporter")
        t2 = auth_service.create_user("trans_p4b2_2", "tp4b2_2@example.com", "TransPass123", role="transporter")
        recv = User.query.filter_by(role="receiver").first()
        hubs = Hub.query.order_by(Hub.id.asc()).all()
        t1_id, t2_id, recv_id = t1.id, t2.id, recv.id
        h1_id, h2_id = hubs[0].id, hubs[1].id

    # Sender creates a shipment
    s_tok = _csrf(c, "/login")
    c.post("/login", data={"csrf_token": s_tok, "identifier": "sender@academicsuccess.com", "password": "Sender@12345"}, follow_redirects=True)
    new_tok = _csrf(c, "/sender/shipments/new")
    c.post(
        "/sender/shipments/new",
        data={
            "csrf_token": new_tok,
            "receiver_id": str(recv_id),
            "source": "Mumbai",
            "destination": "New Delhi",
            "product_name[]": ["Medical Kit"],
            "quantity[]": ["5"],
            "declared_value[]": ["2500"],
            "source_hub_id[]": [str(h1_id)],
            "destination_hub_id[]": [str(h2_id)],
        },
        follow_redirects=True,
    )

    with app.app_context():
        ship = Shipment.query.order_by(Shipment.id.desc()).first()
        ship_id = ship.id
        seg_id = ship.segments[0].id

    # Sender assigns Transporter 1 to Segment 1
    asg_tok = _csrf(c, f"/sender/shipments/{ship_id}")
    asg_res = c.post(
        f"/sender/shipments/{ship_id}/assign",
        data={"csrf_token": asg_tok, "segment_id": str(seg_id), "transporter_id": str(t1_id)},
        follow_redirects=True,
    )
    assert asg_res.status_code == 200
    assert b"Transporter assigned to segment." in asg_res.data
    _logout(c)

    with app.app_context():
        a1_id = TransporterAssignment.query.filter_by(route_segment_id=seg_id, transporter_id=t1_id).first().id

    # Transporter 1 logs in -> dashboard shows assignment
    t1_tok = _csrf(c, "/login")
    c.post("/login", data={"csrf_token": t1_tok, "identifier": "trans_p4b2_1", "password": "TransPass123"}, follow_redirects=True)
    dash1 = c.get("/transporter/dashboard")
    assert dash1.status_code == 200
    assert b"Transporter Portal Dashboard" in dash1.data
    assert b"PENDING" in dash1.data

    # Reject without reason fails validation; reject with reason preserves row
    det_tok = _csrf(c, f"/transporter/assignments/{a1_id}")
    bad_rej = c.post(
        f"/transporter/assignments/{a1_id}/respond",
        data={"csrf_token": det_tok, "decision": "reject", "reason": ""},
        follow_redirects=True,
    )
    assert b"rejection reason is required" in bad_rej.data

    ok_rej = c.post(
        f"/transporter/assignments/{a1_id}/respond",
        data={"csrf_token": det_tok, "decision": "reject", "reason": "Truck under maintenance"},
        follow_redirects=True,
    )
    assert b"Assignment marked as REJECTED." in ok_rej.data
    _logout(c)

    # Sender reassigns Segment 1 to Transporter 2 (preserving t1's REJECTED history)
    s_tok2 = _csrf(c, "/login")
    c.post("/login", data={"csrf_token": s_tok2, "identifier": "sender@academicsuccess.com", "password": "Sender@12345"}, follow_redirects=True)
    asg_tok2 = _csrf(c, f"/sender/shipments/{ship_id}")
    c.post(
        f"/sender/shipments/{ship_id}/assign",
        data={"csrf_token": asg_tok2, "segment_id": str(seg_id), "transporter_id": str(t2_id)},
        follow_redirects=True,
    )
    _logout(c)

    with app.app_context():
        all_asgs = TransporterAssignment.query.filter_by(route_segment_id=seg_id).order_by(TransporterAssignment.id.asc()).all()
        assert len(all_asgs) == 2
        assert all_asgs[0].assignment_status == "REJECTED"
        assert all_asgs[1].assignment_status == "PENDING"
        a2_id = all_asgs[1].id

    # Transporter 1 cannot view t2's assignment or update t2's segment (403)
    t1_tok2 = _csrf(c, "/login")
    c.post("/login", data={"csrf_token": t1_tok2, "identifier": "trans_p4b2_1", "password": "TransPass123"}, follow_redirects=True)
    assert c.get(f"/transporter/assignments/{a2_id}").status_code == 403
    t1_ev_tok = _csrf(c, "/transporter/dashboard")
    assert c.post(
        f"/transporter/segments/{seg_id}/event",
        data={"csrf_token": t1_ev_tok, "event_type": "PickupConfirmed"},
    ).status_code == 403
    _logout(c)

    # Transporter 2 logs in: cannot update milestone while PENDING
    t2_tok = _csrf(c, "/login")
    c.post("/login", data={"csrf_token": t2_tok, "identifier": "trans_p4b2_2", "password": "TransPass123"}, follow_redirects=True)
    t2_det_tok = _csrf(c, f"/transporter/assignments/{a2_id}")
    assert c.post(
        f"/transporter/segments/{seg_id}/event",
        data={"csrf_token": t2_det_tok, "assignment_id": str(a2_id), "event_type": "PickupConfirmed"},
    ).status_code == 403

    # Transporter 2 accepts and records milestones sequentially
    acc_res = c.post(
        f"/transporter/assignments/{a2_id}/respond",
        data={"csrf_token": t2_det_tok, "decision": "accept"},
        follow_redirects=True,
    )
    assert b"Assignment marked as ACCEPTED." in acc_res.data

    for ev_name in ("PickupConfirmed", "InTransit", "ArrivedAtHub"):
        m_res = c.post(
            f"/transporter/segments/{seg_id}/event",
            data={"csrf_token": t2_det_tok, "assignment_id": str(a2_id), "event_type": ev_name, "description": f"Note {ev_name}"},
            follow_redirects=True,
        )
        assert ev_name.encode() in m_res.data

    # Duplicate milestone is rejected
    dup_res = c.post(
        f"/transporter/segments/{seg_id}/event",
        data={"csrf_token": t2_det_tok, "assignment_id": str(a2_id), "event_type": "PickupConfirmed"},
        follow_redirects=True,
    )
    assert b"already been recorded" in dup_res.data

    # Complete segment; further updates blocked
    comp_res = c.post(
        f"/transporter/segments/{seg_id}/event",
        data={"csrf_token": t2_det_tok, "assignment_id": str(a2_id), "event_type": "SegmentCompleted"},
        follow_redirects=True,
    )
    assert b"SegmentCompleted" in comp_res.data
    after_comp = c.post(
        f"/transporter/segments/{seg_id}/event",
        data={"csrf_token": t2_det_tok, "assignment_id": str(a2_id), "event_type": "InTransit"},
        follow_redirects=True,
    )
    assert b"Completed segments cannot be updated again" in after_comp.data

    # Verify hash-chain continuity & honest offline blockchain status across all events
    with app.app_context():
        ship = db.session.get(Shipment, ship_id)
        evs = ship.events
        assert [e.sequence_number for e in evs] == list(range(1, len(evs) + 1))
        assert evs[0].previous_event_hash == GENESIS_EVENT_HASH
        for i in range(1, len(evs)):
            assert evs[i].previous_event_hash == evs[i - 1].event_hash
            assert evs[i].blockchain_status == "FAILED"
            assert evs[i].blockchain_tx_hash is None


def test_phase4b3_receiver_portal(client):
    from types import SimpleNamespace
    from app.extensions import db
    from app.models import Hub, Shipment, User
    from app.models.shipment import compute_shipment_event_hash
    from app.services import auth_service
    from app.services.shipment_service import (
        assign_transporter_to_segment,
        create_sender_shipment,
        respond_to_assignment,
        update_segment_milestone,
    )

    class MockChain:
        def __init__(self):
            self.events = {}
            self.block_no = 500

        def send_event_tx(self, shipment_id, sequence_number, event_hash):
            self.block_no += 1
            self.events[(shipment_id, sequence_number)] = event_hash
            return f"0x{self.block_no:064x}"

        def wait_for_receipt(self, tx_hex, timeout=120):
            return SimpleNamespace(status=1, blockNumber=self.block_no)

        def get_receipt_if_mined(self, tx_hex):
            return SimpleNamespace(status=1, blockNumber=self.block_no)

        def verify_event(self, shipment_id, sequence_number, expected_hash):
            return self.events.get((shipment_id, sequence_number)) == expected_hash

    c, app = client
    with app.app_context():
        sender = User.query.filter_by(username="demo_sender").first()
        r1 = User.query.filter_by(username="demo_receiver").first()
        r2 = auth_service.create_user("other_receiver", "other_recv@example.com", "RecvPass123", role="receiver")
        tr = auth_service.create_user("recv_test_trans", "rtrans@example.com", "TransPass123", role="transporter")
        hubs = Hub.query.order_by(Hub.id.asc()).all()

        # Shipment 1 for r1 (with mocked chain -> VALID)
        mock_chain = MockChain()
        app.shipment_chain = mock_chain
        s1 = create_sender_shipment(
            sender_id=sender.id,
            receiver_id=r1.id,
            source="Mumbai",
            destination="Bengaluru",
            items=[{"product_name": "MRI Coil", "quantity": 2, "declared_value": 15000}],
            segments=[{"source_hub_id": hubs[0].id, "destination_hub_id": hubs[2].id}],
            registry=mock_chain,
        )
        asg1 = assign_transporter_to_segment(s1.id, sender.id, s1.segments[0].id, tr.id, registry=mock_chain)
        respond_to_assignment(asg1.id, tr.id, "accept", registry=mock_chain)

        # Shipment 2 for r2 (to verify isolation)
        s2 = create_sender_shipment(
            sender_id=sender.id,
            receiver_id=r2.id,
            source="Chennai",
            destination="Kolkata",
            items=[{"product_name": "Server Rack", "quantity": 1, "declared_value": 9000}],
            segments=[{"source_hub_id": hubs[3].id, "destination_hub_id": hubs[4].id}],
            registry=None,
        )
        sender_id, r1_id = sender.id, r1.id
        s1_id, s2_id = s1.id, s2.id
        s1_seg_id, tr_id = s1.segments[0].id, tr.id
        s1_track, s2_track = s1.tracking_number, s2.tracking_number

    # 1. Receiver r1 logs in -> redirects to /receiver/dashboard & sees only s1
    # Quick sanity check on transporter demo login redirect
    dt_res = c.get("/demo-login/transporter", follow_redirects=False)
    assert dt_res.status_code == 302
    assert "/transporter/dashboard" in dt_res.headers["Location"]
    _logout(c)

    r_tok = _csrf(c, "/login")
    r_login = c.post(
        "/login",
        data={"csrf_token": r_tok, "identifier": "receiver@academicsuccess.com", "password": "Receiver@12345"},
        follow_redirects=False,
    )
    assert r_login.status_code == 302
    assert "/receiver/dashboard" in r_login.headers["Location"]

    dash = c.get("/receiver/dashboard")
    assert dash.status_code == 200
    assert s1_track.encode() in dash.data
    assert s2_track.encode() not in dash.data

    # 2. r1 cannot access r2's shipment (403)
    assert c.get(f"/receiver/shipments/{s2_id}").status_code == 403
    conf_tok = _csrf(c, f"/receiver/shipments/{s1_id}")
    assert c.post(f"/receiver/shipments/{s2_id}/confirm", data={"csrf_token": conf_tok}).status_code == 403

    # 3. Tracking detail shows items, segments, assignments, and VALID verification
    det = c.get(f"/receiver/shipments/{s1_id}")
    assert det.status_code == 200
    assert b"MRI Coil" in det.data
    assert b"VALID" in det.data

    # 4. Delivery confirmation blocked before all segments are COMPLETED
    early_conf = c.post(
        f"/receiver/shipments/{s1_id}/confirm",
        data={"csrf_token": conf_tok, "comments": "Early"},
        follow_redirects=True,
    )
    assert b"after all route segments are completed" in early_conf.data

    # Complete segment, then fund invoice escrow and confirm delivery -> DELIVERED + DeliveryConfirmed
    with app.app_context():
        update_segment_milestone(s1_seg_id, tr_id, "SegmentCompleted", "Arrived at Bengaluru", registry=app.shipment_chain)
        from app.services.wallet_service import admin_credit_wallet, configure_shipment_payments, fund_invoice_escrow
        adm = User.query.filter_by(role="admin").first()
        admin_credit_wallet(adm.id, r1_id, "15000.00", "Receiver topup", f"p4b3-topup-{s1_id}")
        configure_shipment_payments(s1_id, sender_id, "15000.00", {s1_seg_id: "0.00"})
        fund_invoice_escrow(s1_id, r1_id)

    ok_conf = c.post(
        f"/receiver/shipments/{s1_id}/confirm",
        data={"csrf_token": conf_tok, "comments": "Received intact"},
        follow_redirects=True,
    )
    assert ok_conf.status_code == 200
    assert b"Delivery confirmed for shipment" in ok_conf.data
    assert b"DeliveryConfirmed" in ok_conf.data

    # 5. Duplicate delivery confirmation blocked
    dup_conf = c.post(
        f"/receiver/shipments/{s1_id}/confirm",
        data={"csrf_token": conf_tok, "comments": "Again"},
        follow_redirects=True,
    )
    assert b"already been confirmed" in dup_conf.data

    # 6. Offline verification status (OFFCHAIN_ONLY) for s2 when logged in as r2
    _logout(c)
    r2_tok = _csrf(c, "/login")
    c.post("/login", data={"csrf_token": r2_tok, "identifier": "other_receiver", "password": "RecvPass123"}, follow_redirects=True)
    app.shipment_chain = None
    det2 = c.get(f"/receiver/shipments/{s2_id}")
    assert det2.status_code == 200
    assert b"OFFCHAIN_ONLY" in det2.data

    # 7. Tampered event & broken hash-chain detection on receiver tracking page
    with app.app_context():
        ship1 = db.session.get(Shipment, s1_id)
        ev1 = ship1.events[0]
        ev2 = ship1.events[1]
        ev1.description = "TAMPERED_BY_DB"
        ev2.previous_event_hash = "e" * 64
        ev2.event_hash = compute_shipment_event_hash(
            ev2.shipment_id,
            ev2.sequence_number,
            ev2.actor_id,
            ev2.event_type,
            ev2.description,
            ev2.timestamp,
            ev2.route_segment_id,
            ev2.previous_event_hash,
        )
        db.session.commit()

    _logout(c)
    r1_tok2 = _csrf(c, "/login")
    c.post("/login", data={"csrf_token": r1_tok2, "identifier": "receiver@academicsuccess.com", "password": "Receiver@12345"}, follow_redirects=True)
    det_tamp = c.get(f"/receiver/shipments/{s1_id}")
    assert b"TAMPERED" in det_tamp.data
    assert b"CHAIN_BROKEN" in det_tamp.data


def test_phase4c_e2e_multi_segment_lifecycle(client):
    from app.extensions import db
    from app.models import Hub, Shipment, TransporterAssignment, User
    from app.models.shipment import GENESIS_EVENT_HASH
    from app.services import auth_service
    from app.services.shipment_service import verify_shipment_history

    c, app = client
    with app.app_context():
        t1 = auth_service.create_user("e2e_t1", "e2e_t1@example.com", "TransPass123", role="transporter")
        t2_rej = auth_service.create_user("e2e_t2_rej", "e2e_t2r@example.com", "TransPass123", role="transporter")
        t2 = auth_service.create_user("e2e_t2", "e2e_t2@example.com", "TransPass123", role="transporter")
        recv = User.query.filter_by(role="receiver").first()
        other_recv = auth_service.create_user("e2e_other_recv", "e2e_or@example.com", "RecvPass123", role="receiver")
        hubs = Hub.query.order_by(Hub.id.asc()).all()
        t1_id, t2_rej_id, t2_id = t1.id, t2_rej.id, t2.id
        recv_id, other_recv_id = recv.id, other_recv.id
        h1_id, h2_id, h3_id = hubs[0].id, hubs[1].id, hubs[2].id

    # A. Sender creates a 2-segment shipment with 2 items
    s_tok = _csrf(c, "/login")
    c.post("/login", data={"csrf_token": s_tok, "identifier": "sender@academicsuccess.com", "password": "Sender@12345"}, follow_redirects=True)
    new_tok = _csrf(c, "/sender/shipments/new")
    c.post(
        "/sender/shipments/new",
        data={
            "csrf_token": new_tok,
            "receiver_id": str(recv_id),
            "source": "Mumbai",
            "destination": "Bengaluru",
            "product_name[]": ["Vaccine Batch A", "Cold Box"],
            "quantity[]": ["50", "10"],
            "declared_value[]": ["20000", "4000"],
            "source_hub_id[]": [str(h1_id), str(h2_id)],
            "destination_hub_id[]": [str(h2_id), str(h3_id)],
        },
        follow_redirects=True,
    )

    with app.app_context():
        ship = Shipment.query.order_by(Shipment.id.desc()).first()
        assert ship.status == "CREATED"
        assert len(ship.items) == 2
        assert [sg.sequence_number for sg in ship.segments] == [1, 2]
        assert ship.events[0].event_type == "ShipmentCreated"
        ship_id = ship.id
        seg1_id, seg2_id = ship.segments[0].id, ship.segments[1].id

    # B. Assign t1 to Seg 1 and t2_rej to Seg 2
    asg_tok = _csrf(c, f"/sender/shipments/{ship_id}")
    c.post(f"/sender/shipments/{ship_id}/assign", data={"csrf_token": asg_tok, "segment_id": str(seg1_id), "transporter_id": str(t1_id)}, follow_redirects=True)
    c.post(f"/sender/shipments/{ship_id}/assign", data={"csrf_token": asg_tok, "segment_id": str(seg2_id), "transporter_id": str(t2_rej_id)}, follow_redirects=True)
    _logout(c)

    with app.app_context():
        a1_id = TransporterAssignment.query.filter_by(route_segment_id=seg1_id, transporter_id=t1_id).first().id
        a2_rej_id = TransporterAssignment.query.filter_by(route_segment_id=seg2_id, transporter_id=t2_rej_id).first().id

    # C. t1 accepts Seg 1 -> shipment stays ASSIGNED because Seg 2 is still PENDING
    t1_tok = _csrf(c, "/login")
    c.post("/login", data={"csrf_token": t1_tok, "identifier": "e2e_t1", "password": "TransPass123"}, follow_redirects=True)
    t1_det_tok = _csrf(c, f"/transporter/assignments/{a1_id}")
    c.post(f"/transporter/assignments/{a1_id}/respond", data={"csrf_token": t1_det_tok, "decision": "accept"}, follow_redirects=True)
    with app.app_context():
        assert db.session.get(Shipment, ship_id).status == "ASSIGNED"

    # t1 cannot access a2_rej or update Seg 2
    assert c.get(f"/transporter/assignments/{a2_rej_id}").status_code == 403
    assert c.post(f"/transporter/segments/{seg2_id}/event", data={"csrf_token": t1_det_tok, "event_type": "PickupConfirmed"}).status_code == 403
    _logout(c)

    # D. t2_rej rejects Seg 2 -> Sender reassigns to t2 -> t2 accepts -> shipment becomes ACCEPTED
    tr_tok = _csrf(c, "/login")
    c.post("/login", data={"csrf_token": tr_tok, "identifier": "e2e_t2_rej", "password": "TransPass123"}, follow_redirects=True)
    tr_det_tok = _csrf(c, f"/transporter/assignments/{a2_rej_id}")
    c.post(f"/transporter/assignments/{a2_rej_id}/respond", data={"csrf_token": tr_det_tok, "decision": "reject", "reason": "Route unavailable"}, follow_redirects=True)
    _logout(c)

    s_tok2 = _csrf(c, "/login")
    c.post("/login", data={"csrf_token": s_tok2, "identifier": "sender@academicsuccess.com", "password": "Sender@12345"}, follow_redirects=True)
    asg_tok2 = _csrf(c, f"/sender/shipments/{ship_id}")
    c.post(f"/sender/shipments/{ship_id}/assign", data={"csrf_token": asg_tok2, "segment_id": str(seg2_id), "transporter_id": str(t2_id)}, follow_redirects=True)
    _logout(c)

    with app.app_context():
        seg2_asgs = TransporterAssignment.query.filter_by(route_segment_id=seg2_id).order_by(TransporterAssignment.id.asc()).all()
        assert [a.assignment_status for a in seg2_asgs] == ["REJECTED", "PENDING"]
        a2_id = seg2_asgs[1].id

    t2_tok = _csrf(c, "/login")
    c.post("/login", data={"csrf_token": t2_tok, "identifier": "e2e_t2", "password": "TransPass123"}, follow_redirects=True)
    t2_det_tok = _csrf(c, f"/transporter/assignments/{a2_id}")
    c.post(f"/transporter/assignments/{a2_id}/respond", data={"csrf_token": t2_det_tok, "decision": "accept"}, follow_redirects=True)
    with app.app_context():
        assert db.session.get(Shipment, ship_id).status == "ACCEPTED"

    # t2 cannot start Seg 2 before Seg 1 is COMPLETED
    early_seg2 = c.post(
        f"/transporter/segments/{seg2_id}/event",
        data={"csrf_token": t2_det_tok, "assignment_id": str(a2_id), "event_type": "PickupConfirmed"},
        follow_redirects=True,
    )
    assert b"Previous route segment must be completed" in early_seg2.data
    _logout(c)

    # E. t1 completes Seg 1 -> Seg 2 stays PENDING, shipment becomes IN_TRANSIT
    t1_tok2 = _csrf(c, "/login")
    c.post("/login", data={"csrf_token": t1_tok2, "identifier": "e2e_t1", "password": "TransPass123"}, follow_redirects=True)
    t1_det_tok2 = _csrf(c, f"/transporter/assignments/{a1_id}")
    for ev_name in ("PickupConfirmed", "InTransit", "ArrivedAtHub", "SegmentCompleted"):
        c.post(f"/transporter/segments/{seg1_id}/event", data={"csrf_token": t1_det_tok2, "assignment_id": str(a1_id), "event_type": ev_name}, follow_redirects=True)
    _logout(c)

    with app.app_context():
        ship = db.session.get(Shipment, ship_id)
        assert ship.segments[0].status == "COMPLETED"
        assert ship.segments[1].status == "PENDING"
        assert ship.status == "IN_TRANSIT"

    # F. Receiver cannot confirm delivery while Seg 2 is incomplete; other receiver gets 403
    r_tok = _csrf(c, "/login")
    c.post("/login", data={"csrf_token": r_tok, "identifier": "receiver@academicsuccess.com", "password": "Receiver@12345"}, follow_redirects=True)
    r_det_tok = _csrf(c, f"/receiver/shipments/{ship_id}")
    early_deliv = c.post(f"/receiver/shipments/{ship_id}/confirm", data={"csrf_token": r_det_tok}, follow_redirects=True)
    assert b"after all route segments are completed" in early_deliv.data
    _logout(c)

    or_tok = _csrf(c, "/login")
    c.post("/login", data={"csrf_token": or_tok, "identifier": "e2e_other_recv", "password": "RecvPass123"}, follow_redirects=True)
    assert c.get(f"/receiver/shipments/{ship_id}").status_code == 403
    _logout(c)

    # G. t2 completes Seg 2 -> Receiver funds invoice & confirms delivery -> DELIVERED + full hash chain intact
    t2_tok2 = _csrf(c, "/login")
    c.post("/login", data={"csrf_token": t2_tok2, "identifier": "e2e_t2", "password": "TransPass123"}, follow_redirects=True)
    t2_det_tok2 = _csrf(c, f"/transporter/assignments/{a2_id}")
    for ev_name in ("PickupConfirmed", "InTransit", "ArrivedAtHub", "SegmentCompleted"):
        c.post(f"/transporter/segments/{seg2_id}/event", data={"csrf_token": t2_det_tok2, "assignment_id": str(a2_id), "event_type": ev_name}, follow_redirects=True)
    _logout(c)

    with app.app_context():
        from app.services.wallet_service import admin_credit_wallet, configure_shipment_payments, fund_invoice_escrow
        adm = User.query.filter_by(role="admin").first()
        ship_obj = db.session.get(Shipment, ship_id)
        admin_credit_wallet(adm.id, recv_id, "24000.00", "E2E receiver topup", f"p4c-topup-{ship_id}")
        configure_shipment_payments(ship_id, ship_obj.sender_id, "24000.00", {seg1_id: "0.00", seg2_id: "0.00"})
        fund_invoice_escrow(ship_id, recv_id)

    r_tok2 = _csrf(c, "/login")
    c.post("/login", data={"csrf_token": r_tok2, "identifier": "receiver@academicsuccess.com", "password": "Receiver@12345"}, follow_redirects=True)
    r_det_tok2 = _csrf(c, f"/receiver/shipments/{ship_id}")
    ok_deliv = c.post(f"/receiver/shipments/{ship_id}/confirm", data={"csrf_token": r_det_tok2, "comments": "All intact"}, follow_redirects=True)
    assert b"Delivery confirmed for shipment" in ok_deliv.data

    # Duplicate confirmation prevented
    dup_deliv = c.post(f"/receiver/shipments/{ship_id}/confirm", data={"csrf_token": r_det_tok2}, follow_redirects=True)
    assert b"already been confirmed" in dup_deliv.data

    # Verify complete hash-chain integrity & offline blockchain status
    with app.app_context():
        ship = db.session.get(Shipment, ship_id)
        assert ship.status == "DELIVERED"
        evs = ship.events
        assert [e.sequence_number for e in evs] == list(range(1, len(evs) + 1))
        assert evs[0].previous_event_hash == GENESIS_EVENT_HASH
        for i in range(1, len(evs)):
            assert evs[i].previous_event_hash == evs[i - 1].event_hash
            assert evs[i].blockchain_status == "FAILED"
            assert evs[i].blockchain_tx_hash is None
        ver = verify_shipment_history(ship, registry=None)
        assert all(v["checks"]["db_hash_matches"] and v["checks"]["sequence_continuous"] and v["checks"]["previous_hash_continuous"] for v in ver.values())


def test_phase5b1_wallet_and_admin_funding(client):
    from decimal import Decimal
    from sqlalchemy.exc import IntegrityError
    from app.extensions import db
    from app.models import User, Wallet, WalletTransaction
    from app.services.wallet_service import (
        admin_credit_wallet,
        get_or_create_wallet,
        get_wallet_balance,
        list_wallet_transactions,
    )

    c, app = client
    with app.app_context():
        admin_u = User.query.filter_by(role="admin").first()
        sender_u = User.query.filter_by(username="demo_sender").first()
        recv_u = User.query.filter_by(username="demo_receiver").first()

        # 1. Wallet creation & default 0.00 balance
        w = get_or_create_wallet(sender_u.id)
        assert w.balance == Decimal("0.00")
        assert w.currency == "SIM_INR"
        assert get_wallet_balance(sender_u.id) == Decimal("0.00")

        # 2. One-wallet-per-user constraint
        db.session.add(Wallet(user_id=sender_u.id, balance=Decimal("10.00")))
        with pytest.raises(IntegrityError):
            db.session.commit()
        db.session.rollback()

        # 3. Negative balance blocked by DB CHECK constraint
        w = get_or_create_wallet(sender_u.id)
        w.balance = Decimal("-1.00")
        with pytest.raises(IntegrityError):
            db.session.commit()
        db.session.rollback()

        # 4. Admin credit success + transaction record
        txn = admin_credit_wallet(
            admin_id=admin_u.id,
            user_id=sender_u.id,
            amount="1500.50",
            description="Initial demo credit",
            idempotency_key="p5b1-credit-1",
        )
        assert txn.txn_type == "ADMIN_CREDIT"
        assert txn.amount == Decimal("1500.50")
        assert txn.balance_after == Decimal("1500.50")
        assert get_wallet_balance(sender_u.id) == Decimal("1500.50")
        assert len(list_wallet_transactions(sender_u.id)) == 1

        # 5. Duplicate idempotency key prevented
        with pytest.raises(ValueError, match="Duplicate idempotency key"):
            admin_credit_wallet(
                admin_id=admin_u.id,
                user_id=sender_u.id,
                amount="500.00",
                description="Retry",
                idempotency_key="p5b1-credit-1",
            )
        assert get_wallet_balance(sender_u.id) == Decimal("1500.50")

        # 6. Negative, zero, and invalid decimal inputs rejected
        for bad_amt in ("0", "0.00", "-100", "abc", 12.34, "NaN", ""):
            with pytest.raises(ValueError):
                admin_credit_wallet(admin_u.id, sender_u.id, bad_amt, "Bad", f"bad-{bad_amt}")

        # 7. Non-admin cannot credit wallets (service layer)
        with pytest.raises(PermissionError):
            admin_credit_wallet(recv_u.id, sender_u.id, "100.00", "Hack", "non-admin-1")

        # 8. Rollback when ledger insertion fails (balance must remain unchanged)
        orig_commit = db.session.commit
        def _fail_commit():
            raise RuntimeError("Simulated DB commit failure")
        db.session.commit = _fail_commit
        try:
            with pytest.raises(RuntimeError, match="Simulated DB commit failure"):
                admin_credit_wallet(admin_u.id, sender_u.id, "250.00", "Should rollback", "rollback-1")
        finally:
            db.session.commit = orig_commit
        assert get_wallet_balance(sender_u.id) == Decimal("1500.50")
        assert WalletTransaction.query.filter_by(idempotency_key="rollback-1").first() is None

        sender_id = sender_u.id

    # 9. Unauthorized wallet access & non-admin POST blocked via web routes
    s_tok = _csrf(c, "/login")
    c.post("/login", data={"csrf_token": s_tok, "identifier": "sender@academicsuccess.com", "password": "Sender@12345"}, follow_redirects=True)
    assert c.get("/admin/wallets").status_code == 302
    w_tok = _csrf(c, "/sender/dashboard")
    unauth_post = c.post(f"/admin/wallets/{sender_id}/credit", data={"csrf_token": w_tok, "amount": "500", "description": "Self credit"}, follow_redirects=False)
    assert unauth_post.status_code == 302
    _logout(c)

    # 10. Admin web UI (/admin/wallets + POST credit)
    a_tok = _csrf(c, "/login")
    c.post("/login", data={"csrf_token": a_tok, "identifier": "admin", "password": "Admin@12345"}, follow_redirects=True)
    page = c.get("/admin/wallets")
    assert page.status_code == 200
    assert b"SIMULATED PAYMENT" in page.data
    adm_tok = _csrf(c, "/admin/wallets")
    cr_res = c.post(
        f"/admin/wallets/{sender_id}/credit",
        data={"csrf_token": adm_tok, "amount": "250.00", "description": "Admin UI topup"},
        follow_redirects=True,
    )
    assert cr_res.status_code == 200
    assert b"Credited 250.00 SIM_INR" in cr_res.data
    with app.app_context():
        assert get_wallet_balance(sender_id) == Decimal("1750.50")


def test_phase5b2_simulated_payment_workflow(client):
    from decimal import Decimal
    from app.extensions import db
    from app.models import Hub, RouteSegment, Shipment, ShipmentEscrow, User, WalletTransaction
    from app.services import auth_service
    from app.services.shipment_service import (
        assign_transporter_to_segment,
        confirm_shipment_delivery,
        create_sender_shipment,
        respond_to_assignment,
        update_segment_milestone,
    )
    from app.services.wallet_service import (
        admin_credit_wallet,
        configure_shipment_payments,
        fund_invoice_escrow,
        fund_transport_escrow,
        get_wallet_balance,
        payout_segment_in_tx,
    )

    c, app = client
    with app.app_context():
        adm = User.query.filter_by(role="admin").first()
        sender = User.query.filter_by(username="demo_sender").first()
        other_sender = auth_service.create_user("p5b2_other_s", "p5b2_os@example.com", "Pass12345", role="sender")
        recv = User.query.filter_by(role="receiver").first()
        t_rej = auth_service.create_user("p5b2_trej", "p5b2_tr@example.com", "Pass12345", role="transporter")
        t1 = auth_service.create_user("p5b2_t1", "p5b2_t1@example.com", "Pass12345", role="transporter")
        t2 = auth_service.create_user("p5b2_t2", "p5b2_t2@example.com", "Pass12345", role="transporter")
        hubs = Hub.query.order_by(Hub.id.asc()).all()

        # Create 3-segment shipment (Seg1=500, Seg2=0 zero-fee, Seg3=700)
        ship = create_sender_shipment(
            sender_id=sender.id,
            receiver_id=recv.id,
            source="Mumbai",
            destination="Chennai",
            items=[{"product_name": "Turbine", "quantity": 1, "declared_value": 10000}],
            segments=[
                {"source_hub_id": hubs[0].id, "destination_hub_id": hubs[1].id},
                {"source_hub_id": hubs[1].id, "destination_hub_id": hubs[2].id},
                {"source_hub_id": hubs[2].id, "destination_hub_id": hubs[3].id},
            ],
        )
        s_id = ship.id
        seg1_id, seg2_id, seg3_id = [s.id for s in ship.segments]

        # 1. Another sender cannot configure payments (PermissionError)
        with pytest.raises(PermissionError):
            configure_shipment_payments(s_id, other_sender.id, "5000.00", {seg1_id: "500.00", seg2_id: "0.00", seg3_id: "700.00"})

        # 2. Sender configures invoice (5000) and segment fees (500 + 0 + 700 = 1200)
        esc = configure_shipment_payments(s_id, sender.id, "5000.00", {seg1_id: "500.00", seg2_id: "0.00", seg3_id: "700.00"})
        assert esc.invoice_amount == Decimal("5000.00")
        assert esc.transport_amount == Decimal("1200.00")

        # 3. Insufficient Sender balance rejected
        with pytest.raises(ValueError, match="Insufficient wallet balance"):
            fund_transport_escrow(s_id, sender.id)

        # Fund Sender & Receiver wallets via Admin
        admin_credit_wallet(adm.id, sender.id, "2000.00", "Sender transport fund", "p5b2-adm-s")
        admin_credit_wallet(adm.id, recv.id, "3000.00", "Partial receiver fund", "p5b2-adm-r1")

        # 4. Sender funds transport escrow; duplicate funding prevented / idempotent
        esc = fund_transport_escrow(s_id, sender.id)
        assert esc.transport_status == "LOCKED"
        assert get_wallet_balance(sender.id) == Decimal("800.00")
        # Idempotent replay does not double-debit
        fund_transport_escrow(s_id, sender.id, idempotency_key=f"transport-lock-{s_id}")
        assert get_wallet_balance(sender.id) == Decimal("800.00")
        # Different key when already LOCKED is rejected
        with pytest.raises(ValueError, match="already funded"):
            fund_transport_escrow(s_id, sender.id, idempotency_key="transport-lock-retry-2")

        # Cannot modify segment fees after transport escrow is LOCKED
        with pytest.raises(ValueError, match="Cannot modify segment transport fees"):
            configure_shipment_payments(s_id, sender.id, "5000.00", {seg1_id: "600.00", seg2_id: "0.00", seg3_id: "700.00"})

        # 5. Insufficient Receiver balance rejected
        with pytest.raises(ValueError, match="Insufficient wallet balance"):
            fund_invoice_escrow(s_id, recv.id)

        admin_credit_wallet(adm.id, recv.id, "3000.00", "Remaining receiver fund", "p5b2-adm-r2")
        esc = fund_invoice_escrow(s_id, recv.id)
        assert esc.invoice_status == "LOCKED"
        assert get_wallet_balance(recv.id) == Decimal("1000.00")
        with pytest.raises(ValueError, match="already funded"):
            fund_invoice_escrow(s_id, recv.id, idempotency_key="invoice-lock-retry-2")

        # 6. Assign t_rej to Seg 1 -> reject -> reassign to t1; assign t1 to Seg 2; t2 to Seg 3
        a_rej = assign_transporter_to_segment(s_id, sender.id, seg1_id, t_rej.id)
        respond_to_assignment(a_rej.id, t_rej.id, "reject", "Unavailable")
        a1 = assign_transporter_to_segment(s_id, sender.id, seg1_id, t1.id)
        a2 = assign_transporter_to_segment(s_id, sender.id, seg2_id, t1.id)
        a3 = assign_transporter_to_segment(s_id, sender.id, seg3_id, t2.id)
        respond_to_assignment(a1.id, t1.id, "accept")
        respond_to_assignment(a2.id, t1.id, "accept")
        respond_to_assignment(a3.id, t2.id, "accept")

        # Segment cannot be paid before completion
        with pytest.raises(ValueError, match="COMPLETED"):
            payout_segment_in_tx(db.session.get(RouteSegment, seg1_id), t1.id)
        db.session.rollback()
        assert db.session.get(RouteSegment, seg1_id).payment_status == "UNPAID"

        # 7. t1 completes Seg 1 -> only t1 gets 500.00 (t_rej gets 0), transport_status = PARTIAL
        update_segment_milestone(seg1_id, t1.id, "SegmentCompleted", "Seg 1 done")
        assert get_wallet_balance(t_rej.id) == Decimal("0.00")
        assert get_wallet_balance(t1.id) == Decimal("500.00")
        assert db.session.get(RouteSegment, seg1_id).payment_status == "PAID"
        assert db.session.get(ShipmentEscrow, s_id).transport_status == "PARTIAL"

        # Duplicate payout prevented
        with pytest.raises(ValueError, match="already been paid"):
            payout_segment_in_tx(db.session.get(RouteSegment, seg1_id), t1.id)
        db.session.rollback()

        # 8. t1 completes zero-fee Seg 2 -> no zero-value ledger txn created
        txn_count_before = WalletTransaction.query.count()
        update_segment_milestone(seg2_id, t1.id, "SegmentCompleted", "Zero-fee seg done")
        assert WalletTransaction.query.count() == txn_count_before
        assert db.session.get(RouteSegment, seg2_id).payment_status == "UNPAID"

        # 9. Delivery blocked until all segments completed
        with pytest.raises(ValueError, match="all route segments are completed"):
            confirm_shipment_delivery(s_id, recv.id, "Too early")

        # 10. t2 completes Seg 3 -> t2 gets 700.00, transport_status = SETTLED
        update_segment_milestone(seg3_id, t2.id, "SegmentCompleted", "Seg 3 done")
        assert get_wallet_balance(t2.id) == Decimal("700.00")
        assert db.session.get(ShipmentEscrow, s_id).transport_status == "SETTLED"

        # 11. Failed delivery transaction rolls back all financial & shipment changes
        orig_commit = db.session.commit
        def _boom():
            raise RuntimeError("Simulated delivery commit crash")
        db.session.commit = _boom
        try:
            with pytest.raises(RuntimeError, match="Simulated delivery commit crash"):
                confirm_shipment_delivery(s_id, recv.id, "Should rollback")
        finally:
            db.session.commit = orig_commit

        assert db.session.get(Shipment, s_id).status != "DELIVERED"
        assert db.session.get(ShipmentEscrow, s_id).invoice_status == "LOCKED"
        assert get_wallet_balance(sender.id) == Decimal("800.00")

        # 12. Successful delivery releases 5000.00 invoice escrow to Sender
        confirm_shipment_delivery(s_id, recv.id, "All good")
        assert db.session.get(Shipment, s_id).status == "DELIVERED"
        assert db.session.get(ShipmentEscrow, s_id).invoice_status == "RELEASED"
        assert get_wallet_balance(sender.id) == Decimal("5800.00")

        # 13. Duplicate delivery confirmation cannot release funds twice
        with pytest.raises(ValueError, match="already been confirmed"):
            confirm_shipment_delivery(s_id, recv.id, "Duplicate")
        assert get_wallet_balance(sender.id) == Decimal("5800.00")

        # 14. Delivery blocked when invoice escrow is not LOCKED (separate shipment)
        ship2 = create_sender_shipment(
            sender_id=sender.id,
            receiver_id=recv.id,
            source="Delhi",
            destination="Kolkata",
            items=[{"product_name": "Box", "quantity": 1}],
            segments=[{"source_hub_id": hubs[1].id, "destination_hub_id": hubs[4].id}],
        )
        asg2 = assign_transporter_to_segment(ship2.id, sender.id, ship2.segments[0].id, t1.id)
        respond_to_assignment(asg2.id, t1.id, "accept")
        update_segment_milestone(ship2.segments[0].id, t1.id, "SegmentCompleted", "Done")
        with pytest.raises(ValueError, match="must be LOCKED"):
            confirm_shipment_delivery(ship2.id, recv.id, "Unfunded invoice")


def test_phase4b1_sender_portal_and_auth(client):
    from app.models import Hub, Shipment, User
    from app.models.shipment import GENESIS_EVENT_HASH
    from app.services import auth_service

    c, app = client

    # 1. Transporter registration via /register
    reg_tok = _csrf(c, "/register")
    reg_res = c.post(
        "/register",
        data={
            "csrf_token": reg_tok,
            "username": "new_transporter",
            "email": "new_trans@example.com",
            "mobile": "+91 9876543210",
            "role": "transporter",
            "password": "TransPass123",
        },
        follow_redirects=False,
    )
    assert reg_res.status_code == 302
    with app.app_context():
        tu = User.query.filter_by(username="new_transporter").first()
        assert tu is not None and tu.role == "transporter"
        # Seeded Indian hubs exist and are idempotent (5 hubs)
        assert Hub.query.count() == 5

    # Transporter login redirects to /transporter/dashboard
    t_tok = _csrf(c, "/login")
    t_login = c.post(
        "/login",
        data={"csrf_token": t_tok, "identifier": "new_transporter", "password": "TransPass123"},
        follow_redirects=False,
    )
    assert t_login.status_code == 302
    assert "/transporter/dashboard" in t_login.headers["Location"]
    _logout(c)

    # 2. Legacy user & Admin dashboards remain functional
    u_tok = _csrf(c, "/login")
    u_login = c.post("/login", data={"csrf_token": u_tok, "identifier": "demo_user", "password": "Demo@12345"}, follow_redirects=False)
    assert "/user/dashboard" in u_login.headers["Location"]
    _logout(c)

    a_tok = _csrf(c, "/login")
    a_login = c.post("/login", data={"csrf_token": a_tok, "identifier": "admin", "password": "Admin@12345"}, follow_redirects=False)
    assert "/admin/dashboard" in a_login.headers["Location"]
    _logout(c)

    # 3. Sender login redirects to /sender/dashboard
    s_tok = _csrf(c, "/login")
    s_login = c.post(
        "/login",
        data={"csrf_token": s_tok, "identifier": "sender@academicsuccess.com", "password": "Sender@12345"},
        follow_redirects=False,
    )
    assert s_login.status_code == 302
    assert "/sender/dashboard" in s_login.headers["Location"]

    dash = c.get("/sender/dashboard")
    assert dash.status_code == 200
    assert b"Sender Portal Dashboard" in dash.data

    with app.app_context():
        recv = User.query.filter_by(role="receiver").first()
        non_recv = User.query.filter_by(username="demo_user").first()
        hubs = Hub.query.order_by(Hub.id.asc()).all()
        recv_id, non_recv_id = recv.id, non_recv.id
        h1_id, h2_id, h3_id = hubs[0].id, hubs[1].id, hubs[2].id

    # 4. Receiver validation rejects non-receiver user
    new_tok = _csrf(c, "/sender/shipments/new")
    bad_recv = c.post(
        "/sender/shipments/new",
        data={
            "csrf_token": new_tok,
            "receiver_id": str(non_recv_id),
            "source": "Mumbai",
            "destination": "Bengaluru",
            "product_name[]": ["Widget"],
            "quantity[]": ["5"],
            "declared_value[]": ["1000"],
            "source_hub_id[]": [str(h1_id)],
            "destination_hub_id[]": [str(h2_id)],
        },
        follow_redirects=True,
    )
    assert bad_recv.status_code == 200
    assert b"active receiver account" in bad_recv.data

    # 5. Create shipment with multiple items and multiple ordered segments
    ok_res = c.post(
        "/sender/shipments/new",
        data={
            "csrf_token": new_tok,
            "receiver_id": str(recv_id),
            "source": "Mumbai",
            "destination": "Bengaluru",
            "product_name[]": ["Pharma Box", "Thermal Pack"],
            "quantity[]": ["10", "20"],
            "declared_value[]": ["5000", ""],
            "source_hub_id[]": [str(h1_id), str(h2_id)],
            "destination_hub_id[]": [str(h2_id), str(h3_id)],
        },
        follow_redirects=True,
    )
    assert ok_res.status_code == 200
    assert b"Pharma Box" in ok_res.data
    assert b"Thermal Pack" in ok_res.data
    assert b"ShipmentCreated" in ok_res.data
    assert b"FAILED (Offline)" in ok_res.data

    # Create second shipment and verify unique tracking numbers + event hash chain
    ok_res2 = c.post(
        "/sender/shipments/new",
        data={
            "csrf_token": new_tok,
            "receiver_id": str(recv_id),
            "source": "Chennai",
            "destination": "Kolkata",
            "product_name[]": ["Electronics"],
            "quantity[]": ["3"],
            "declared_value[]": ["2500"],
            "source_hub_id[]": [str(h1_id)],
            "destination_hub_id[]": [str(h3_id)],
        },
        follow_redirects=True,
    )
    assert ok_res2.status_code == 200

    with app.app_context():
        ships = Shipment.query.order_by(Shipment.id.asc()).all()
        assert len(ships) == 2
        assert ships[0].tracking_number != ships[1].tracking_number
        assert len(ships[0].items) == 2
        assert [sg.sequence_number for sg in ships[0].segments] == [1, 2]
        ev = ships[0].events[0]
        assert ev.sequence_number == 1
        assert ev.previous_event_hash == GENESIS_EVENT_HASH
        assert len(ev.event_hash) == 64
        assert ev.blockchain_status == "FAILED"
        assert ev.blockchain_tx_hash is None
        ship1_id = ships[0].id

        # Create a second sender who must NOT access ship1_id
        auth_service.create_user("other_sender", "other_sender@example.com", "OtherPass123", role="sender")

    # 6. Sender can view own shipment
    assert c.get(f"/sender/shipments/{ship1_id}").status_code == 200

    # 7. Another sender gets 403
    _logout(c)
    o_tok = _csrf(c, "/login")
    c.post("/login", data={"csrf_token": o_tok, "identifier": "other_sender", "password": "OtherPass123"}, follow_redirects=True)
    assert c.get(f"/sender/shipments/{ship1_id}").status_code == 403


def test_phase4b2_transporter_portal(client):
    from app.extensions import db
    from app.models import Hub, Shipment, TransporterAssignment, User
    from app.models.shipment import GENESIS_EVENT_HASH
    from app.services import auth_service

    c, app = client
    with app.app_context():
        t1 = auth_service.create_user("trans_p4b2_1", "tp4b2_1@example.com", "TransPass123", role="transporter")
        t2 = auth_service.create_user("trans_p4b2_2", "tp4b2_2@example.com", "TransPass123", role="transporter")
        recv = User.query.filter_by(role="receiver").first()
        hubs = Hub.query.order_by(Hub.id.asc()).all()
        t1_id, t2_id, recv_id = t1.id, t2.id, recv.id
        h1_id, h2_id = hubs[0].id, hubs[1].id

    # Sender creates a shipment
    s_tok = _csrf(c, "/login")
    c.post("/login", data={"csrf_token": s_tok, "identifier": "sender@academicsuccess.com", "password": "Sender@12345"}, follow_redirects=True)
    new_tok = _csrf(c, "/sender/shipments/new")
    c.post(
        "/sender/shipments/new",
        data={
            "csrf_token": new_tok,
            "receiver_id": str(recv_id),
            "source": "Mumbai",
            "destination": "New Delhi",
            "product_name[]": ["Medical Kit"],
            "quantity[]": ["5"],
            "declared_value[]": ["2500"],
            "source_hub_id[]": [str(h1_id)],
            "destination_hub_id[]": [str(h2_id)],
        },
        follow_redirects=True,
    )

    with app.app_context():
        ship = Shipment.query.order_by(Shipment.id.desc()).first()
        ship_id = ship.id
        seg_id = ship.segments[0].id

    # Sender assigns Transporter 1 to Segment 1
    asg_tok = _csrf(c, f"/sender/shipments/{ship_id}")
    asg_res = c.post(
        f"/sender/shipments/{ship_id}/assign",
        data={"csrf_token": asg_tok, "segment_id": str(seg_id), "transporter_id": str(t1_id)},
        follow_redirects=True,
    )
    assert asg_res.status_code == 200
    assert b"Transporter assigned to segment." in asg_res.data
    _logout(c)

    with app.app_context():
        a1_id = TransporterAssignment.query.filter_by(route_segment_id=seg_id, transporter_id=t1_id).first().id

    # Transporter 1 logs in -> dashboard shows assignment
    t1_tok = _csrf(c, "/login")
    c.post("/login", data={"csrf_token": t1_tok, "identifier": "trans_p4b2_1", "password": "TransPass123"}, follow_redirects=True)
    dash1 = c.get("/transporter/dashboard")
    assert dash1.status_code == 200
    assert b"Transporter Portal Dashboard" in dash1.data
    assert b"PENDING" in dash1.data

    # Reject without reason fails validation; reject with reason preserves row
    det_tok = _csrf(c, f"/transporter/assignments/{a1_id}")
    bad_rej = c.post(
        f"/transporter/assignments/{a1_id}/respond",
        data={"csrf_token": det_tok, "decision": "reject", "reason": ""},
        follow_redirects=True,
    )
    assert b"rejection reason is required" in bad_rej.data

    ok_rej = c.post(
        f"/transporter/assignments/{a1_id}/respond",
        data={"csrf_token": det_tok, "decision": "reject", "reason": "Truck under maintenance"},
        follow_redirects=True,
    )
    assert b"Assignment marked as REJECTED." in ok_rej.data
    _logout(c)

    # Sender reassigns Segment 1 to Transporter 2 (preserving t1's REJECTED history)
    s_tok2 = _csrf(c, "/login")
    c.post("/login", data={"csrf_token": s_tok2, "identifier": "sender@academicsuccess.com", "password": "Sender@12345"}, follow_redirects=True)
    asg_tok2 = _csrf(c, f"/sender/shipments/{ship_id}")
    c.post(
        f"/sender/shipments/{ship_id}/assign",
        data={"csrf_token": asg_tok2, "segment_id": str(seg_id), "transporter_id": str(t2_id)},
        follow_redirects=True,
    )
    _logout(c)

    with app.app_context():
        all_asgs = TransporterAssignment.query.filter_by(route_segment_id=seg_id).order_by(TransporterAssignment.id.asc()).all()
        assert len(all_asgs) == 2
        assert all_asgs[0].assignment_status == "REJECTED"
        assert all_asgs[1].assignment_status == "PENDING"
        a2_id = all_asgs[1].id

    # Transporter 1 cannot view t2's assignment or update t2's segment (403)
    t1_tok2 = _csrf(c, "/login")
    c.post("/login", data={"csrf_token": t1_tok2, "identifier": "trans_p4b2_1", "password": "TransPass123"}, follow_redirects=True)
    assert c.get(f"/transporter/assignments/{a2_id}").status_code == 403
    t1_ev_tok = _csrf(c, "/transporter/dashboard")
    assert c.post(
        f"/transporter/segments/{seg_id}/event",
        data={"csrf_token": t1_ev_tok, "event_type": "PickupConfirmed"},
    ).status_code == 403
    _logout(c)

    # Transporter 2 logs in: cannot update milestone while PENDING
    t2_tok = _csrf(c, "/login")
    c.post("/login", data={"csrf_token": t2_tok, "identifier": "trans_p4b2_2", "password": "TransPass123"}, follow_redirects=True)
    t2_det_tok = _csrf(c, f"/transporter/assignments/{a2_id}")
    assert c.post(
        f"/transporter/segments/{seg_id}/event",
        data={"csrf_token": t2_det_tok, "assignment_id": str(a2_id), "event_type": "PickupConfirmed"},
    ).status_code == 403

    # Transporter 2 accepts and records milestones sequentially
    acc_res = c.post(
        f"/transporter/assignments/{a2_id}/respond",
        data={"csrf_token": t2_det_tok, "decision": "accept"},
        follow_redirects=True,
    )
    assert b"Assignment marked as ACCEPTED." in acc_res.data

    for ev_name in ("PickupConfirmed", "InTransit", "ArrivedAtHub"):
        m_res = c.post(
            f"/transporter/segments/{seg_id}/event",
            data={"csrf_token": t2_det_tok, "assignment_id": str(a2_id), "event_type": ev_name, "description": f"Note {ev_name}"},
            follow_redirects=True,
        )
        assert ev_name.encode() in m_res.data

    # Duplicate milestone is rejected
    dup_res = c.post(
        f"/transporter/segments/{seg_id}/event",
        data={"csrf_token": t2_det_tok, "assignment_id": str(a2_id), "event_type": "PickupConfirmed"},
        follow_redirects=True,
    )
    assert b"already been recorded" in dup_res.data

    # Complete segment; further updates blocked
    comp_res = c.post(
        f"/transporter/segments/{seg_id}/event",
        data={"csrf_token": t2_det_tok, "assignment_id": str(a2_id), "event_type": "SegmentCompleted"},
        follow_redirects=True,
    )
    assert b"SegmentCompleted" in comp_res.data
    after_comp = c.post(
        f"/transporter/segments/{seg_id}/event",
        data={"csrf_token": t2_det_tok, "assignment_id": str(a2_id), "event_type": "InTransit"},
        follow_redirects=True,
    )
    assert b"Completed segments cannot be updated again" in after_comp.data

    # Verify hash-chain continuity & honest offline blockchain status across all events
    with app.app_context():
        ship = db.session.get(Shipment, ship_id)
        evs = ship.events
        assert [e.sequence_number for e in evs] == list(range(1, len(evs) + 1))
        assert evs[0].previous_event_hash == GENESIS_EVENT_HASH
        for i in range(1, len(evs)):
            assert evs[i].previous_event_hash == evs[i - 1].event_hash
            assert evs[i].blockchain_status == "FAILED"
            assert evs[i].blockchain_tx_hash is None


def test_phase4b3_receiver_portal(client):
    from types import SimpleNamespace
    from app.extensions import db
    from app.models import Hub, Shipment, User
    from app.models.shipment import compute_shipment_event_hash
    from app.services import auth_service
    from app.services.shipment_service import (
        assign_transporter_to_segment,
        create_sender_shipment,
        respond_to_assignment,
        update_segment_milestone,
    )

    class MockChain:
        def __init__(self):
            self.events = {}
            self.block_no = 500

        def send_event_tx(self, shipment_id, sequence_number, event_hash):
            self.block_no += 1
            self.events[(shipment_id, sequence_number)] = event_hash
            return f"0x{self.block_no:064x}"

        def wait_for_receipt(self, tx_hex, timeout=120):
            return SimpleNamespace(status=1, blockNumber=self.block_no)

        def get_receipt_if_mined(self, tx_hex):
            return SimpleNamespace(status=1, blockNumber=self.block_no)

        def verify_event(self, shipment_id, sequence_number, expected_hash):
            return self.events.get((shipment_id, sequence_number)) == expected_hash

    c, app = client
    with app.app_context():
        sender = User.query.filter_by(username="demo_sender").first()
        r1 = User.query.filter_by(username="demo_receiver").first()
        r2 = auth_service.create_user("other_receiver", "other_recv@example.com", "RecvPass123", role="receiver")
        tr = auth_service.create_user("recv_test_trans", "rtrans@example.com", "TransPass123", role="transporter")
        hubs = Hub.query.order_by(Hub.id.asc()).all()

        # Shipment 1 for r1 (with mocked chain -> VALID)
        mock_chain = MockChain()
        app.shipment_chain = mock_chain
        s1 = create_sender_shipment(
            sender_id=sender.id,
            receiver_id=r1.id,
            source="Mumbai",
            destination="Bengaluru",
            items=[{"product_name": "MRI Coil", "quantity": 2, "declared_value": 15000}],
            segments=[{"source_hub_id": hubs[0].id, "destination_hub_id": hubs[2].id}],
            registry=mock_chain,
        )
        asg1 = assign_transporter_to_segment(s1.id, sender.id, s1.segments[0].id, tr.id, registry=mock_chain)
        respond_to_assignment(asg1.id, tr.id, "accept", registry=mock_chain)

        # Shipment 2 for r2 (to verify isolation)
        s2 = create_sender_shipment(
            sender_id=sender.id,
            receiver_id=r2.id,
            source="Chennai",
            destination="Kolkata",
            items=[{"product_name": "Server Rack", "quantity": 1, "declared_value": 9000}],
            segments=[{"source_hub_id": hubs[3].id, "destination_hub_id": hubs[4].id}],
            registry=None,
        )
        sender_id, r1_id = sender.id, r1.id
        s1_id, s2_id = s1.id, s2.id
        s1_seg_id, tr_id = s1.segments[0].id, tr.id
        s1_track, s2_track = s1.tracking_number, s2.tracking_number

    # 1. Receiver r1 logs in -> redirects to /receiver/dashboard & sees only s1
    # Quick sanity check on transporter demo login redirect
    dt_res = c.get("/demo-login/transporter", follow_redirects=False)
    assert dt_res.status_code == 302
    assert "/transporter/dashboard" in dt_res.headers["Location"]
    _logout(c)

    r_tok = _csrf(c, "/login")
    r_login = c.post(
        "/login",
        data={"csrf_token": r_tok, "identifier": "receiver@academicsuccess.com", "password": "Receiver@12345"},
        follow_redirects=False,
    )
    assert r_login.status_code == 302
    assert "/receiver/dashboard" in r_login.headers["Location"]

    dash = c.get("/receiver/dashboard")
    assert dash.status_code == 200
    assert s1_track.encode() in dash.data
    assert s2_track.encode() not in dash.data

    # 2. r1 cannot access r2's shipment (403)
    assert c.get(f"/receiver/shipments/{s2_id}").status_code == 403
    conf_tok = _csrf(c, f"/receiver/shipments/{s1_id}")
    assert c.post(f"/receiver/shipments/{s2_id}/confirm", data={"csrf_token": conf_tok}).status_code == 403

    # 3. Tracking detail shows items, segments, assignments, and VALID verification
    det = c.get(f"/receiver/shipments/{s1_id}")
    assert det.status_code == 200
    assert b"MRI Coil" in det.data
    assert b"VALID" in det.data

    # 4. Delivery confirmation blocked before all segments are COMPLETED
    early_conf = c.post(
        f"/receiver/shipments/{s1_id}/confirm",
        data={"csrf_token": conf_tok, "comments": "Early"},
        follow_redirects=True,
    )
    assert b"after all route segments are completed" in early_conf.data

    # Complete segment, then fund invoice escrow and confirm delivery -> DELIVERED + DeliveryConfirmed
    with app.app_context():
        update_segment_milestone(s1_seg_id, tr_id, "SegmentCompleted", "Arrived at Bengaluru", registry=app.shipment_chain)
        from app.services.wallet_service import admin_credit_wallet, configure_shipment_payments, fund_invoice_escrow
        adm = User.query.filter_by(role="admin").first()
        admin_credit_wallet(adm.id, r1_id, "15000.00", "Receiver topup", f"p4b3-topup-{s1_id}")
        configure_shipment_payments(s1_id, sender_id, "15000.00", {s1_seg_id: "0.00"})
        fund_invoice_escrow(s1_id, r1_id)

    ok_conf = c.post(
        f"/receiver/shipments/{s1_id}/confirm",
        data={"csrf_token": conf_tok, "comments": "Received intact"},
        follow_redirects=True,
    )
    assert ok_conf.status_code == 200
    assert b"Delivery confirmed for shipment" in ok_conf.data
    assert b"DeliveryConfirmed" in ok_conf.data

    # 5. Duplicate delivery confirmation blocked
    dup_conf = c.post(
        f"/receiver/shipments/{s1_id}/confirm",
        data={"csrf_token": conf_tok, "comments": "Again"},
        follow_redirects=True,
    )
    assert b"already been confirmed" in dup_conf.data

    # 6. Offline verification status (OFFCHAIN_ONLY) for s2 when logged in as r2
    _logout(c)
    r2_tok = _csrf(c, "/login")
    c.post("/login", data={"csrf_token": r2_tok, "identifier": "other_receiver", "password": "RecvPass123"}, follow_redirects=True)
    app.shipment_chain = None
    det2 = c.get(f"/receiver/shipments/{s2_id}")
    assert det2.status_code == 200
    assert b"OFFCHAIN_ONLY" in det2.data

    # 7. Tampered event & broken hash-chain detection on receiver tracking page
    with app.app_context():
        ship1 = db.session.get(Shipment, s1_id)
        ev1 = ship1.events[0]
        ev2 = ship1.events[1]
        ev1.description = "TAMPERED_BY_DB"
        ev2.previous_event_hash = "e" * 64
        ev2.event_hash = compute_shipment_event_hash(
            ev2.shipment_id,
            ev2.sequence_number,
            ev2.actor_id,
            ev2.event_type,
            ev2.description,
            ev2.timestamp,
            ev2.route_segment_id,
            ev2.previous_event_hash,
        )
        db.session.commit()

    _logout(c)
    r1_tok2 = _csrf(c, "/login")
    c.post("/login", data={"csrf_token": r1_tok2, "identifier": "receiver@academicsuccess.com", "password": "Receiver@12345"}, follow_redirects=True)
    det_tamp = c.get(f"/receiver/shipments/{s1_id}")
    assert b"TAMPERED" in det_tamp.data
    assert b"CHAIN_BROKEN" in det_tamp.data


def test_phase4c_e2e_multi_segment_lifecycle(client):
    from app.extensions import db
    from app.models import Hub, Shipment, TransporterAssignment, User
    from app.models.shipment import GENESIS_EVENT_HASH
    from app.services import auth_service
    from app.services.shipment_service import verify_shipment_history

    c, app = client
    with app.app_context():
        t1 = auth_service.create_user("e2e_t1", "e2e_t1@example.com", "TransPass123", role="transporter")
        t2_rej = auth_service.create_user("e2e_t2_rej", "e2e_t2r@example.com", "TransPass123", role="transporter")
        t2 = auth_service.create_user("e2e_t2", "e2e_t2@example.com", "TransPass123", role="transporter")
        recv = User.query.filter_by(role="receiver").first()
        other_recv = auth_service.create_user("e2e_other_recv", "e2e_or@example.com", "RecvPass123", role="receiver")
        hubs = Hub.query.order_by(Hub.id.asc()).all()
        t1_id, t2_rej_id, t2_id = t1.id, t2_rej.id, t2.id
        recv_id, other_recv_id = recv.id, other_recv.id
        h1_id, h2_id, h3_id = hubs[0].id, hubs[1].id, hubs[2].id

    # A. Sender creates a 2-segment shipment with 2 items
    s_tok = _csrf(c, "/login")
    c.post("/login", data={"csrf_token": s_tok, "identifier": "sender@academicsuccess.com", "password": "Sender@12345"}, follow_redirects=True)
    new_tok = _csrf(c, "/sender/shipments/new")
    c.post(
        "/sender/shipments/new",
        data={
            "csrf_token": new_tok,
            "receiver_id": str(recv_id),
            "source": "Mumbai",
            "destination": "Bengaluru",
            "product_name[]": ["Vaccine Batch A", "Cold Box"],
            "quantity[]": ["50", "10"],
            "declared_value[]": ["20000", "4000"],
            "source_hub_id[]": [str(h1_id), str(h2_id)],
            "destination_hub_id[]": [str(h2_id), str(h3_id)],
        },
        follow_redirects=True,
    )

    with app.app_context():
        ship = Shipment.query.order_by(Shipment.id.desc()).first()
        assert ship.status == "CREATED"
        assert len(ship.items) == 2
        assert [sg.sequence_number for sg in ship.segments] == [1, 2]
        assert ship.events[0].event_type == "ShipmentCreated"
        ship_id = ship.id
        seg1_id, seg2_id = ship.segments[0].id, ship.segments[1].id

    # B. Assign t1 to Seg 1 and t2_rej to Seg 2
    asg_tok = _csrf(c, f"/sender/shipments/{ship_id}")
    c.post(f"/sender/shipments/{ship_id}/assign", data={"csrf_token": asg_tok, "segment_id": str(seg1_id), "transporter_id": str(t1_id)}, follow_redirects=True)
    c.post(f"/sender/shipments/{ship_id}/assign", data={"csrf_token": asg_tok, "segment_id": str(seg2_id), "transporter_id": str(t2_rej_id)}, follow_redirects=True)
    _logout(c)

    with app.app_context():
        a1_id = TransporterAssignment.query.filter_by(route_segment_id=seg1_id, transporter_id=t1_id).first().id
        a2_rej_id = TransporterAssignment.query.filter_by(route_segment_id=seg2_id, transporter_id=t2_rej_id).first().id

    # C. t1 accepts Seg 1 -> shipment stays ASSIGNED because Seg 2 is still PENDING
    t1_tok = _csrf(c, "/login")
    c.post("/login", data={"csrf_token": t1_tok, "identifier": "e2e_t1", "password": "TransPass123"}, follow_redirects=True)
    t1_det_tok = _csrf(c, f"/transporter/assignments/{a1_id}")
    c.post(f"/transporter/assignments/{a1_id}/respond", data={"csrf_token": t1_det_tok, "decision": "accept"}, follow_redirects=True)
    with app.app_context():
        assert db.session.get(Shipment, ship_id).status == "ASSIGNED"

    # t1 cannot access a2_rej or update Seg 2
    assert c.get(f"/transporter/assignments/{a2_rej_id}").status_code == 403
    assert c.post(f"/transporter/segments/{seg2_id}/event", data={"csrf_token": t1_det_tok, "event_type": "PickupConfirmed"}).status_code == 403
    _logout(c)

    # D. t2_rej rejects Seg 2 -> Sender reassigns to t2 -> t2 accepts -> shipment becomes ACCEPTED
    tr_tok = _csrf(c, "/login")
    c.post("/login", data={"csrf_token": tr_tok, "identifier": "e2e_t2_rej", "password": "TransPass123"}, follow_redirects=True)
    tr_det_tok = _csrf(c, f"/transporter/assignments/{a2_rej_id}")
    c.post(f"/transporter/assignments/{a2_rej_id}/respond", data={"csrf_token": tr_det_tok, "decision": "reject", "reason": "Route unavailable"}, follow_redirects=True)
    _logout(c)

    s_tok2 = _csrf(c, "/login")
    c.post("/login", data={"csrf_token": s_tok2, "identifier": "sender@academicsuccess.com", "password": "Sender@12345"}, follow_redirects=True)
    asg_tok2 = _csrf(c, f"/sender/shipments/{ship_id}")
    c.post(f"/sender/shipments/{ship_id}/assign", data={"csrf_token": asg_tok2, "segment_id": str(seg2_id), "transporter_id": str(t2_id)}, follow_redirects=True)
    _logout(c)

    with app.app_context():
        seg2_asgs = TransporterAssignment.query.filter_by(route_segment_id=seg2_id).order_by(TransporterAssignment.id.asc()).all()
        assert [a.assignment_status for a in seg2_asgs] == ["REJECTED", "PENDING"]
        a2_id = seg2_asgs[1].id

    t2_tok = _csrf(c, "/login")
    c.post("/login", data={"csrf_token": t2_tok, "identifier": "e2e_t2", "password": "TransPass123"}, follow_redirects=True)
    t2_det_tok = _csrf(c, f"/transporter/assignments/{a2_id}")
    c.post(f"/transporter/assignments/{a2_id}/respond", data={"csrf_token": t2_det_tok, "decision": "accept"}, follow_redirects=True)
    with app.app_context():
        assert db.session.get(Shipment, ship_id).status == "ACCEPTED"

    # t2 cannot start Seg 2 before Seg 1 is COMPLETED
    early_seg2 = c.post(
        f"/transporter/segments/{seg2_id}/event",
        data={"csrf_token": t2_det_tok, "assignment_id": str(a2_id), "event_type": "PickupConfirmed"},
        follow_redirects=True,
    )
    assert b"Previous route segment must be completed" in early_seg2.data
    _logout(c)

    # E. t1 completes Seg 1 -> Seg 2 stays PENDING, shipment becomes IN_TRANSIT
    t1_tok2 = _csrf(c, "/login")
    c.post("/login", data={"csrf_token": t1_tok2, "identifier": "e2e_t1", "password": "TransPass123"}, follow_redirects=True)
    t1_det_tok2 = _csrf(c, f"/transporter/assignments/{a1_id}")
    for ev_name in ("PickupConfirmed", "InTransit", "ArrivedAtHub", "SegmentCompleted"):
        c.post(f"/transporter/segments/{seg1_id}/event", data={"csrf_token": t1_det_tok2, "assignment_id": str(a1_id), "event_type": ev_name}, follow_redirects=True)
    _logout(c)

    with app.app_context():
        ship = db.session.get(Shipment, ship_id)
        assert ship.segments[0].status == "COMPLETED"
        assert ship.segments[1].status == "PENDING"
        assert ship.status == "IN_TRANSIT"

    # F. Receiver cannot confirm delivery while Seg 2 is incomplete; other receiver gets 403
    r_tok = _csrf(c, "/login")
    c.post("/login", data={"csrf_token": r_tok, "identifier": "receiver@academicsuccess.com", "password": "Receiver@12345"}, follow_redirects=True)
    r_det_tok = _csrf(c, f"/receiver/shipments/{ship_id}")
    early_deliv = c.post(f"/receiver/shipments/{ship_id}/confirm", data={"csrf_token": r_det_tok}, follow_redirects=True)
    assert b"after all route segments are completed" in early_deliv.data
    _logout(c)

    or_tok = _csrf(c, "/login")
    c.post("/login", data={"csrf_token": or_tok, "identifier": "e2e_other_recv", "password": "RecvPass123"}, follow_redirects=True)
    assert c.get(f"/receiver/shipments/{ship_id}").status_code == 403
    _logout(c)

    # G. t2 completes Seg 2 -> Receiver funds invoice & confirms delivery -> DELIVERED + full hash chain intact
    t2_tok2 = _csrf(c, "/login")
    c.post("/login", data={"csrf_token": t2_tok2, "identifier": "e2e_t2", "password": "TransPass123"}, follow_redirects=True)
    t2_det_tok2 = _csrf(c, f"/transporter/assignments/{a2_id}")
    for ev_name in ("PickupConfirmed", "InTransit", "ArrivedAtHub", "SegmentCompleted"):
        c.post(f"/transporter/segments/{seg2_id}/event", data={"csrf_token": t2_det_tok2, "assignment_id": str(a2_id), "event_type": ev_name}, follow_redirects=True)
    _logout(c)

    with app.app_context():
        from app.services.wallet_service import admin_credit_wallet, configure_shipment_payments, fund_invoice_escrow
        adm = User.query.filter_by(role="admin").first()
        ship_obj = db.session.get(Shipment, ship_id)
        admin_credit_wallet(adm.id, recv_id, "24000.00", "E2E receiver topup", f"p4c-topup-{ship_id}")
        configure_shipment_payments(ship_id, ship_obj.sender_id, "24000.00", {seg1_id: "0.00", seg2_id: "0.00"})
        fund_invoice_escrow(ship_id, recv_id)

    r_tok2 = _csrf(c, "/login")
    c.post("/login", data={"csrf_token": r_tok2, "identifier": "receiver@academicsuccess.com", "password": "Receiver@12345"}, follow_redirects=True)
    r_det_tok2 = _csrf(c, f"/receiver/shipments/{ship_id}")
    ok_deliv = c.post(f"/receiver/shipments/{ship_id}/confirm", data={"csrf_token": r_det_tok2, "comments": "All intact"}, follow_redirects=True)
    assert b"Delivery confirmed for shipment" in ok_deliv.data

    # Duplicate confirmation prevented
    dup_deliv = c.post(f"/receiver/shipments/{ship_id}/confirm", data={"csrf_token": r_det_tok2}, follow_redirects=True)
    assert b"already been confirmed" in dup_deliv.data

    # Verify complete hash-chain integrity & offline blockchain status
    with app.app_context():
        ship = db.session.get(Shipment, ship_id)
        assert ship.status == "DELIVERED"
        evs = ship.events
        assert [e.sequence_number for e in evs] == list(range(1, len(evs) + 1))
        assert evs[0].previous_event_hash == GENESIS_EVENT_HASH
        for i in range(1, len(evs)):
            assert evs[i].previous_event_hash == evs[i - 1].event_hash
            assert evs[i].blockchain_status == "FAILED"
            assert evs[i].blockchain_tx_hash is None
        ver = verify_shipment_history(ship, registry=None)
        assert all(v["checks"]["db_hash_matches"] and v["checks"]["sequence_continuous"] and v["checks"]["previous_hash_continuous"] for v in ver.values())


def test_phase5b1_wallet_and_admin_funding(client):
    from decimal import Decimal
    from sqlalchemy.exc import IntegrityError
    from app.extensions import db
    from app.models import User, Wallet, WalletTransaction
    from app.services.wallet_service import (
        admin_credit_wallet,
        get_or_create_wallet,
        get_wallet_balance,
        list_wallet_transactions,
    )

    c, app = client
    with app.app_context():
        admin_u = User.query.filter_by(role="admin").first()
        sender_u = User.query.filter_by(username="demo_sender").first()
        recv_u = User.query.filter_by(username="demo_receiver").first()

        # 1. Wallet creation & default 0.00 balance
        w = get_or_create_wallet(sender_u.id)
        assert w.balance == Decimal("0.00")
        assert w.currency == "SIM_INR"
        assert get_wallet_balance(sender_u.id) == Decimal("0.00")

        # 2. One-wallet-per-user constraint
        db.session.add(Wallet(user_id=sender_u.id, balance=Decimal("10.00")))
        with pytest.raises(IntegrityError):
            db.session.commit()
        db.session.rollback()

        # 3. Negative balance blocked by DB CHECK constraint
        w = get_or_create_wallet(sender_u.id)
        w.balance = Decimal("-1.00")
        with pytest.raises(IntegrityError):
            db.session.commit()
        db.session.rollback()

        # 4. Admin credit success + transaction record
        txn = admin_credit_wallet(
            admin_id=admin_u.id,
            user_id=sender_u.id,
            amount="1500.50",
            description="Initial demo credit",
            idempotency_key="p5b1-credit-1",
        )
        assert txn.txn_type == "ADMIN_CREDIT"
        assert txn.amount == Decimal("1500.50")
        assert txn.balance_after == Decimal("1500.50")
        assert get_wallet_balance(sender_u.id) == Decimal("1500.50")
        assert len(list_wallet_transactions(sender_u.id)) == 1

        # 5. Duplicate idempotency key prevented
        with pytest.raises(ValueError, match="Duplicate idempotency key"):
            admin_credit_wallet(
                admin_id=admin_u.id,
                user_id=sender_u.id,
                amount="500.00",
                description="Retry",
                idempotency_key="p5b1-credit-1",
            )
        assert get_wallet_balance(sender_u.id) == Decimal("1500.50")

        # 6. Negative, zero, and invalid decimal inputs rejected
        for bad_amt in ("0", "0.00", "-100", "abc", 12.34, "NaN", ""):
            with pytest.raises(ValueError):
                admin_credit_wallet(admin_u.id, sender_u.id, bad_amt, "Bad", f"bad-{bad_amt}")

        # 7. Non-admin cannot credit wallets (service layer)
        with pytest.raises(PermissionError):
            admin_credit_wallet(recv_u.id, sender_u.id, "100.00", "Hack", "non-admin-1")

        # 8. Rollback when ledger insertion fails (balance must remain unchanged)
        orig_commit = db.session.commit
        def _fail_commit():
            raise RuntimeError("Simulated DB commit failure")
        db.session.commit = _fail_commit
        try:
            with pytest.raises(RuntimeError, match="Simulated DB commit failure"):
                admin_credit_wallet(admin_u.id, sender_u.id, "250.00", "Should rollback", "rollback-1")
        finally:
            db.session.commit = orig_commit
        assert get_wallet_balance(sender_u.id) == Decimal("1500.50")
        assert WalletTransaction.query.filter_by(idempotency_key="rollback-1").first() is None

        sender_id = sender_u.id

    # 9. Unauthorized wallet access & non-admin POST blocked via web routes
    s_tok = _csrf(c, "/login")
    c.post("/login", data={"csrf_token": s_tok, "identifier": "sender@academicsuccess.com", "password": "Sender@12345"}, follow_redirects=True)
    assert c.get("/admin/wallets").status_code == 302
    w_tok = _csrf(c, "/sender/dashboard")
    unauth_post = c.post(f"/admin/wallets/{sender_id}/credit", data={"csrf_token": w_tok, "amount": "500", "description": "Self credit"}, follow_redirects=False)
    assert unauth_post.status_code == 302
    _logout(c)

    # 10. Admin web UI (/admin/wallets + POST credit)
    a_tok = _csrf(c, "/login")
    c.post("/login", data={"csrf_token": a_tok, "identifier": "admin", "password": "Admin@12345"}, follow_redirects=True)
    page = c.get("/admin/wallets")
    assert page.status_code == 200
    assert b"SIMULATED PAYMENT" in page.data
    adm_tok = _csrf(c, "/admin/wallets")
    cr_res = c.post(
        f"/admin/wallets/{sender_id}/credit",
        data={"csrf_token": adm_tok, "amount": "250.00", "description": "Admin UI topup"},
        follow_redirects=True,
    )
    assert cr_res.status_code == 200
    assert b"Credited 250.00 SIM_INR" in cr_res.data
    with app.app_context():
        assert get_wallet_balance(sender_id) == Decimal("1750.50")


def test_phase5b2_simulated_payment_workflow(client):
    from decimal import Decimal
    from app.extensions import db
    from app.models import Hub, RouteSegment, Shipment, ShipmentEscrow, User, WalletTransaction
    from app.services import auth_service
    from app.services.shipment_service import (
        assign_transporter_to_segment,
        confirm_shipment_delivery,
        create_sender_shipment,
        respond_to_assignment,
        update_segment_milestone,
    )
    from app.services.wallet_service import (
        admin_credit_wallet,
        configure_shipment_payments,
        fund_invoice_escrow,
        fund_transport_escrow,
        get_wallet_balance,
        payout_segment_in_tx,
    )

    c, app = client
    with app.app_context():
        adm = User.query.filter_by(role="admin").first()
        sender = User.query.filter_by(username="demo_sender").first()
        other_sender = auth_service.create_user("p5b2_other_s", "p5b2_os@example.com", "Pass12345", role="sender")
        recv = User.query.filter_by(role="receiver").first()
        t_rej = auth_service.create_user("p5b2_trej", "p5b2_tr@example.com", "Pass12345", role="transporter")
        t1 = auth_service.create_user("p5b2_t1", "p5b2_t1@example.com", "Pass12345", role="transporter")
        t2 = auth_service.create_user("p5b2_t2", "p5b2_t2@example.com", "Pass12345", role="transporter")
        hubs = Hub.query.order_by(Hub.id.asc()).all()

        # Create 3-segment shipment (Seg1=500, Seg2=0 zero-fee, Seg3=700)
        ship = create_sender_shipment(
            sender_id=sender.id,
            receiver_id=recv.id,
            source="Mumbai",
            destination="Chennai",
            items=[{"product_name": "Turbine", "quantity": 1, "declared_value": 10000}],
            segments=[
                {"source_hub_id": hubs[0].id, "destination_hub_id": hubs[1].id},
                {"source_hub_id": hubs[1].id, "destination_hub_id": hubs[2].id},
                {"source_hub_id": hubs[2].id, "destination_hub_id": hubs[3].id},
            ],
        )
        s_id = ship.id
        seg1_id, seg2_id, seg3_id = [s.id for s in ship.segments]

        # 1. Another sender cannot configure payments (PermissionError)
        with pytest.raises(PermissionError):
            configure_shipment_payments(s_id, other_sender.id, "5000.00", {seg1_id: "500.00", seg2_id: "0.00", seg3_id: "700.00"})

        # 2. Sender configures invoice (5000) and segment fees (500 + 0 + 700 = 1200)
        esc = configure_shipment_payments(s_id, sender.id, "5000.00", {seg1_id: "500.00", seg2_id: "0.00", seg3_id: "700.00"})
        assert esc.invoice_amount == Decimal("5000.00")
        assert esc.transport_amount == Decimal("1200.00")

        # 3. Insufficient Sender balance rejected
        with pytest.raises(ValueError, match="Insufficient wallet balance"):
            fund_transport_escrow(s_id, sender.id)

        # Fund Sender & Receiver wallets via Admin
        admin_credit_wallet(adm.id, sender.id, "2000.00", "Sender transport fund", "p5b2-adm-s")
        admin_credit_wallet(adm.id, recv.id, "3000.00", "Partial receiver fund", "p5b2-adm-r1")

        # 4. Sender funds transport escrow; duplicate funding prevented / idempotent
        esc = fund_transport_escrow(s_id, sender.id)
        assert esc.transport_status == "LOCKED"
        assert get_wallet_balance(sender.id) == Decimal("800.00")
        # Idempotent replay does not double-debit
        fund_transport_escrow(s_id, sender.id, idempotency_key=f"transport-lock-{s_id}")
        assert get_wallet_balance(sender.id) == Decimal("800.00")
        # Different key when already LOCKED is rejected
        with pytest.raises(ValueError, match="already funded"):
            fund_transport_escrow(s_id, sender.id, idempotency_key="transport-lock-retry-2")

        # Cannot modify segment fees after transport escrow is LOCKED
        with pytest.raises(ValueError, match="Cannot modify segment transport fees"):
            configure_shipment_payments(s_id, sender.id, "5000.00", {seg1_id: "600.00", seg2_id: "0.00", seg3_id: "700.00"})

        # 5. Insufficient Receiver balance rejected
        with pytest.raises(ValueError, match="Insufficient wallet balance"):
            fund_invoice_escrow(s_id, recv.id)

        admin_credit_wallet(adm.id, recv.id, "3000.00", "Remaining receiver fund", "p5b2-adm-r2")
        esc = fund_invoice_escrow(s_id, recv.id)
        assert esc.invoice_status == "LOCKED"
        assert get_wallet_balance(recv.id) == Decimal("1000.00")
        with pytest.raises(ValueError, match="already funded"):
            fund_invoice_escrow(s_id, recv.id, idempotency_key="invoice-lock-retry-2")

        # 6. Assign t_rej to Seg 1 -> reject -> reassign to t1; assign t1 to Seg 2; t2 to Seg 3
        a_rej = assign_transporter_to_segment(s_id, sender.id, seg1_id, t_rej.id)
        respond_to_assignment(a_rej.id, t_rej.id, "reject", "Unavailable")
        a1 = assign_transporter_to_segment(s_id, sender.id, seg1_id, t1.id)
        a2 = assign_transporter_to_segment(s_id, sender.id, seg2_id, t1.id)
        a3 = assign_transporter_to_segment(s_id, sender.id, seg3_id, t2.id)
        respond_to_assignment(a1.id, t1.id, "accept")
        respond_to_assignment(a2.id, t1.id, "accept")
        respond_to_assignment(a3.id, t2.id, "accept")

        # Segment cannot be paid before completion
        with pytest.raises(ValueError, match="COMPLETED"):
            payout_segment_in_tx(db.session.get(RouteSegment, seg1_id), t1.id)
        db.session.rollback()
        assert db.session.get(RouteSegment, seg1_id).payment_status == "UNPAID"

        # 7. t1 completes Seg 1 -> only t1 gets 500.00 (t_rej gets 0), transport_status = PARTIAL
        update_segment_milestone(seg1_id, t1.id, "SegmentCompleted", "Seg 1 done")
        assert get_wallet_balance(t_rej.id) == Decimal("0.00")
        assert get_wallet_balance(t1.id) == Decimal("500.00")
        assert db.session.get(RouteSegment, seg1_id).payment_status == "PAID"
        assert db.session.get(ShipmentEscrow, s_id).transport_status == "PARTIAL"

        # Duplicate payout prevented
        with pytest.raises(ValueError, match="already been paid"):
            payout_segment_in_tx(db.session.get(RouteSegment, seg1_id), t1.id)
        db.session.rollback()

        # 8. t1 completes zero-fee Seg 2 -> no zero-value ledger txn created
        txn_count_before = WalletTransaction.query.count()
        update_segment_milestone(seg2_id, t1.id, "SegmentCompleted", "Zero-fee seg done")
        assert WalletTransaction.query.count() == txn_count_before
        assert db.session.get(RouteSegment, seg2_id).payment_status == "UNPAID"

        # 9. Delivery blocked until all segments completed
        with pytest.raises(ValueError, match="all route segments are completed"):
            confirm_shipment_delivery(s_id, recv.id, "Too early")

        # 10. t2 completes Seg 3 -> t2 gets 700.00, transport_status = SETTLED
        update_segment_milestone(seg3_id, t2.id, "SegmentCompleted", "Seg 3 done")
        assert get_wallet_balance(t2.id) == Decimal("700.00")
        assert db.session.get(ShipmentEscrow, s_id).transport_status == "SETTLED"

        # 11. Failed delivery transaction rolls back all financial & shipment changes
        orig_commit = db.session.commit
        def _boom():
            raise RuntimeError("Simulated delivery commit crash")
        db.session.commit = _boom
        try:
            with pytest.raises(RuntimeError, match="Simulated delivery commit crash"):
                confirm_shipment_delivery(s_id, recv.id, "Should rollback")
        finally:
            db.session.commit = orig_commit

        assert db.session.get(Shipment, s_id).status != "DELIVERED"
        assert db.session.get(ShipmentEscrow, s_id).invoice_status == "LOCKED"
        assert get_wallet_balance(sender.id) == Decimal("800.00")

        # 12. Successful delivery releases 5000.00 invoice escrow to Sender
        confirm_shipment_delivery(s_id, recv.id, "All good")
        assert db.session.get(Shipment, s_id).status == "DELIVERED"
        assert db.session.get(ShipmentEscrow, s_id).invoice_status == "RELEASED"
        assert get_wallet_balance(sender.id) == Decimal("5800.00")

        # 13. Duplicate delivery confirmation cannot release funds twice
        with pytest.raises(ValueError, match="already been confirmed"):
            confirm_shipment_delivery(s_id, recv.id, "Duplicate")
        assert get_wallet_balance(sender.id) == Decimal("5800.00")

        # 14. Delivery blocked when invoice escrow is not LOCKED (separate shipment)
        ship2 = create_sender_shipment(
            sender_id=sender.id,
            receiver_id=recv.id,
            source="Delhi",
            destination="Kolkata",
            items=[{"product_name": "Box", "quantity": 1}],
            segments=[{"source_hub_id": hubs[1].id, "destination_hub_id": hubs[4].id}],
        )
        asg2 = assign_transporter_to_segment(ship2.id, sender.id, ship2.segments[0].id, t1.id)
        respond_to_assignment(asg2.id, t1.id, "accept")
        update_segment_milestone(ship2.segments[0].id, t1.id, "SegmentCompleted", "Done")
        with pytest.raises(ValueError, match="must be LOCKED"):
            confirm_shipment_delivery(ship2.id, recv.id, "Unfunded invoice")
