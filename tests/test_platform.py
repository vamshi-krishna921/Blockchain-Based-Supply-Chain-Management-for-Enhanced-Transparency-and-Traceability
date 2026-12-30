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

    # Transporter login redirects safely to /user/dashboard fallback
    t_tok = _csrf(c, "/login")
    t_login = c.post(
        "/login",
        data={"csrf_token": t_tok, "identifier": "new_transporter", "password": "TransPass123"},
        follow_redirects=False,
    )
    assert t_login.status_code == 302
    assert "/user/dashboard" in t_login.headers["Location"]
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

    # Transporter login redirects safely to /user/dashboard fallback
    t_tok = _csrf(c, "/login")
    t_login = c.post(
        "/login",
        data={"csrf_token": t_tok, "identifier": "new_transporter", "password": "TransPass123"},
        follow_redirects=False,
    )
    assert t_login.status_code == 302
    assert "/user/dashboard" in t_login.headers["Location"]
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

    # Transporter login redirects safely to /user/dashboard fallback
    t_tok = _csrf(c, "/login")
    t_login = c.post(
        "/login",
        data={"csrf_token": t_tok, "identifier": "new_transporter", "password": "TransPass123"},
        follow_redirects=False,
    )
    assert t_login.status_code == 302
    assert "/user/dashboard" in t_login.headers["Location"]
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
