import uuid
import joblib
import pandas as pd
from ..extensions import db
from ..models.model import ModelVersion
from ..models.prediction import Prediction


CURRENCY_TO_USD_RATES = {
    "USD": 1.0,
    "INR": 1.0 / 83.5,
    "EUR": 1.08,
}


def convert_to_usd(amount: float, currency: str = "USD") -> float:
    """Convert cargo value from USD, INR, or EUR/Euro into USD."""
    code = (currency or "USD").strip().upper()
    if code == "EURO":
        code = "EUR"
    if code not in CURRENCY_TO_USD_RATES:
        raise ValueError(f"Unsupported currency: {currency}")
    return round(float(amount) * CURRENCY_TO_USD_RATES[code], 2)


_EURASIA_REGIONS = {"Asia-Pacific", "Europe", "Middle East"}
_AMERICAS_REGIONS = {"North America", "Latin America"}
_OVERLAND_MODES = {"Road", "Rail"}

_MODE_SPEED_KM_PER_DAY = {
    "Sea Freight": 750.0,
    "Air Freight": 12000.0,
    "Road": 650.0,
    "Rail": 900.0,
    "Multimodal": 1100.0,
}

REGION_DISTANCE_KM = {
    frozenset({"Asia-Pacific", "Europe"}): 9500.0,
    frozenset({"Asia-Pacific", "North America"}): 10500.0,
    frozenset({"Asia-Pacific", "Latin America"}): 16500.0,
    frozenset({"Asia-Pacific", "Middle East"}): 6200.0,
    frozenset({"Europe", "North America"}): 6800.0,
    frozenset({"Europe", "Latin America"}): 9600.0,
    frozenset({"Europe", "Middle East"}): 4200.0,
    frozenset({"North America", "Latin America"}): 4800.0,
    frozenset({"North America", "Middle East"}): 11000.0,
    frozenset({"Latin America", "Middle East"}): 12200.0,
}


def resolve_distance_km(origin_region: str, destination_region: str, distance_km=None) -> float:
    """Return user-provided distance_km if given, else the default fixed distance between regions."""
    if distance_km is not None and str(distance_km).strip() != "":
        return float(distance_km)
    if origin_region and destination_region and origin_region == destination_region:
        return 1500.0
    return REGION_DISTANCE_KM.get(frozenset({origin_region, destination_region}), 5000.0)


def calibrate_prediction(probs, classes: list[str], input_dict: dict) -> tuple[str, float]:
    """Calibrate raw model probabilities using temperature scaling and domain feasibility."""
    import numpy as np

    p = np.asarray(probs, dtype=float)
    p = np.clip(p, 1e-4, 1.0)
    # Temperature scaling (T > 1) reduces raw model overconfidence (e.g. 99% -> ~88%)
    temperature = 1.65
    p = np.power(p, 1.0 / temperature)
    p = p / p.sum()

    distance_km = float(input_dict.get("distance_km") or 0.0)
    lead_days = float(input_dict.get("lead_time_days") or 1.0)
    customs_hrs = float(input_dict.get("customs_clearance_hours") or 0.0)
    weather_risk = float(input_dict.get("weather_risk_index") or 0.0)
    port_congestion = float(input_dict.get("port_congestion_index") or 0.0)
    mode = input_dict.get("transport_mode", "Sea Freight")

    speed = _MODE_SPEED_KM_PER_DAY.get(mode, 900.0)
    min_required_days = (distance_km / speed) + (customs_hrs / 24.0)

    # Blend in operational uncertainty from weather, port congestion, and tight lead time
    op_risk = min(1.0, max(0.0, (weather_risk + port_congestion) / 20.0))
    uncertainty = 0.08 + 0.14 * op_risk
    p = (1.0 - uncertainty) * p + uncertainty * (np.ones_like(p) / len(p))

    idx_ontime = classes.index("On-Time") if "On-Time" in classes else None
    idx_delayed = classes.index("Delayed") if "Delayed" in classes else None
    idx_critical = classes.index("Critical Risk") if "Critical Risk" in classes else None

    # If lead_time_days is shorter than physically required transit + customs time,
    # shift probability mass from On-Time toward Delayed / Critical Risk.
    if min_required_days > 0 and lead_days < min_required_days and idx_ontime is not None:
        deficit = min(1.0, (min_required_days - lead_days) / min_required_days)
        shift = p[idx_ontime] * (0.45 + 0.45 * deficit)
        p[idx_ontime] -= shift
        if idx_critical is not None and idx_delayed is not None:
            crit_share = 0.35 + 0.35 * deficit
            p[idx_critical] += shift * crit_share
            p[idx_delayed] += shift * (1.0 - crit_share)
        elif idx_delayed is not None:
            p[idx_delayed] += shift

    p = p / p.sum()
    best_idx = int(np.argmax(p))
    label = str(classes[best_idx]) if best_idx < len(classes) else str(best_idx)
    return label, round(float(p[best_idx]), 4)


def validate_route_transport(origin_region: str, destination_region: str, transport_mode: str) -> None:
    """Ensure the selected transport mode is geographically feasible between origin and destination."""
    if not origin_region or not destination_region or not transport_mode:
        return
    if origin_region == destination_region:
        return
    if transport_mode in _OVERLAND_MODES:
        same_landmass = (
            (origin_region in _EURASIA_REGIONS and destination_region in _EURASIA_REGIONS)
            or (origin_region in _AMERICAS_REGIONS and destination_region in _AMERICAS_REGIONS)
        )
        if not same_landmass:
            raise ValueError(
                f"{transport_mode} transport is not possible between {origin_region} and {destination_region}. "
                "Please select Sea Freight, Air Freight, or Multimodal."
            )


def _load(model_id: int):
    mv = ModelVersion.query.get_or_404(model_id)
    if mv.status not in ("active", "deployed", "trained"):
        raise ValueError("Model not active")
    return mv, joblib.load(mv.artifact_path), joblib.load(mv.pipeline_path)


def _decode_pred(mv: ModelVersion, pred_val):
    if mv.params_json and "label_classes" in mv.params_json:
        classes = mv.params_json["label_classes"]
        try:
            idx = int(pred_val)
            if 0 <= idx < len(classes):
                return str(classes[idx])
        except (ValueError, TypeError):
            pass
    return str(pred_val)


def predict_single(model_id: int, input_dict: dict, user_id: int):
    payload = dict(input_dict)
    validate_route_transport(
        payload.get("origin_region"),
        payload.get("destination_region"),
        payload.get("transport_mode"),
    )
    payload["distance_km"] = resolve_distance_km(
        payload.get("origin_region"),
        payload.get("destination_region"),
        payload.get("distance_km"),
    )
    mv, model, pipe = _load(model_id)
    if "cargo_value_currency" in payload:
        currency = payload.pop("cargo_value_currency")
        if "cargo_value_usd" in payload:
            payload["cargo_value_usd"] = convert_to_usd(payload["cargo_value_usd"], currency)
    X = pd.DataFrame([payload])
    X_t = pipe.transform(X)
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_t)[0]
        classes = (
            [str(c) for c in mv.params_json["label_classes"]]
            if mv.params_json and "label_classes" in mv.params_json
            else [str(i) for i in range(len(probs))]
        )
        label, conf = calibrate_prediction(probs, classes, payload)
    else:
        pred = model.predict(X_t)[0]
        conf = None
        label = _decode_pred(mv, pred)

    rec = Prediction(
        user_id=user_id,
        model_version_id=mv.id,
        input_json=payload,
        predicted_class=label,
        confidence=conf,
        status="success",
        is_demo=False,
    )
    db.session.add(rec)
    db.session.commit()
    return rec


def predict_bulk(model_id: int, df: pd.DataFrame, user_id: int):
    mv, model, pipe = _load(model_id)
    drop_cols = [c for c in ("delay_risk", "shipment_id") if c in df.columns]
    X = df.drop(columns=drop_cols) if drop_cols else df
    X_t = pipe.transform(X)
    preds = model.predict(X_t)
    probs = model.predict_proba(X_t) if hasattr(model, "predict_proba") else None
    batch = uuid.uuid4().hex
    for i, p in enumerate(preds):
        db.session.add(
            Prediction(
                user_id=user_id,
                model_version_id=mv.id,
                input_json=X.iloc[i].to_dict(),
                predicted_class=_decode_pred(mv, p),
                confidence=float(max(probs[i])) if probs is not None else None,
                batch_id=batch,
                is_demo=False,
            )
        )
    db.session.commit()
    return batch
