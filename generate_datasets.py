"""
Reusable Dataset Generation & Validation Script
Project: Unified Blockchain Supply Chain + ML Prediction Platform
Domain: Logistics & Supply Chain Management (SCM)
"""

import json
import os
from datetime import datetime, timezone
import numpy as np
import pandas as pd


REGIONS = ["North America", "Europe", "Asia-Pacific", "Latin America", "Middle East"]
MODES = ["Sea Freight", "Air Freight", "Road", "Rail", "Multimodal"]
TIERS = ["Tier 1", "Tier 2", "Tier 3"]
YES_NO = ["Yes", "No"]


def _generate_scm_records(
    n_records: int,
    seed: int,
    prefix: str,
    mode_probs: list[float],
    region_probs: list[float],
    blockchain_prob: float,
    temp_ctrl_prob: float,
    congestion_alpha: float,
    congestion_beta: float,
    customs_scale: float,
) -> pd.DataFrame:
    """Generate realistic synthetic SCM logistics records with natural noise and no leakage."""
    rng = np.random.default_rng(seed)

    shipment_ids = [f"{prefix}-{100000 + i}" for i in range(n_records)]
    origin_region = rng.choice(REGIONS, size=n_records, p=region_probs)
    destination_region = rng.choice(REGIONS, size=n_records, p=region_probs)
    transport_mode = rng.choice(MODES, size=n_records, p=mode_probs)
    carrier_tier = rng.choice(TIERS, size=n_records, p=[0.45, 0.35, 0.20])
    blockchain_verified = rng.choice(YES_NO, size=n_records, p=[blockchain_prob, 1.0 - blockchain_prob])
    smart_contract_sla = rng.choice(YES_NO, size=n_records, p=[blockchain_prob * 0.85, 1.0 - blockchain_prob * 0.85])
    temperature_controlled = rng.choice(YES_NO, size=n_records, p=[temp_ctrl_prob, 1.0 - temp_ctrl_prob])

    # Distance depends on whether origin == destination and transport mode
    cross_region = (origin_region != destination_region).astype(float)
    base_dist = np.where(cross_region > 0, rng.uniform(1800, 14500, n_records), rng.uniform(80, 2200, n_records))
    distance_km = np.round(np.clip(base_dist, 50, 15000), 2)

    # Cargo weight & value
    cargo_weight_kg = np.round(np.clip(rng.lognormal(mean=6.5, sigma=1.1, size=n_records), 10, 25000), 2)
    cargo_value_usd = np.round(
        np.clip(cargo_weight_kg * rng.uniform(8, 65, n_records) + rng.normal(2500, 1500, n_records), 500, 500000),
        2,
    )

    # Operational risk indices
    weather_risk_index = np.round(np.clip(rng.beta(2.2, 4.0, n_records) * 10.0, 0.0, 10.0), 2)
    port_congestion_index = np.round(np.clip(rng.beta(congestion_alpha, congestion_beta, n_records) * 10.0, 0.0, 10.0), 2)

    # Customs clearance hours reduced when blockchain verified
    bc_factor = np.where(blockchain_verified == "Yes", 0.65, 1.15)
    customs_raw = rng.gamma(shape=2.4, scale=customs_scale, size=n_records) * bc_factor * (0.4 + 0.6 * cross_region)
    customs_clearance_hours = np.round(np.clip(customs_raw, 0.5, 120.0), 2)

    # Lead time days
    mode_speed_factor = np.select(
        [transport_mode == "Air Freight", transport_mode == "Road", transport_mode == "Rail", transport_mode == "Multimodal"],
        [0.0008, 0.0025, 0.0028, 0.0032],
        default=0.0038,  # Sea Freight
    )
    lead_time_days = np.clip(
        np.round(distance_km * mode_speed_factor + customs_clearance_hours / 24.0 + rng.normal(2.5, 1.8, n_records)).astype(int),
        1,
        60,
    )

    # Compute latent risk score (non-linear + realistic noise so predictions are meaningful, not trivial)
    tier_penalty = np.select([carrier_tier == "Tier 1", carrier_tier == "Tier 2"], [0.0, 0.65], default=1.45)
    bc_bonus = np.where(blockchain_verified == "Yes", -0.95, 0.55)
    sla_bonus = np.where(smart_contract_sla == "Yes", -0.45, 0.25)
    temp_penalty = np.where(temperature_controlled == "Yes", 0.35, 0.0)

    risk_score = (
        0.28 * port_congestion_index
        + 0.24 * weather_risk_index
        + 0.032 * customs_clearance_hours
        + 0.00012 * distance_km
        + tier_penalty
        + bc_bonus
        + sla_bonus
        + temp_penalty
        + rng.normal(0.0, 1.15, n_records)
    )

    # 3-class realistic distribution: On-Time, Delayed, Critical Risk
    q1, q2 = np.quantile(risk_score, [0.54, 0.84])
    delay_risk = np.select(
        [risk_score <= q1, risk_score <= q2],
        ["On-Time", "Delayed"],
        default="Critical Risk",
    )

    df = pd.DataFrame({
        "shipment_id": shipment_ids,
        "origin_region": origin_region,
        "destination_region": destination_region,
        "transport_mode": transport_mode,
        "carrier_tier": carrier_tier,
        "blockchain_verified": blockchain_verified,
        "smart_contract_sla": smart_contract_sla,
        "temperature_controlled": temperature_controlled,
        "distance_km": distance_km,
        "cargo_weight_kg": cargo_weight_kg,
        "cargo_value_usd": cargo_value_usd,
        "customs_clearance_hours": customs_clearance_hours,
        "weather_risk_index": weather_risk_index,
        "port_congestion_index": port_congestion_index,
        "lead_time_days": lead_time_days,
        "delay_risk": delay_risk,
    })
    return df


def validate_dataset(df: pd.DataFrame, expected_rows: int, name: str) -> dict:
    """Validate record count, duplicates, missing values, ranges, and target distribution."""
    dup_count = int(df.duplicated().sum())
    dup_id_count = int(df["shipment_id"].duplicated().sum())
    missing_total = int(df.isna().sum().sum())
    class_dist = {str(k): int(v) for k, v in df["delay_risk"].value_counts().items()}

    checks = {
        "exact_row_count": len(df) == expected_rows,
        "no_duplicate_rows": dup_count == 0,
        "unique_shipment_ids": dup_id_count == 0,
        "no_missing_values": missing_total == 0,
        "valid_distance_range": bool((df["distance_km"] >= 50).all() and (df["distance_km"] <= 15000).all()),
        "valid_risk_indices": bool(
            (df["weather_risk_index"].between(0, 10)).all()
            and (df["port_congestion_index"].between(0, 10)).all()
        ),
        "all_target_classes_present": set(class_dist.keys()) == {"On-Time", "Delayed", "Critical Risk"},
    }
    return {
        "dataset": name,
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "duplicate_rows": dup_count,
        "missing_values": missing_total,
        "class_distribution": class_dist,
        "checks": checks,
        "status": "PASSED" if all(checks.values()) else "FAILED",
    }


def build_metadata(df: pd.DataFrame, name: str, filename: str, seed: int, description: str) -> dict:
    return {
        "dataset_name": name,
        "project_name": "Unified Blockchain Supply Chain + ML Prediction Platform",
        "domain": "Logistics & Supply Chain Management (SCM)",
        "filename": filename,
        "format": "CSV",
        "num_records": int(len(df)),
        "num_features": int(len(df.columns) - 1),
        "features": {col: str(df[col].dtype) for col in df.columns if col != "delay_risk"},
        "target_variable": "delay_risk",
        "target_classes": sorted(df["delay_risk"].unique().tolist()),
        "class_distribution": {str(k): int(v) for k, v in df["delay_risk"].value_counts().items()},
        "missing_value_count": int(df.isna().sum().sum()),
        "duplicate_record_count": int(df.duplicated().sum()),
        "data_generation_method": "Probabilistic domain-calibrated synthetic simulation with non-linear risk scoring",
        "random_seed": seed,
        "generation_timestamp": datetime.now(timezone.utc).isoformat(),
        "synthetic_declaration": "Synthetic data generated for SCM blockchain & ML research and testing.",
        "description": description,
        "known_limitations": "Synthetic distributions calibrated to domain assumptions; not sourced from live carrier telemetry.",
    }


def generate_all():
    os.makedirs("data/generated/dataset_1", exist_ok=True)
    os.makedirs("data/generated/dataset_2", exist_ok=True)
    os.makedirs("data/generated/dataset_3", exist_ok=True)
    os.makedirs("data/metadata", exist_ok=True)

    specs = [
        {
            "key": "dataset_1",
            "name": "SCM Primary Global Logistics Dataset",
            "path": "data/generated/dataset_1/scm_primary_logistics.csv",
            "meta_path": "data/metadata/dataset_1_metadata.json",
            "n": 2000,
            "seed": 42,
            "prefix": "SCM1",
            "mode_probs": [0.35, 0.18, 0.22, 0.10, 0.15],
            "region_probs": [0.24, 0.22, 0.28, 0.14, 0.12],
            "blockchain_prob": 0.58,
            "temp_ctrl_prob": 0.25,
            "congestion_alpha": 2.4,
            "congestion_beta": 3.4,
            "customs_scale": 9.5,
            "desc": "Primary balanced global multi-modal supply chain logistics dataset (2,000 records).",
        },
        {
            "key": "dataset_2",
            "name": "SCM Cold-Chain & High-Value Freight Dataset",
            "path": "data/generated/dataset_2/scm_coldchain_pharma.csv",
            "meta_path": "data/metadata/dataset_2_metadata.json",
            "n": 1800,
            "seed": 108,
            "prefix": "SCM2",
            "mode_probs": [0.15, 0.42, 0.20, 0.05, 0.18],
            "region_probs": [0.30, 0.32, 0.22, 0.08, 0.08],
            "blockchain_prob": 0.74,
            "temp_ctrl_prob": 0.72,
            "congestion_alpha": 2.0,
            "congestion_beta": 3.8,
            "customs_scale": 7.0,
            "desc": "Alternative cold-chain and high-value air/multimodal freight dataset (1,800 records).",
        },
        {
            "key": "dataset_3",
            "name": "SCM Cross-Border Port Congestion Extended Dataset",
            "path": "data/generated/dataset_3/scm_crossborder_extended.csv",
            "meta_path": "data/metadata/dataset_3_metadata.json",
            "n": 1500,
            "seed": 2026,
            "prefix": "SCM3",
            "mode_probs": [0.48, 0.08, 0.14, 0.15, 0.15],
            "region_probs": [0.16, 0.18, 0.36, 0.16, 0.14],
            "blockchain_prob": 0.40,
            "temp_ctrl_prob": 0.18,
            "congestion_alpha": 3.5,
            "congestion_beta": 2.2,
            "customs_scale": 13.5,
            "desc": "Extended cross-border maritime & rail congestion stress-test dataset (1,500 records).",
        },
    ]

    validation_reports = []
    for s in specs:
        df = _generate_scm_records(
            n_records=s["n"],
            seed=s["seed"],
            prefix=s["prefix"],
            mode_probs=s["mode_probs"],
            region_probs=s["region_probs"],
            blockchain_prob=s["blockchain_prob"],
            temp_ctrl_prob=s["temp_ctrl_prob"],
            congestion_alpha=s["congestion_alpha"],
            congestion_beta=s["congestion_beta"],
            customs_scale=s["customs_scale"],
        )
        df.to_csv(s["path"], index=False)
        report = validate_dataset(df, s["n"], s["name"])
        validation_reports.append(report)

        meta = build_metadata(df, s["name"], os.path.basename(s["path"]), s["seed"], s["desc"])
        with open(s["meta_path"], "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    full_report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "overall_status": "PASSED" if all(r["status"] == "PASSED" for r in validation_reports) else "FAILED",
        "datasets": validation_reports,
    }
    with open("data/metadata/dataset_validation_report.json", "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2)

    print("Dataset Generation Summary:")
    for r in validation_reports:
        print(f" - {r['dataset']}: {r['rows']} rows, {r['columns']} cols, status={r['status']}, classes={r['class_distribution']}")
    return full_report


if __name__ == "__main__":
    generate_all()
