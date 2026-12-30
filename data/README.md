# Logistics & Supply Chain Management (SCM) Datasets

Three independent synthetic datasets generated via `generate_datasets.py` for the **Unified Blockchain Supply Chain + ML Prediction Platform**.

## Datasets Overview

| Parameter | Dataset 1 (`dataset_1`) | Dataset 2 (`dataset_2`) | Dataset 3 (`dataset_3`) |
|---|---|---|---|
| **Name** | SCM Primary Global Logistics | SCM Cold-Chain & High-Value Freight | SCM Cross-Border Port Congestion |
| **Records** | 2,000 | 1,800 | 1,500 |
| **Features** | 15 (excl. target) | 15 (excl. target) | 15 (excl. target) |
| **Target Variable** | `delay_risk` (`On-Time`, `Delayed`, `Critical Risk`) | `delay_risk` (`On-Time`, `Delayed`, `Critical Risk`) | `delay_risk` (`On-Time`, `Delayed`, `Critical Risk`) |
| **Primary Focus** | Balanced global multi-modal freight | High air/multimodal & temperature-controlled | High maritime/rail & port congestion stress |
| **Missing Values** | 0 | 0 | 0 |
| **Duplicate Records** | 0 | 0 | 0 |

## Usage & Regeneration

Run from the project root:

```bash
python generate_datasets.py
```

Metadata and validation reports are saved in `data/metadata/`.
