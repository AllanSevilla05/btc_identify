#!/usr/bin/env python3
"""
01_data_collection.py — Build the Fraud Address Database + Train/Holdout Split

This notebook:
1. Loads OFAC SDN sanctioned BTC addresses
2. Loads Chainabuse community fraud reports (local CSV)
3. Merges into a single fraud address database
4. Splits fraud addresses 70/30:
   - 70% "KNOWN" — visible to Bank C during training
   - 30% "HOLDOUT" — simulates undiscovered fraud for evaluation
5. Saves everything for downstream notebooks

Research Design (PU Learning):
  Positive: confirmed fraud addresses (OFAC + Chainabuse)
  Unlabeled: recent blockchain transactions (most are clean)
  Evaluation: Can Banks A+B detect the 30% holdout fraud that C never saw?
"""

import sys, os
sys.path.insert(0, os.path.abspath(".."))

import pandas as pd
import numpy as np
import re
from datetime import datetime
from pathlib import Path
from src.utils import is_valid_btc_address, get_address_type

print(f"Started: {datetime.now():%Y-%m-%d %H:%M:%S}")

# CONFIGURATION

CONFIG = {
    "OFAC_SDN_CSV": "https://www.treasury.gov/ofac/downloads/sdn.csv",
    "CHAINABUSE_CSV": "../data/raw/chainabuse_merged.csv",
    "HOLDOUT_FRACTION": 0.30,
    "RANDOM_STATE": 42,
    "FRAUD_DB_OUT": "../data/processed/fraud_address_database.csv",
    "KNOWN_FRAUD_OUT": "../data/processed/known_fraud_addresses.csv",
    "HOLDOUT_FRAUD_OUT": "../data/processed/holdout_fraud_addresses.csv",
}

for k in [k for k in CONFIG if k.endswith("_OUT")]:
    Path(CONFIG[k]).parent.mkdir(parents=True, exist_ok=True)


# 1. OFAC Sanctioned Addresses


print("FETCHING OFAC SANCTIONED BTC ADDRESSES")


btc_addresses = []
btc_pattern = re.compile(
    r"\b(1[a-km-zA-HJ-NP-Z1-9]{25,34}|3[a-km-zA-HJ-NP-Z1-9]{25,34}|bc1[a-zA-HJ-NP-Z0-9]{25,62})\b"
)

try:
    from src.utils import safe_request
    resp = safe_request(CONFIG["OFAC_SDN_CSV"], retries=2, delay=2)
    if resp:
        for line in resp.text.split("\n"):
            for m in btc_pattern.findall(line):
                if is_valid_btc_address(m):
                    btc_addresses.append(m)
        print(f"  Found {len(btc_addresses)} OFAC addresses")
    else:
        print("  Download failed — using existing fraud DB if available")
except Exception as e:
    print(f"  OFAC error: {e}")

df_ofac = pd.DataFrame({
    "address": list(set(btc_addresses)),
    "source": "OFAC_SDN",
    "fraud_label": 1,
    "category": "sanctioned_entity",
}) if btc_addresses else pd.DataFrame(columns=["address","source","fraud_label","category"])

print(f"  OFAC unique: {len(df_ofac)}")

# 2. Chainabuse Community Reports


print("LOADING CHAINABUSE FRAUD REPORTS")


csv_path = Path(CONFIG["CHAINABUSE_CSV"])
if csv_path.exists():
    df_ca = pd.read_csv(csv_path, low_memory=False)
    valid = df_ca[df_ca["address"].apply(lambda x: is_valid_btc_address(str(x)))].copy()
    df_chainabuse = pd.DataFrame({
        "address": valid["address"].astype(str).values,
        "source": "chainabuse",
        "fraud_label": 1,
        "category": "community_report",
    }).drop_duplicates(subset="address")
    print(f"  Chainabuse: {len(df_chainabuse)} valid addresses")
else:
    df_chainabuse = pd.DataFrame(columns=["address","source","fraud_label","category"])
    print(f"  Chainabuse CSV not found at {csv_path}")

# 3. Known scam supplement

KNOWN_SCAMS = [
    {"address": "bc1qxy2kgdygjrsqtzq2n0yrf2493p83kkfjhx0wlh", "category": "social_engineering"},
    {"address": "1Ai52Uw6usjhpcDrwSmkUvjuqLpcznUuyF", "category": "ransomware"},
    {"address": "3FZbgi29cpjq2GjdwV8eyHuJJnkLtktZc5", "category": "ponzi_scheme"},
    {"address": "12tkqA9xSoowkzoERHMWNKsTey55YEBqkv", "category": "darknet_market"},
    {"address": "1JsXkqB7zpS5yFC7stVHtaBSUZRd2LEbpB", "category": "mixer"},
]
df_known_scams = pd.DataFrame(KNOWN_SCAMS)
df_known_scams["source"] = "known_scams"
df_known_scams["fraud_label"] = 1


# 4. Combine

df_fraud = pd.concat([df_ofac, df_chainabuse, df_known_scams], ignore_index=True)
df_fraud = df_fraud.drop_duplicates(subset="address", keep="first")

print(f"\nCOMBINED FRAUD DATABASE: {len(df_fraud):,} unique addresses")
print(f"  Sources:  {dict(df_fraud['source'].value_counts())}")
print(f"  Types:    {dict(df_fraud['address'].apply(get_address_type).value_counts())}")

df_fraud.to_csv(CONFIG["FRAUD_DB_OUT"], index=False)


# 5. Train/Holdout Split


print("CREATING 70/30 TRAIN/HOLDOUT SPLIT")


np.random.seed(CONFIG["RANDOM_STATE"])

holdout_idx = []
for source in df_fraud["source"].unique():
    src_idx = df_fraud[df_fraud["source"] == source].index.tolist()
    n_hold = max(1, int(len(src_idx) * CONFIG["HOLDOUT_FRACTION"]))
    holdout_idx.extend(np.random.choice(src_idx, size=n_hold, replace=False))

holdout_idx = list(set(holdout_idx))
known_idx = [i for i in df_fraud.index if i not in holdout_idx]

df_known_fraud = df_fraud.loc[known_idx].copy()
df_holdout_fraud = df_fraud.loc[holdout_idx].copy()

df_known_fraud["split"] = "known"
df_holdout_fraud["split"] = "holdout"

n_total = len(df_fraud)
print(f"  KNOWN  (Bank C sees):    {len(df_known_fraud):,} ({100*len(df_known_fraud)/n_total:.0f}%)")
print(f"  HOLDOUT (hidden from C): {len(df_holdout_fraud):,} ({100*len(df_holdout_fraud)/n_total:.0f}%)")

df_known_fraud.to_csv(CONFIG["KNOWN_FRAUD_OUT"], index=False)
df_holdout_fraud.to_csv(CONFIG["HOLDOUT_FRAUD_OUT"], index=False)

