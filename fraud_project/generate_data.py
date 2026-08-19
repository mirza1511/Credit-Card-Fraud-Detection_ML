"""
generate_data.py
------------------
Generates a realistic synthetic credit-card-transaction dataset with
embedded fraud patterns (used because we don't have a private bank dataset).
Produces data/creditcard_transactions.csv
"""

import numpy as np
import pandas as pd
import os

np.random.seed(42)

N_LEGIT = 9000
N_FRAUD = 500
N_TOTAL = N_LEGIT + N_FRAUD

merchant_categories = [
    "Grocery", "Electronics", "Restaurant", "Travel", "Fuel",
    "Online Shopping", "Entertainment", "Healthcare", "Utilities", "Jewelry"
]

# City hubs used for the geo fraud map (name, country, lat, lon)
CITIES = [
    ("Karachi", "Pakistan", 24.8607, 67.0011),
    ("Lahore", "Pakistan", 31.5497, 74.3436),
    ("Islamabad", "Pakistan", 33.6844, 73.0479),
    ("Dubai", "UAE", 25.2048, 55.2708),
    ("London", "UK", 51.5074, -0.1278),
    ("New York", "USA", 40.7128, -74.0060),
    ("Singapore", "Singapore", 1.3521, 103.8198),
    ("Lagos", "Nigeria", 6.5244, 3.3792),
    ("Moscow", "Russia", 55.7558, 37.6173),
    ("Sao Paulo", "Brazil", -23.5505, -46.6333),
    ("Hong Kong", "China", 22.3193, 114.1694),
    ("Toronto", "Canada", 43.6532, -79.3832),
]
HOME_CITY = CITIES[0]  # Karachi treated as the cardholder's home base

def generate_legit(n):
    df = pd.DataFrame({
        "amount": np.round(np.random.gamma(2.0, 40, n), 2),
        "hour": np.random.normal(14, 5, n).clip(0, 23).astype(int),
        "distance_from_home_km": np.round(np.abs(np.random.normal(5, 8, n)), 2),
        "distance_from_last_txn_km": np.round(np.abs(np.random.normal(2, 4, n)), 2),
        "merchant_category": np.random.choice(merchant_categories, n),
        "txns_last_24h": np.random.poisson(2, n),
        "is_online": np.random.choice([0, 1], n, p=[0.65, 0.35]),
        "card_present": np.random.choice([0, 1], n, p=[0.3, 0.7]),
        "is_foreign_txn": np.random.choice([0, 1], n, p=[0.95, 0.05]),
        "account_age_days": np.random.randint(30, 3650, n),
    })
    df["is_fraud"] = 0
    return df

def generate_fraud(n):
    df = pd.DataFrame({
        "amount": np.round(np.random.gamma(3.0, 250, n), 2),          # bigger amounts
        "hour": np.random.choice(list(range(0, 6)) + list(range(22, 24)), n),  # odd hours
        "distance_from_home_km": np.round(np.abs(np.random.normal(400, 300, n)), 2),  # far away
        "distance_from_last_txn_km": np.round(np.abs(np.random.normal(250, 200, n)), 2),
        "merchant_category": np.random.choice(
            ["Electronics", "Jewelry", "Online Shopping", "Travel"], n
        ),
        "txns_last_24h": np.random.poisson(8, n),                     # rapid burst
        "is_online": np.random.choice([0, 1], n, p=[0.15, 0.85]),
        "card_present": np.random.choice([0, 1], n, p=[0.85, 0.15]),
        "is_foreign_txn": np.random.choice([0, 1], n, p=[0.4, 0.6]),
        "account_age_days": np.random.randint(1, 3650, n),
    })
    df["is_fraud"] = 1
    return df

legit = generate_legit(N_LEGIT)
fraud = generate_fraud(N_FRAUD)

# --- Add real-world noise & overlap so the problem isn't trivially separable ---
# A slice of "legit" transactions behave a bit fraud-like (false positives risk)
noisy_legit_idx = np.random.choice(legit.index, size=int(0.06 * len(legit)), replace=False)
legit.loc[noisy_legit_idx, "amount"] *= np.random.uniform(3, 6, len(noisy_legit_idx))
legit.loc[noisy_legit_idx, "distance_from_home_km"] += np.random.uniform(50, 200, len(noisy_legit_idx))
legit.loc[noisy_legit_idx, "hour"] = np.random.choice(range(0, 6), len(noisy_legit_idx))

# A slice of "fraud" transactions look fairly normal (harder to catch, realistic)
noisy_fraud_idx = np.random.choice(fraud.index, size=int(0.12 * len(fraud)), replace=False)
fraud.loc[noisy_fraud_idx, "amount"] *= np.random.uniform(0.15, 0.4, len(noisy_fraud_idx))
fraud.loc[noisy_fraud_idx, "distance_from_home_km"] *= np.random.uniform(0.05, 0.2, len(noisy_fraud_idx))
fraud.loc[noisy_fraud_idx, "hour"] = np.random.randint(9, 20, len(noisy_fraud_idx))
fraud.loc[noisy_fraud_idx, "txns_last_24h"] = np.random.poisson(2, len(noisy_fraud_idx))

# small random gaussian jitter across the board
for col in ["amount", "distance_from_home_km", "distance_from_last_txn_km"]:
    legit[col] = (legit[col] + np.random.normal(0, legit[col].std() * 0.1, len(legit))).clip(lower=0)
    fraud[col] = (fraud[col] + np.random.normal(0, fraud[col].std() * 0.1, len(fraud))).clip(lower=0)

data = pd.concat([legit, fraud], ignore_index=True)
data = data.sample(frac=1, random_state=42).reset_index(drop=True)

# transaction id & timestamp
data.insert(0, "transaction_id", ["TXN" + str(100000 + i) for i in range(N_TOTAL)])
base_date = pd.Timestamp("2026-01-01")
data["date"] = base_date + pd.to_timedelta(np.random.randint(0, 220, N_TOTAL), unit="D")
data["date"] = data["date"].dt.strftime("%Y-%m-%d")

# --- Assign a city/country to every transaction (used for the geo fraud map) ---
def assign_city(is_fraud_row):
    if is_fraud_row == 1 and np.random.rand() < 0.7:
        # fraud skews toward distant / foreign cities
        choice = CITIES[np.random.choice(range(1, len(CITIES)))]
    else:
        # legit txns mostly stay near home, occasionally travel
        choice = HOME_CITY if np.random.rand() < 0.85 else CITIES[np.random.choice(range(len(CITIES)))]
    return choice

city_assignments = data["is_fraud"].apply(assign_city)
data["city"] = city_assignments.apply(lambda c: c[0])
data["country"] = city_assignments.apply(lambda c: c[1])
data["lat"] = city_assignments.apply(lambda c: c[2] + np.random.uniform(-0.15, 0.15))
data["lon"] = city_assignments.apply(lambda c: c[3] + np.random.uniform(-0.15, 0.15))

os.makedirs("data", exist_ok=True)
data.to_csv("data/creditcard_transactions.csv", index=False)

print(f"Dataset generated: {len(data)} rows -> data/creditcard_transactions.csv")
print(data["is_fraud"].value_counts())
