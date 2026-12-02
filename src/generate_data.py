import argparse
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.config import (
    DB_PATH,
    DEFAULT_N_CARDHOLDERS,
    DEFAULT_N_MERCHANTS,
    DEFAULT_N_TRANSACTIONS,
    RANDOM_STATE,
)
from src.db import get_connection, init_schema, insert_dataframe

CATEGORIES = [
    "grocery",
    "gas_station",
    "dining",
    "retail",
    "online_shopping",
    "electronics",
    "travel",
    "utilities",
    "entertainment",
    "pharmacy",
]

CATEGORY_WEIGHTS = [0.22, 0.12, 0.16, 0.14, 0.13, 0.05, 0.05, 0.05, 0.05, 0.03]

COUNTRIES = ["US", "US", "US", "US", "US", "CA", "GB", "DE", "FR", "BR", "SG"]


def generate_cardholders(n_cardholders: int, rng: np.random.Generator) -> pd.DataFrame:
    ids = np.arange(1, n_cardholders + 1)
    ages = rng.integers(20, 76, size=n_cardholders)
    account_age_days = rng.integers(30, 3650, size=n_cardholders)
    credit_limit = np.round(rng.lognormal(mean=8.8, sigma=0.65, size=n_cardholders), -2)
    credit_limit = np.clip(credit_limit, 1000.0, 50000.0)
    avg_monthly_spend = np.round(
        credit_limit * rng.uniform(0.08, 0.42, size=n_cardholders), 2
    )
    home_country = rng.choice(["US", "US", "US", "US", "CA", "GB"], size=n_cardholders)

    return pd.DataFrame(
        {
            "cardholder_id": ids,
            "age": ages,
            "account_age_days": account_age_days,
            "credit_limit": credit_limit,
            "avg_monthly_spend": avg_monthly_spend,
            "home_country": home_country,
        }
    )


def generate_merchants(n_merchants: int, rng: np.random.Generator) -> pd.DataFrame:
    ids = np.arange(1, n_merchants + 1)
    categories = rng.choice(CATEGORIES, size=n_merchants, p=CATEGORY_WEIGHTS)
    countries = rng.choice(COUNTRIES, size=n_merchants)

    is_online = np.where(
        np.isin(categories, ["online_shopping"]),
        1,
        np.where(
            np.isin(categories, ["electronics", "travel", "entertainment"]),
            (rng.random(n_merchants) < 0.45).astype(int),
            (rng.random(n_merchants) < 0.12).astype(int),
        ),
    )

    return pd.DataFrame(
        {
            "merchant_id": ids,
            "merchant_category": categories,
            "country": countries,
            "is_online": is_online,
        }
    )


def _sample_hour(is_night_bias: bool, size: int, rng: np.random.Generator) -> np.ndarray:
    if is_night_bias:
        probs = np.array(
            [
                0.08, 0.09, 0.09, 0.08, 0.06, 0.04,
                0.03, 0.02, 0.02, 0.02, 0.03, 0.03,
                0.03, 0.03, 0.03, 0.03, 0.03, 0.03,
                0.03, 0.03, 0.04, 0.04, 0.04, 0.05,
            ]
        )
    else:
        probs = np.array(
            [
                0.015, 0.010, 0.008, 0.007, 0.008, 0.012,
                0.025, 0.040, 0.055, 0.060, 0.062, 0.065,
                0.070, 0.068, 0.064, 0.062, 0.065, 0.070,
                0.068, 0.060, 0.052, 0.042, 0.032, 0.020,
            ]
        )
    probs = probs / probs.sum()
    return rng.choice(np.arange(24), size=size, p=probs)


def generate_transactions(
    cardholders: pd.DataFrame,
    merchants: pd.DataFrame,
    n_transactions: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """
    Generate 90 days of transactions with realistic legitimate habits and
    overlapping fraud patterns (card testing bursts, late-night CNP spikes,
    cross-border anomalies) so classification requires genuine feature engineering.
    """
    start_unix = int(datetime(2025, 1, 1, tzinfo=timezone.utc).timestamp())
    n_days = 90

    # Reserve ~0.85% of transactions as fraud events (mix of isolated & burst attacks)
    n_fraud_target = max(50, int(n_transactions * 0.0085))
    n_legit = n_transactions - n_fraud_target

    card_ids = cardholders["cardholder_id"].to_numpy()
    card_spend = cardholders["avg_monthly_spend"].to_numpy()
    card_limit = cardholders["credit_limit"].to_numpy()
    card_home = cardholders["home_country"].to_numpy()

    merch_ids = merchants["merchant_id"].to_numpy()
    merch_cat = merchants["merchant_category"].to_numpy()
    merch_country = merchants["country"].to_numpy()
    merch_online = merchants["is_online"].to_numpy()

    # --- Legitimate transactions ---
    legit_card_idx = rng.integers(0, len(card_ids), size=n_legit)
    legit_merch_idx = rng.integers(0, len(merch_ids), size=n_legit)

    # Prefer domestic merchants for legitimate purchases (~94% domestic)
    domestic_mask = rng.random(n_legit) < 0.94
    us_merch_indices = np.where(merch_country == "US")[0]
    for i in np.where(domestic_mask)[0]:
        home = card_home[legit_card_idx[i]]
        if merch_country[legit_merch_idx[i]] != home:
            matching = np.where(merch_country == home)[0]
            if len(matching) > 0:
                legit_merch_idx[i] = rng.choice(matching)
            elif len(us_merch_indices) > 0:
                legit_merch_idx[i] = rng.choice(us_merch_indices)

    legit_days = rng.integers(0, n_days, size=n_legit)
    legit_hours = _sample_hour(is_night_bias=False, size=n_legit, rng=rng)
    legit_secs = rng.integers(0, 3600, size=n_legit)
    legit_unix = start_unix + legit_days * 86400 + legit_hours * 3600 + legit_secs

    base_ticket = np.maximum(12.0, card_spend[legit_card_idx] / 28.0)
    cat_mult = np.where(
        np.isin(merch_cat[legit_merch_idx], ["travel", "electronics"]),
        2.6,
        np.where(np.isin(merch_cat[legit_merch_idx], ["grocery", "dining"]), 0.9, 1.15),
    )
    legit_amounts = np.round(
        base_ticket * cat_mult * rng.lognormal(mean=-0.1, sigma=0.72, size=n_legit), 2
    )
    legit_amounts = np.clip(legit_amounts, 1.50, card_limit[legit_card_idx] * 0.85)

    legit_online = merch_online[legit_merch_idx]
    legit_card_present = np.where(
        legit_online == 1, 0, (rng.random(n_legit) < 0.93).astype(int)
    )
    legit_cross = (merch_country[legit_merch_idx] != card_home[legit_card_idx]).astype(int)
    legit_dist = np.where(
        legit_online == 1,
        rng.exponential(scale=12.0, size=n_legit),
        np.where(
            legit_cross == 1,
            rng.lognormal(mean=6.2, sigma=0.8, size=n_legit),
            rng.lognormal(mean=1.7, sigma=0.95, size=n_legit),
        ),
    )
    legit_dist = np.round(np.clip(legit_dist, 0.1, 12000.0), 2)

    # --- Fraudulent transactions (bursts + isolated anomalies) ---
    # 55% of fraud happens in short multi-transaction bursts on compromised cards
    n_burst_txns = int(n_fraud_target * 0.55)
    n_isolated = n_fraud_target - n_burst_txns

    fraud_card_idx_list = []
    fraud_merch_idx_list = []
    fraud_unix_list = []
    fraud_amt_list = []
    fraud_cp_list = []
    fraud_dist_list = []

    high_risk_merch = np.where(
        np.isin(merch_cat, ["online_shopping", "electronics", "travel", "retail"])
    )[0]

    created_burst = 0
    while created_burst < n_burst_txns:
        burst_len = min(int(rng.integers(2, 5)), n_burst_txns - created_burst)
        c_idx = int(rng.integers(0, len(card_ids)))
        day = int(rng.integers(2, n_days))
        hour = int(_sample_hour(is_night_bias=True, size=1, rng=rng)[0])
        t0 = start_unix + day * 86400 + hour * 3600 + int(rng.integers(0, 3000))

        for b in range(burst_len):
            m_idx = (
                int(rng.choice(high_risk_merch))
                if rng.random() < 0.78
                else int(rng.integers(0, len(merch_ids)))
            )
            dt = b * int(rng.integers(45, 540))
            # First txn in burst is often a smaller card-testing probe
            if b == 0 and rng.random() < 0.55:
                amt = float(np.round(rng.uniform(1.0, 25.0), 2))
            else:
                amt = float(
                    np.round(
                        np.clip(
                            (card_spend[c_idx] / 12.0) * rng.lognormal(0.95, 0.65),
                            35.0,
                            card_limit[c_idx] * 0.9,
                        ),
                        2,
                    )
                )
            cp = 0 if (merch_online[m_idx] == 1 or rng.random() < 0.75) else 1
            cross = merch_country[m_idx] != card_home[c_idx]
            dist = (
                rng.lognormal(6.5, 0.9)
                if cross
                else rng.lognormal(4.0 if cp == 0 else 2.6, 1.0)
            )

            fraud_card_idx_list.append(c_idx)
            fraud_merch_idx_list.append(m_idx)
            fraud_unix_list.append(t0 + dt)
            fraud_amt_list.append(amt)
            fraud_cp_list.append(cp)
            fraud_dist_list.append(round(float(np.clip(dist, 0.5, 12000.0)), 2))
            created_burst += 1

    # Isolated fraudulent transactions (moderate overlap with legitimate distribution)
    iso_card_idx = rng.integers(0, len(card_ids), size=n_isolated)
    iso_merch_idx = np.where(
        rng.random(n_isolated) < 0.65,
        rng.choice(high_risk_merch, size=n_isolated),
        rng.integers(0, len(merch_ids), size=n_isolated),
    )
    iso_days = rng.integers(1, n_days, size=n_isolated)
    iso_hours = _sample_hour(is_night_bias=True, size=n_isolated, rng=rng)
    iso_unix = start_unix + iso_days * 86400 + iso_hours * 3600 + rng.integers(0, 3600, size=n_isolated)
    iso_amt = np.round(
        np.clip(
            (card_spend[iso_card_idx] / 14.0) * rng.lognormal(0.75, 0.78, size=n_isolated),
            12.0,
            card_limit[iso_card_idx] * 0.9,
        ),
        2,
    )
    iso_cp = np.where(
        merch_online[iso_merch_idx] == 1, 0, (rng.random(n_isolated) < 0.30).astype(int)
    )
    iso_cross = (merch_country[iso_merch_idx] != card_home[iso_card_idx]).astype(int)
    iso_dist = np.round(
        np.clip(
            np.where(
                iso_cross == 1,
                rng.lognormal(6.2, 0.9, size=n_isolated),
                rng.lognormal(3.6, 1.1, size=n_isolated),
            ),
            0.5,
            12000.0,
        ),
        2,
    )

    all_card_idx = np.concatenate([legit_card_idx, np.array(fraud_card_idx_list), iso_card_idx])
    all_merch_idx = np.concatenate([legit_merch_idx, np.array(fraud_merch_idx_list), iso_merch_idx])
    all_unix = np.concatenate([legit_unix, np.array(fraud_unix_list), iso_unix])
    all_amt = np.concatenate([legit_amounts, np.array(fraud_amt_list), iso_amt])
    all_cp = np.concatenate([legit_card_present, np.array(fraud_cp_list), iso_cp])
    all_dist = np.concatenate([legit_dist, np.array(fraud_dist_list), iso_dist])
    all_fraud = np.concatenate(
        [
            np.zeros(n_legit, dtype=int),
            np.ones(n_burst_txns + n_isolated, dtype=int),
        ]
    )

    df = pd.DataFrame(
        {
            "cardholder_id": card_ids[all_card_idx],
            "merchant_id": merch_ids[all_merch_idx],
            "unix_time": all_unix,
            "amount": all_amt,
            "is_card_present": all_cp,
            "distance_from_home": all_dist,
            "is_fraud": all_fraud,
        }
    )
    df = df.sort_values(["unix_time", "cardholder_id"]).reset_index(drop=True)
    df["transaction_id"] = np.arange(1, len(df) + 1)
    df["txn_timestamp"] = pd.to_datetime(df["unix_time"], unit="s", utc=True).dt.strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    return df[
        [
            "transaction_id",
            "cardholder_id",
            "merchant_id",
            "txn_timestamp",
            "unix_time",
            "amount",
            "is_card_present",
            "distance_from_home",
            "is_fraud",
        ]
    ]


def build_database(
    db_path=DB_PATH,
    n_cardholders: int = DEFAULT_N_CARDHOLDERS,
    n_merchants: int = DEFAULT_N_MERCHANTS,
    n_transactions: int = DEFAULT_N_TRANSACTIONS,
    seed: int = RANDOM_STATE,
) -> dict:
    """Create and populate the SQLite database with synthetic cardholder, merchant, and transaction data."""
    rng = np.random.default_rng(seed)
    cardholders = generate_cardholders(n_cardholders, rng)
    merchants = generate_merchants(n_merchants, rng)
    transactions = generate_transactions(cardholders, merchants, n_transactions, rng)

    with get_connection(db_path) as conn:
        init_schema(conn)
        insert_dataframe(conn, "cardholders", cardholders)
        insert_dataframe(conn, "merchants", merchants)
        insert_dataframe(conn, "transactions", transactions)
        conn.commit()

    fraud_count = int(transactions["is_fraud"].sum())
    return {
        "db_path": str(db_path),
        "cardholders": len(cardholders),
        "merchants": len(merchants),
        "transactions": len(transactions),
        "fraud_count": fraud_count,
        "fraud_rate_pct": round(100.0 * fraud_count / len(transactions), 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Populate SQLite fraud database.")
    parser.add_argument("--n-cardholders", type=int, default=DEFAULT_N_CARDHOLDERS)
    parser.add_argument("--n-merchants", type=int, default=DEFAULT_N_MERCHANTS)
    parser.add_argument("--n-transactions", type=int, default=DEFAULT_N_TRANSACTIONS)
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    args = parser.parse_args()

    stats = build_database(
        n_cardholders=args.n_cardholders,
        n_merchants=args.n_merchants,
        n_transactions=args.n_transactions,
        seed=args.seed,
    )
    print(
        f"Database built at {stats['db_path']}: "
        f"{stats['transactions']} transactions "
        f"({stats['fraud_count']} fraud, {stats['fraud_rate_pct']}%)."
    )


if __name__ == "__main__":
    main()
