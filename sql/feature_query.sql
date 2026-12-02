-- Extracts transaction-level records enriched with SQL window features.
-- Note: Window frames strictly use PRECEDING rows so future transactions never leak
-- into historical rolling statistics for a given cardholder.

WITH ordered_txns AS (
    SELECT
        t.transaction_id,
        t.cardholder_id,
        t.merchant_id,
        t.txn_timestamp,
        t.unix_time,
        t.amount,
        t.is_card_present,
        t.distance_from_home,
        t.is_fraud,
        c.age AS cardholder_age,
        c.account_age_days,
        c.credit_limit,
        c.avg_monthly_spend,
        c.home_country,
        m.merchant_category,
        m.country AS merchant_country,
        m.is_online,
        LAG(t.unix_time) OVER (
            PARTITION BY t.cardholder_id
            ORDER BY t.unix_time, t.transaction_id
        ) AS prev_unix_time,
        LAG(t.amount) OVER (
            PARTITION BY t.cardholder_id
            ORDER BY t.unix_time, t.transaction_id
        ) AS prev_amount,
        AVG(t.amount) OVER (
            PARTITION BY t.cardholder_id
            ORDER BY t.unix_time, t.transaction_id
            ROWS BETWEEN 20 PRECEDING AND 1 PRECEDING
        ) AS card_rolling_avg_amt,
        COUNT(*) OVER (
            PARTITION BY t.cardholder_id
            ORDER BY t.unix_time
            RANGE BETWEEN 3600 PRECEDING AND 1 PRECEDING
        ) AS txns_last_1h,
        COUNT(*) OVER (
            PARTITION BY t.cardholder_id
            ORDER BY t.unix_time
            RANGE BETWEEN 86400 PRECEDING AND 1 PRECEDING
        ) AS txns_last_24h,
        COALESCE(SUM(t.amount) OVER (
            PARTITION BY t.cardholder_id
            ORDER BY t.unix_time
            RANGE BETWEEN 86400 PRECEDING AND 1 PRECEDING
        ), 0.0) AS spend_last_24h
    FROM transactions t
    JOIN cardholders c ON t.cardholder_id = c.cardholder_id
    JOIN merchants m ON t.merchant_id = m.merchant_id
)
SELECT
    transaction_id,
    cardholder_id,
    merchant_id,
    txn_timestamp,
    unix_time,
    amount,
    is_card_present,
    distance_from_home,
    cardholder_age,
    account_age_days,
    credit_limit,
    avg_monthly_spend,
    CASE WHEN home_country != merchant_country THEN 1 ELSE 0 END AS is_cross_border,
    merchant_category,
    is_online,
    COALESCE(unix_time - prev_unix_time, -1) AS seconds_since_prev_txn,
    COALESCE(prev_amount, amount) AS prev_amount,
    COALESCE(card_rolling_avg_amt, avg_monthly_spend / 30.0) AS card_rolling_avg_amt,
    txns_last_1h,
    txns_last_24h,
    spend_last_24h,
    is_fraud
FROM ordered_txns
ORDER BY unix_time ASC, transaction_id ASC;
