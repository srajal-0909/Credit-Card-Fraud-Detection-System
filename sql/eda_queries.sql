-- Exploratory SQL queries used to inspect class imbalance and fraud patterns.

-- 1. Overall class distribution
SELECT
    is_fraud,
    COUNT(*) AS txn_count,
    ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM transactions), 4) AS pct_of_total,
    ROUND(AVG(amount), 2) AS avg_amount,
    ROUND(MAX(amount), 2) AS max_amount
FROM transactions
GROUP BY is_fraud;

-- 2. Fraud rate by merchant category
SELECT
    m.merchant_category,
    COUNT(*) AS total_txns,
    SUM(t.is_fraud) AS fraud_txns,
    ROUND(100.0 * SUM(t.is_fraud) / COUNT(*), 3) AS fraud_rate_pct,
    ROUND(AVG(t.amount), 2) AS avg_amount
FROM transactions t
JOIN merchants m ON t.merchant_id = m.merchant_id
GROUP BY m.merchant_category
ORDER BY fraud_rate_pct DESC;

-- 3. Fraud rate by card-present vs card-not-present
SELECT
    t.is_card_present,
    m.is_online,
    COUNT(*) AS total_txns,
    SUM(t.is_fraud) AS fraud_txns,
    ROUND(100.0 * SUM(t.is_fraud) / COUNT(*), 3) AS fraud_rate_pct
FROM transactions t
JOIN merchants m ON t.merchant_id = m.merchant_id
GROUP BY t.is_card_present, m.is_online
ORDER BY fraud_rate_pct DESC;

-- 4. Fraud rate by hour of day (UTC)
SELECT
    CAST(strftime('%H', t.txn_timestamp) AS INTEGER) AS txn_hour,
    COUNT(*) AS total_txns,
    SUM(t.is_fraud) AS fraud_txns,
    ROUND(100.0 * SUM(t.is_fraud) / COUNT(*), 3) AS fraud_rate_pct
FROM transactions t
GROUP BY txn_hour
ORDER BY txn_hour;
