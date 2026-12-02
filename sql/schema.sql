-- Normalized schema for credit card transaction monitoring.
-- Compatible with SQLite 3.25+ (uses window functions for velocity features).

DROP TABLE IF EXISTS transactions;
DROP TABLE IF EXISTS merchants;
DROP TABLE IF EXISTS cardholders;

CREATE TABLE cardholders (
    cardholder_id     INTEGER PRIMARY KEY,
    age               INTEGER NOT NULL,
    account_age_days  INTEGER NOT NULL,
    credit_limit      REAL NOT NULL,
    avg_monthly_spend REAL NOT NULL,
    home_country      TEXT NOT NULL
);

CREATE TABLE merchants (
    merchant_id       INTEGER PRIMARY KEY,
    merchant_category TEXT NOT NULL,
    country           TEXT NOT NULL,
    is_online         INTEGER NOT NULL CHECK (is_online IN (0, 1))
);

CREATE TABLE transactions (
    transaction_id     INTEGER PRIMARY KEY,
    cardholder_id      INTEGER NOT NULL,
    merchant_id        INTEGER NOT NULL,
    txn_timestamp      TEXT NOT NULL,
    unix_time          INTEGER NOT NULL,
    amount             REAL NOT NULL CHECK (amount >= 0),
    is_card_present    INTEGER NOT NULL CHECK (is_card_present IN (0, 1)),
    distance_from_home REAL NOT NULL CHECK (distance_from_home >= 0),
    is_fraud           INTEGER NOT NULL CHECK (is_fraud IN (0, 1)),
    FOREIGN KEY (cardholder_id) REFERENCES cardholders (cardholder_id),
    FOREIGN KEY (merchant_id) REFERENCES merchants (merchant_id)
);

CREATE INDEX idx_txn_card_time ON transactions (cardholder_id, unix_time);
CREATE INDEX idx_txn_time ON transactions (unix_time);
CREATE INDEX idx_txn_fraud ON transactions (is_fraud);
