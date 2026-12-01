
CREATE TABLE model_versions (
    id BIGSERIAL PRIMARY KEY,
    model_name VARCHAR(100) NOT NULL,
    version VARCHAR(30) NOT NULL UNIQUE,
    threshold DOUBLE PRECISION NOT NULL
        CHECK (threshold BETWEEN 0 AND 1),
    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE prediction_history (
    id BIGSERIAL PRIMARY KEY,
    customer_id VARCHAR(50),
    model_id BIGINT NOT NULL
        REFERENCES model_versions(id),
    prediction_type VARCHAR(20) NOT NULL
        CHECK (prediction_type IN ('single', 'batch', 'scenario')),
    risk_probability DOUBLE PRECISION NOT NULL
        CHECK (risk_probability BETWEEN 0 AND 1),
    predicted_target SMALLINT NOT NULL
        CHECK (predicted_target IN (0, 1)),
    credit_score INTEGER,
    score_group SMALLINT
        CHECK (score_group BETWEEN 1 AND 5),
    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX idx_prediction_customer
ON prediction_history(customer_id);

CREATE INDEX idx_prediction_created_at
ON prediction_history(created_at DESC); 