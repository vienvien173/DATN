
"""PostgreSQL persistence for credit-risk demo."""
from sqlalchemy import text
from database.connection import engine


def get_model_id(model_name, threshold, version="1.0"):
    with engine.begin() as conn:
        conn.execute(
            text("""
                INSERT INTO model_versions(
                    model_name, version, threshold
                )
                VALUES (:name, :version, :threshold)
                ON CONFLICT (version) DO NOTHING
            """),
            {
                "name": model_name,
                "version": version,
                "threshold": float(threshold),
            },
        )

        row = conn.execute(
            text("""
                SELECT id, model_name, threshold
                FROM model_versions
                WHERE version = :version
            """),
            {"version": version},
        ).mappings().one()

        if (
            row["model_name"] != model_name
            or abs(float(row["threshold"]) - float(threshold)) > 1e-9
        ):
            raise ValueError(
                "Phiên bản mô hình trong PostgreSQL "
                "không khớp cấu hình đang chạy. "
                "Hãy đăng ký phiên bản mới."
            )

        return int(row["id"])


def save_prediction(
    customer_id,
    model_id,
    prediction_type,
    risk_probability,
    predicted_target,
):
    sql = text("""
        INSERT INTO prediction_history(
            customer_id,
            model_id,
            prediction_type,
            risk_probability,
            predicted_target
        )
        VALUES (
            :customer_id,
            :model_id,
            :prediction_type,
            :risk_probability,
            :predicted_target
        )
        RETURNING id
    """)

    params = dict(
        customer_id=str(customer_id),
        model_id=int(model_id),
        prediction_type=prediction_type,
        risk_probability=float(risk_probability),
        predicted_target=int(predicted_target),
    )

    with engine.begin() as conn:
        return int(conn.execute(sql, params).scalar_one())


def save_batch_predictions(results, model_id):
    sql = text("""
        INSERT INTO prediction_history(
            customer_id,
            model_id,
            prediction_type,
            risk_probability,
            predicted_target
        )
        VALUES (
            :customer_id,
            :model_id,
            'batch',
            :risk_probability,
            :predicted_target
        )
    """)

    records = [
        dict(
            customer_id=str(r.SK_ID_CURR),
            model_id=int(model_id),
            risk_probability=float(r.PD),
            predicted_target=int(r.RISK_PREDICTION),
        )
        for r in results.itertuples(index=False)
    ]

    if not records:
        return 0

    with engine.begin() as conn:
        conn.execute(sql, records)

    return len(records)


def get_prediction_history(limit=500):
    sql = text("""
        SELECT
            p.id,
            p.customer_id,
            p.prediction_type,
            p.risk_probability,
            p.predicted_target,
            m.model_name,
            m.version,
            p.created_at
        FROM prediction_history p
        JOIN model_versions m ON p.model_id = m.id
        ORDER BY p.created_at DESC, p.id DESC
        LIMIT :limit
    """)

    with engine.connect() as conn:
        return conn.execute(
            sql,
            {"limit": max(1, min(int(limit), 5000))}
        ).mappings().all()
