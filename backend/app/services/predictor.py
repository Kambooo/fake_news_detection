from app.services.preprocessing import clean_text

from app.services.model_manager import (
    MODELS,
    VECTORIZER
)

from app.database.db import SessionLocal
from app.database.models import Prediction


def predict_news(text, model_name):

    cleaned = clean_text(text)

    transformed = VECTORIZER.transform(
        [cleaned]
    )

    model = MODELS[model_name]

    prediction = model.predict(
        transformed
    )[0]

    if hasattr(model, "predict_proba"):

        confidence = model.predict_proba(
            transformed
        ).max()

    else:

        score = abs(
            model.decision_function(
                transformed
            )[0]
        )

        confidence = min(
            score / 5,
            1.0
        )

    prediction_text = (
        "FAKE"
        if prediction == 1
        else "REAL"
    )

    db = SessionLocal()

    db_prediction = Prediction(
        article=text,
        prediction=prediction_text,
        confidence=float(confidence),
        model=model_name
    )

    db.add(db_prediction)
    db.commit()
    db.close()

    return {
        "prediction": prediction_text,
        "confidence": round(
            float(confidence),
            4
        ),
        "model": model_name
    }