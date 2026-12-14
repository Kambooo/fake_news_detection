from app.services.model_manager import get_model
from app.services.preprocessing import clean_text

FAKE_LABEL = 1


class EmptyTextError(ValueError):
    pass


def predict_news(text, model_name):
    """Return {prediction, confidence, model}. Does not touch the database."""
    cleaned = clean_text(text)
    if not cleaned:
        raise EmptyTextError(
            "The text contains no usable words after cleaning."
        )

    model = get_model(model_name)

    probabilities = model.predict_proba([cleaned])[0]
    classes = list(model.classes_)
    fake_probability = float(probabilities[classes.index(FAKE_LABEL)])

    is_fake = fake_probability >= 0.5
    confidence = fake_probability if is_fake else 1.0 - fake_probability

    return {
        "prediction": "FAKE" if is_fake else "REAL",
        "confidence": round(confidence, 4),
        "model": model_name,
    }
