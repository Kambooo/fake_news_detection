import time

from app.services.explainer import TOP_N, explain
from app.services.model_manager import (
    MODEL_NAMES,
    MODELS,
    ModelUnavailableError,
    get_model,
)
from app.services.preprocessing import clean_text, prepare_transformer_text

FAKE_LABEL = 1


class EmptyTextError(ValueError):
    pass


def _clean(text):
    cleaned = clean_text(text)
    if not cleaned:
        raise EmptyTextError(
            "The text contains no usable words after cleaning."
        )
    return cleaned


def _elapsed_ms(started):
    return round((time.perf_counter() - started) * 1000, 2)


def _is_neural(model):
    """The BiLSTM ("sequence") and DistilBERT ("transformer") read lightly
    cleaned text and explain themselves."""
    return getattr(model, "input_kind", None) in ("sequence", "transformer")


def _model_input(model, text, cleaned):
    """TF-IDF models read clean_text output; the neural models lightly cleaned text."""
    return prepare_transformer_text(text) if _is_neural(model) else cleaned


def _classify(model, text, cleaned, model_name, cleaning_ms):
    """Run one model. processing_ms includes the (shared) cleaning time, so it
    is what this model would take on its own."""
    started = time.perf_counter()
    probabilities = model.predict_proba([_model_input(model, text, cleaned)])[0]
    fake_probability = float(probabilities[list(model.classes_).index(FAKE_LABEL)])

    is_fake = fake_probability >= 0.5
    confidence = fake_probability if is_fake else 1.0 - fake_probability

    return {
        "prediction": "FAKE" if is_fake else "REAL",
        "confidence": round(confidence, 4),
        "fake_probability": round(fake_probability, 4),
        "model": model_name,
        "processing_ms": round(cleaning_ms + _elapsed_ms(started), 2),
    }


def predict_news(text, model_name, with_explanation=True, top_n=TOP_N):
    """Classify one article with one model. Does not touch the database."""
    model = get_model(model_name)
    started = time.perf_counter()
    cleaned = _clean(text)
    cleaning_ms = _elapsed_ms(started)

    result = _classify(model, text, cleaned, model_name, cleaning_ms)
    if not with_explanation:
        result["explanation"] = None
    elif _is_neural(model):
        result["explanation"] = model.explain(prepare_transformer_text(text), top_n)
    else:
        result["explanation"] = explain(model, cleaned, top_n)
    return result


def compare_models(text):
    """Classify one article with every loaded model and summarise agreement."""
    started = time.perf_counter()
    cleaned = _clean(text)
    cleaning_ms = _elapsed_ms(started)

    results = [
        _classify(MODELS[name], text, cleaned, name, cleaning_ms)
        for name in MODEL_NAMES
        if name in MODELS
    ]
    if not results:
        raise ModelUnavailableError("No models are loaded.")

    fake_votes = sum(r["prediction"] == "FAKE" for r in results)
    real_votes = len(results) - fake_votes

    if fake_votes == 0 or real_votes == 0:
        agreement = "unanimous"
    elif fake_votes != real_votes:
        agreement = "majority"
    else:
        agreement = "split"

    if fake_votes > real_votes:
        consensus = "FAKE"
    elif real_votes > fake_votes:
        consensus = "REAL"
    else:
        consensus = None

    return {
        "results": results,
        "agreement": agreement,
        "consensus": consensus,
        "fake_votes": fake_votes,
        "real_votes": real_votes,
        "mean_fake_probability": round(
            sum(r["fake_probability"] for r in results) / len(results), 4
        ),
        "unavailable_models": [n for n in MODEL_NAMES if n not in MODELS],
    }
