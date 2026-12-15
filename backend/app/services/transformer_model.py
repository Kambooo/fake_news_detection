"""DistilBERT classifier, the optional fifth model.

It is served only when PyTorch and transformers are installed
(requirements-dl.txt) and the fine-tuned weights exist in ml_models/distilbert/
(python -m train.train_distilbert). Without them the API runs with the four
TF-IDF models and reports DistilBERT as unavailable.

TransformerClassifier mimics the parts of the sklearn interface the rest of
the code uses (classes_, predict_proba), so training evaluation and the API
treat it like the other models. Its input is prepare_transformer_text(article)
instead of clean_text(article). Only the first MAX_LENGTH tokens are read.

Probabilities are softmax(logits / T); the temperature T is fitted on a
validation split during training, so they are calibrated like the other
models' probabilities.

Explanations use gradient x input: for every token, the gradient of
(FAKE logit - REAL logit) with respect to its embedding, multiplied by the
embedding and summed. Token scores are summed per word, and over repeated
occurrences of a word. Positive scores push towards FAKE, negative towards
REAL. Like the TF-IDF explanations, these are statistical signals of the
model, not a factual check, and gradient x input is an approximation of each
word's effect, not an exact decomposition.
"""

import json
import re

import numpy as np

from app.config import MODELS_DIR
from app.services.preprocessing import STOP_WORDS

TRANSFORMER_DIR = MODELS_DIR / "distilbert"
CALIBRATION_FILE = "calibration.json"
MAX_LENGTH = 256
FAKE_LABEL = 1
METHOD = "gradient_x_input"

_WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")


class TransformerClassifier:
    """Fine-tuned DistilBERT with temperature-scaled probabilities."""

    input_kind = "transformer"
    classes_ = np.array([0, 1])  # 0 = REAL, 1 = FAKE, as in the TF-IDF models

    def __init__(self, model, tokenizer, temperature=1.0, max_length=MAX_LENGTH):
        import torch

        self.torch = torch
        self.model = model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.tokenizer = tokenizer
        self.temperature = float(temperature)
        self.max_length = int(max_length)

    @property
    def device(self):
        return next(self.model.parameters()).device

    @classmethod
    def load(cls, path=TRANSFORMER_DIR, device=None):
        """Load fine-tuned weights; raises FileNotFoundError or ImportError."""
        if not (path / "config.json").exists():
            raise FileNotFoundError(
                f"no fine-tuned weights in {path} (python -m train.train_distilbert)"
            )
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        calibration = json.loads((path / CALIBRATION_FILE).read_text(encoding="utf-8"))
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model = AutoModelForSequenceClassification.from_pretrained(path).to(device)
        tokenizer = AutoTokenizer.from_pretrained(path)
        return cls(
            model,
            tokenizer,
            temperature=calibration["temperature"],
            max_length=calibration.get("max_length", MAX_LENGTH),
        )

    def _encode(self, texts):
        return self.tokenizer(
            list(texts),
            truncation=True,
            max_length=self.max_length,
            padding=True,
            return_tensors="pt",
        ).to(self.device)

    def logits(self, texts, batch_size=64):
        """Raw (uncalibrated) logits, shape (n, 2)."""
        torch = self.torch
        texts = list(texts)
        chunks = []
        with torch.inference_mode():  # fp32: fp16 is slower on GPUs without tensor cores
            for start in range(0, len(texts), batch_size):
                batch = self._encode(texts[start:start + batch_size])
                chunks.append(self.model(**batch).logits.float().cpu())
        return torch.cat(chunks).numpy() if chunks else np.zeros((0, 2))

    def predict_proba(self, texts):
        logits = self.logits(texts) / self.temperature
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        return exp / exp.sum(axis=1, keepdims=True)

    def explain(self, text, top_n=10):
        """{method, directional, terms} like explainer.explain, for one article."""
        torch = self.torch
        encoding = self.tokenizer(
            text, truncation=True, max_length=self.max_length, return_tensors="pt"
        )
        word_ids = encoding.word_ids(0)
        offsets = [
            encoding.token_to_chars(0, i) if w is not None else None
            for i, w in enumerate(word_ids)
        ]
        encoding = encoding.to(self.device)

        embeddings = self.model.get_input_embeddings()(encoding["input_ids"])
        embeddings = embeddings.detach().requires_grad_(True)
        with torch.enable_grad():
            logits = self.model(
                inputs_embeds=embeddings, attention_mask=encoding["attention_mask"]
            ).logits[0]
            (logits[FAKE_LABEL] - logits[1 - FAKE_LABEL]).backward()
        token_scores = (embeddings.grad * embeddings).sum(-1)[0].detach().float().cpu().numpy()

        # tokens -> words (word pieces share a word id) -> lowercase terms
        word_scores, word_spans = {}, {}
        for i, word in enumerate(word_ids):
            if word is None:
                continue
            word_scores[word] = word_scores.get(word, 0.0) + float(token_scores[i])
            start, end = offsets[i]
            first = word_spans.get(word, (start, end))
            word_spans[word] = (first[0], end)

        term_scores = {}
        for word, score in word_scores.items():
            start, end = word_spans[word]
            term = text[start:end].lower()
            if _WORD.fullmatch(term) and len(term) > 1 and term not in STOP_WORDS:
                term_scores[term] = term_scores.get(term, 0.0) + score

        ranked = sorted(term_scores.items(), key=lambda item: item[1])
        fake = [(t, s) for t, s in reversed(ranked[-top_n:]) if s > 0]
        real = [(t, s) for t, s in ranked[:top_n] if s < 0]
        terms = [
            {"term": t, "weight": round(s, 5), "direction": "FAKE"} for t, s in fake
        ] + [
            {"term": t, "weight": round(s, 5), "direction": "REAL"} for t, s in real
        ]
        return {"method": METHOD, "directional": True, "terms": terms}
