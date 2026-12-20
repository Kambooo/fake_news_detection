"""The two models of the claim check.

**NLI model** (default ``MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli``, MIT;
trained on MultiNLI, FEVER-NLI and ANLI): reads (premise =
evidence passage, hypothesis = claim) and gives P(entailment), P(neutral) and
P(contradiction). The label order is read from the model's config, never
assumed: this model uses 0 = entailment, 1 = neutral, 2 = contradiction, the
``cross-encoder/nli-deberta-v3-*`` models 0 = contradiction, 1 = entailment,
2 = neutral.

**Sentence embedder** (``sentence-transformers/all-MiniLM-L6-v2``, Apache 2.0):
ranks evidence passages by cosine similarity to the claim. Mean of the token
embeddings, L2-normalised, as its model card describes; it is loaded with
transformers, so the sentence-transformers package is not needed.

Both are downloaded once, pinned to a revision, by
``python -m data.download_claim_models`` into ``ml_models/nli/`` and
``ml_models/embedder/`` (git- and docker-ignored); the API never downloads
anything. torch and transformers are imported only inside load(). The NLI
weights are stored in half precision and loaded as float32, because the
GTX 1660 and CPUs are slow in half precision.
"""

import json

import numpy as np

from app.services.claims import config

LABELS = ("entailment", "neutral", "contradiction")
SOURCE_FILE = "source.json"  # repo, revision and licence, written by the download script
EMBEDDER_MAX_LENGTH = 256  # tokens; the length all-MiniLM-L6-v2 was trained with


def _device(torch, device=None):
    device = device or config.DEVICE
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def describe(path):
    """'repo@revision' from the download script's source.json, else the folder name."""
    try:
        source = json.loads((path / SOURCE_FILE).read_text(encoding="utf-8"))
        return f"{source['repo']}@{source['revision'][:7]}"
    except (OSError, ValueError, KeyError, TypeError):
        return path.name


def label_order(id2label):
    """Output column of each of LABELS, from the model config's id2label."""
    names = {int(i): str(name).lower() for i, name in id2label.items()}
    order = []
    for label in LABELS:
        matches = [i for i, name in names.items() if name.startswith(label[:7])]
        if len(matches) != 1:
            raise ValueError(f"no unique '{label}' label in the model config: {id2label}")
        order.append(matches[0])
    return order


def _require(path, what):
    if not (path / "config.json").exists():
        raise FileNotFoundError(
            f"no {what} in {path} (python -m data.download_claim_models)"
        )


class NliModel:
    def __init__(self, model, tokenizer, name):
        import torch

        self.torch = torch
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.order = label_order(model.config.id2label)
        self.name = name

    @property
    def device(self):
        return next(self.model.parameters()).device

    @classmethod
    def load(cls, path=None, device=None):
        """Raises FileNotFoundError without weights, ImportError without torch."""
        path = path or config.NLI_DIR
        _require(path, "NLI model")
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        model = AutoModelForSequenceClassification.from_pretrained(path, dtype=torch.float32)
        return cls(model.to(_device(torch, device)), AutoTokenizer.from_pretrained(path), describe(path))

    def score(self, pairs, batch_size=None):
        """P(entailment, neutral, contradiction) per (premise, hypothesis); shape (n, 3)."""
        torch = self.torch
        pairs = list(pairs)
        if not pairs:
            return np.zeros((0, 3))
        batch_size = batch_size or config.NLI_BATCH_SIZE
        chunks = []
        with torch.inference_mode():
            for start in range(0, len(pairs), batch_size):
                batch = pairs[start:start + batch_size]
                encoded = self.tokenizer(
                    [premise for premise, _ in batch],
                    [hypothesis for _, hypothesis in batch],
                    truncation=True,
                    max_length=config.NLI_MAX_LENGTH,
                    padding=True,
                    return_tensors="pt",
                ).to(self.device)
                logits = self.model(**encoded).logits.float()
                chunks.append(torch.softmax(logits, dim=-1).cpu().numpy())
        return np.concatenate(chunks)[:, self.order]


class Embedder:
    def __init__(self, model, tokenizer, name):
        import torch

        self.torch = torch
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.name = name

    @property
    def device(self):
        return next(self.model.parameters()).device

    @classmethod
    def load(cls, path=None, device=None):
        path = path or config.EMBEDDER_DIR
        _require(path, "sentence embedder")
        import torch
        from transformers import AutoModel, AutoTokenizer

        model = AutoModel.from_pretrained(path, dtype=torch.float32)
        return cls(model.to(_device(torch, device)), AutoTokenizer.from_pretrained(path), describe(path))

    def encode(self, texts, batch_size=64):
        """L2-normalised sentence embeddings, shape (n, dimensions)."""
        torch = self.torch
        texts = list(texts)
        chunks = []
        with torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                encoded = self.tokenizer(
                    texts[start:start + batch_size],
                    truncation=True,
                    max_length=EMBEDDER_MAX_LENGTH,
                    padding=True,
                    return_tensors="pt",
                ).to(self.device)
                hidden = self.model(**encoded).last_hidden_state
                mask = encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
                chunks.append(torch.nn.functional.normalize(pooled, dim=1).cpu().numpy())
        return np.concatenate(chunks) if chunks else np.zeros((0, 0))
