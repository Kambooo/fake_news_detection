"""BiLSTM classifier, the optional deep-learning model next to the TF-IDF
models and DistilBERT.

It is served only when PyTorch is installed (requirements-dl.txt) and the
trained weights exist in ml_models/bilstm/ (python -m train.train_lstm).
Without them the API runs without it and reports it as unavailable, like
DistilBERT.

Input: prepare_transformer_text(article) (dateline, boilerplate and URLs
removed; stopwords and word order kept), lowercased and split into words;
numbers become one <num> token. Only the first MAX_LENGTH words are read.
Words outside the vocabulary of the training split become <unk>.

Network: trainable word embeddings, one bidirectional LSTM layer, max- and
mean-pooling over the words, dropout and a linear layer to two logits.
Probabilities are softmax(logits / T), with the temperature T fitted on a
validation split during training (temperature scaling, as for DistilBERT).

Explanations use gradient x input on the word embeddings, of (FAKE logit -
REAL logit), summed per word over its occurrences; unknown words are left
out, since the model sees only <unk> for them. Like the other explanations,
these are statistical signals of the model, not a factual check.
"""

import json
import re
import threading

import numpy as np

from app.config import MODELS_DIR
from app.services.preprocessing import STOP_WORDS

LSTM_DIR = MODELS_DIR / "bilstm"
WEIGHTS_FILE = "model.pt"
VOCAB_FILE = "vocab.json"
CONFIG_FILE = "config.json"
MAX_LENGTH = 300
PAD, UNK, NUM = "<pad>", "<unk>", "<num>"
FAKE_LABEL = 1
METHOD = "gradient_x_input"

_TOKEN = re.compile(r"[a-z]+(?:'[a-z]+)?|\d+(?:[.,]\d+)*")


def tokenize(text):
    """Lowercased words; every number is NUM."""
    return [NUM if t[0].isdigit() else t for t in _TOKEN.findall(text.lower())]


def build_vocab(token_lists, max_size, min_count):
    """[PAD, UNK, words...]: the max_size most frequent words seen at least
    min_count times (ties in first-seen order, so the result is reproducible)."""
    counts = {}
    for tokens in token_lists:
        for token in tokens:
            counts[token] = counts.get(token, 0) + 1
    words = [w for w, c in sorted(counts.items(), key=lambda item: -item[1]) if c >= min_count]
    return [PAD, UNK] + [w for w in words if w not in (PAD, UNK)][:max_size]


def encode(tokens, index, max_length):
    """Token ids of the first max_length tokens; an empty text is one UNK."""
    ids = [index.get(t, 1) for t in tokens[:max_length]]
    return ids or [1]


def build_network(vocab_size, embedding_dim, hidden_size, dropout):
    """The BiLSTM as a torch module (imports torch, so call it only when the
    model is used)."""
    import torch
    from torch import nn

    class BiLstm(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
            self.lstm = nn.LSTM(embedding_dim, hidden_size, batch_first=True, bidirectional=True)
            self.dropout = nn.Dropout(dropout)
            self.out = nn.Linear(4 * hidden_size, 2)

        def forward(self, ids, lengths, embeddings=None):
            x = self.embedding(ids) if embeddings is None else embeddings
            packed = nn.utils.rnn.pack_padded_sequence(
                x, lengths.cpu(), batch_first=True, enforce_sorted=False
            )
            output, _ = self.lstm(packed)
            output, _ = nn.utils.rnn.pad_packed_sequence(output, batch_first=True, total_length=x.size(1))
            mask = (torch.arange(x.size(1), device=x.device)[None, :] < lengths[:, None].to(x.device))
            mask = mask.unsqueeze(-1)
            mean = (output * mask).sum(1) / lengths[:, None].to(x.device).clamp(min=1)
            maximum = output.masked_fill(~mask, -1e4).max(1).values
            return self.out(self.dropout(torch.cat([maximum, mean], dim=1)))

    return BiLstm()


class LstmClassifier:
    """Trained BiLSTM with temperature-scaled probabilities, behind the parts
    of the sklearn interface the rest of the code uses."""

    input_kind = "sequence"  # reads prepare_transformer_text, like DistilBERT
    classes_ = np.array([0, 1])  # 0 = REAL, 1 = FAKE, as in the TF-IDF models

    def __init__(self, network, vocab, temperature=1.0, max_length=MAX_LENGTH):
        import torch

        self.torch = torch
        self.network = network.eval()
        for parameter in self.network.parameters():
            parameter.requires_grad_(False)
        self.vocab = list(vocab)
        self.index = {word: i for i, word in enumerate(self.vocab)}
        self.temperature = float(temperature)
        self.max_length = int(max_length)
        self._explain_lock = threading.Lock()

    @property
    def device(self):
        return next(self.network.parameters()).device

    @classmethod
    def load(cls, path=LSTM_DIR, device=None):
        """Load trained weights; raises FileNotFoundError or ImportError."""
        if not (path / WEIGHTS_FILE).exists():
            raise FileNotFoundError(f"no trained weights in {path} (python -m train.train_lstm)")
        import torch

        config = json.loads((path / CONFIG_FILE).read_text(encoding="utf-8"))
        vocab = json.loads((path / VOCAB_FILE).read_text(encoding="utf-8"))
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        network = build_network(len(vocab), config["embedding_dim"], config["hidden_size"], config["dropout"])
        state = torch.load(path / WEIGHTS_FILE, map_location=device, weights_only=True)
        network.load_state_dict(state)
        return cls(network.to(device), vocab, config["temperature"], config["max_length"])

    def save(self, path=LSTM_DIR, info=None):
        """Write the weights, the vocabulary and config.json (network sizes,
        temperature, max_length, plus `info`) to path."""
        torch = self.torch
        path.mkdir(parents=True, exist_ok=True)
        state = {k: v.detach().cpu() for k, v in self.network.state_dict().items()}
        torch.save(state, path / WEIGHTS_FILE)
        (path / VOCAB_FILE).write_text(json.dumps(self.vocab), encoding="utf-8")
        config = {
            "temperature": self.temperature,
            "max_length": self.max_length,
            "embedding_dim": self.network.embedding.embedding_dim,
            "hidden_size": self.network.lstm.hidden_size,
            "dropout": self.network.dropout.p,
            "torch_version": torch.__version__,
            **(info or {}),
        }
        (path / CONFIG_FILE).write_text(json.dumps(config, indent=2), encoding="utf-8")

    def batch(self, texts):
        """(ids, lengths) tensors for a list of texts, padded with PAD."""
        torch = self.torch
        encoded = [encode(tokenize(t), self.index, self.max_length) for t in texts]
        lengths = torch.tensor([len(ids) for ids in encoded])
        ids = torch.zeros((len(encoded), int(lengths.max())), dtype=torch.long)
        for row, values in enumerate(encoded):
            ids[row, :len(values)] = torch.tensor(values)
        return ids.to(self.device), lengths

    def logits(self, texts, batch_size=256):
        """Raw (uncalibrated) logits, shape (n, 2)."""
        torch = self.torch
        texts = list(texts)
        chunks = []
        with torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                ids, lengths = self.batch(texts[start:start + batch_size])
                chunks.append(self.network(ids, lengths).float().cpu())
        return torch.cat(chunks).numpy() if chunks else np.zeros((0, 2))

    def predict_proba(self, texts):
        logits = self.logits(texts) / self.temperature
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        return exp / exp.sum(axis=1, keepdims=True)

    def explain(self, text, top_n=10):
        """{method, directional, terms} like explainer.explain, for one article."""
        torch = self.torch
        tokens = tokenize(text)[:self.max_length]
        ids, lengths = self.batch([text])
        embeddings = self.network.embedding(ids).detach().requires_grad_(True)
        # cuDNN computes LSTM gradients only in training mode. Only the LSTM
        # layer is switched: with one layer it has no dropout of its own, so
        # its output is unchanged, and the network's dropout stays off, also
        # for a prediction that runs at the same time in another request. The
        # lock keeps a concurrent explanation from switching it back early.
        with self._explain_lock:
            self.network.lstm.train()
            try:
                with torch.enable_grad():
                    logits = self.network(ids, lengths, embeddings=embeddings)[0]
                    (logits[FAKE_LABEL] - logits[1 - FAKE_LABEL]).backward()
            finally:
                self.network.lstm.eval()
        token_scores = (embeddings.grad * embeddings).sum(-1)[0].detach().float().cpu().numpy()

        term_scores = {}
        for token, score in zip(tokens, token_scores):
            known = token in self.index
            if known and token.isalpha() and len(token) > 1 and token not in STOP_WORDS:
                term_scores[token] = term_scores.get(token, 0.0) + float(score)

        ranked = sorted(term_scores.items(), key=lambda item: item[1])
        fake = [(t, s) for t, s in reversed(ranked[-top_n:]) if s > 0]
        real = [(t, s) for t, s in ranked[:top_n] if s < 0]
        terms = [
            {"term": t, "weight": round(s, 5), "direction": "FAKE"} for t, s in fake
        ] + [
            {"term": t, "weight": round(s, 5), "direction": "REAL"} for t, s in real
        ]
        return {"method": METHOD, "directional": True, "terms": terms}
