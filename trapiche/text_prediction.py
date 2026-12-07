# Copyright 2026 EMBL - European Bioinformatics Institute
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Multi-label text classifier utilities for biome prediction.

Provides pure functions for BERT-based inference and a small CLI. Features:
- Automatic device selection (CUDA if available, else CPU).
- Lazy model loading via Hugging Face.
- Optional sentence splitting (spaCy/NLTK/fallback).
- Optional per-class thresholds when class_thresholds.json is present.
"""

from __future__ import annotations

import importlib
import json
import logging
import os
from collections.abc import Mapping, Sequence
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import numpy as np

from .utils import _get_hf_model_path, load_biome_herarchy_dict, shared_asset_params

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .config import TaxonomyToVectorParams

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------
# Device selection and model loading
# ---------------------------------------------------------------------
def choose_device(device: str | None = None) -> str:
    """Return the best available device string.

    If a specific device is provided, it's returned unchanged. Otherwise, this
    function selects CUDA when available, else CPU.
    """
    if device:
        return str(device)
    # Lazily import torch only when needed for CUDA check
    try:
        torch = importlib.import_module("torch")  # type: ignore
        if getattr(torch, "cuda", None) and torch.cuda.is_available():
            return "cuda"
    except Exception:  # pragma: no cover - conservative
        pass
    return "cpu"


def _torch_gpu_memory_fraction() -> float | None:
    """Read ``TRAPICHE_TORCH_GPU_MEMORY_FRACTION`` from the environment.

    Returns:
        float | None: Fraction in ``(0, 1]``, or None when unset/empty.

    Raises:
        ValueError: If the value is not a number in ``(0, 1]``.
    """
    raw = os.environ.get("TRAPICHE_TORCH_GPU_MEMORY_FRACTION")
    if not raw:
        return None
    try:
        fraction = float(raw)
    except ValueError as e:
        raise ValueError(
            f"TRAPICHE_TORCH_GPU_MEMORY_FRACTION must be a number in (0, 1] (got {raw!r})"
        ) from e
    if not 0.0 < fraction <= 1.0:
        raise ValueError(f"TRAPICHE_TORCH_GPU_MEMORY_FRACTION must be in (0, 1] (got {raw!r})")
    return fraction


@lru_cache(maxsize=2)
def load_text_model(
    model_name: str,
    model_version: str,
    device: str | None = None,
    local_model_dir: str | None = None,
) -> tuple[Any, Any, Mapping[int, str], Any, Mapping[str, float]]:
    """Load tokenizer, config, model, and thresholds (cached).

    Args:
        model_name: HF model repo.
        model_version: Semantic version or tag.
        device: Preferred device (e.g. 'cpu', 'cuda').
        local_model_dir: Optional local directory to resolve assets from
            instead of downloading from Hugging Face Hub (see
            :func:`trapiche.utils._get_hf_model_path`).

    Returns:
        tuple: (tokenizer, config, id2label, model, thresholds).
    """
    dev = choose_device(device)
    # Validate the optional GPU memory cap up front so a bad value fails before
    # the (expensive) weight download/read below.
    gpu_memory_fraction = _torch_gpu_memory_fraction() if dev.startswith("cuda") else None

    vocab_path = _get_hf_model_path(model_name, model_version, "vocab_*.txt", local_model_dir)
    config_path = _get_hf_model_path(model_name, model_version, "config_*.json", local_model_dir)
    model_weights_path = _get_hf_model_path(
        model_name, model_version, "model_*.safetensors", local_model_dir
    )

    # Lazy imports for transformers and safetensors
    transformers = importlib.import_module("transformers")  # type: ignore
    safetensors_torch = importlib.import_module("safetensors.torch")  # type: ignore

    BertTokenizerFast = transformers.BertTokenizerFast
    BertConfig = transformers.BertConfig
    BertForSequenceClassification = transformers.BertForSequenceClassification
    load_file = safetensors_torch.load_file

    tokenizer = BertTokenizerFast(
        vocab_file=vocab_path,
    )

    config = BertConfig.from_json_file(config_path)

    id2label = {int(k): v for k, v in config.id2label.items()}

    model = BertForSequenceClassification(config)

    state_dict = load_file(model_weights_path)
    model.load_state_dict(state_dict, strict=False)

    torch = importlib.import_module("torch")  # type: ignore
    if gpu_memory_fraction is not None:
        # Optionally limit how much GPU memory this process can use.
        torch.cuda.set_per_process_memory_fraction(gpu_memory_fraction)
    model.to(dev)
    model.eval()

    thresholds = _load_thresholds_multi_path(model_name, tokenizer, model)
    return tokenizer, config, id2label, model, thresholds


def _load_thresholds_multi_path(
    model_path: str,
    tokenizer: Any | None = None,
    model: Any | None = None,
) -> Mapping[str, float]:
    """Locate class_thresholds.json near resolved model files if present."""
    candidates: list[str] = []
    if os.path.isdir(model_path):
        candidates.append(model_path)
    for obj in (tokenizer, getattr(model, "config", None), model):
        if obj is None:
            continue
        p = getattr(obj, "name_or_path", None) or getattr(obj, "_name_or_path", None)
        if isinstance(p, str) and os.path.isdir(p):
            candidates.append(p)

    for base in candidates:
        path = os.path.join(base, "class_thresholds.json")
        if os.path.exists(path):
            try:
                with open(path, encoding="utf-8") as f:
                    data = json.load(f)
                    if isinstance(data, dict):
                        # Ensure numeric floats
                        return {str(k): float(v) for k, v in data.items()}
            except Exception:
                continue
    return {}


# ---------------------------------------------------------------------
# Text utilities
# ---------------------------------------------------------------------
_NLP = None  # module-level cache for spaCy model


def _get_nlp():  # pragma: no cover - optional path
    global _NLP
    if _NLP is not None:
        return _NLP
    try:  # optional dependency
        import spacy  # type: ignore
    except Exception:
        _NLP = None
        return None
    # Try SciSpaCy first then general English
    for model_name in ("en_core_sci_sm", "en_core_web_sm"):
        try:
            _NLP = spacy.load(model_name)  # type: ignore
            break
        except Exception:
            try:
                spacy.cli.download(model_name)  # type: ignore
                _NLP = spacy.load(model_name)  # type: ignore
                break
            except Exception:
                continue
    return _NLP


def _split_sentences(text: str) -> list[str]:
    """Split text into sentences using spaCy/NLTK/fallback.

    Args:
        text: Input text.

    Returns:
        list[str]: Sentence strings (non-empty, stripped).
    """
    nlp = _get_nlp()
    if nlp is not None:
        try:
            return [s.text.strip() for s in nlp(text).sents if s.text.strip()]
        except Exception:
            pass
    # Fallbacks
    try:  # nltk fallback
        import nltk  # type: ignore
        from nltk.tokenize import sent_tokenize  # type: ignore

        nltk.download("punkt", quiet=True)  # idempotent
        return [s.strip() for s in sent_tokenize(text) if s.strip()]
    except Exception:
        return [s.strip() for s in text.split(".") if s.strip()]


# ---------------------------------------------------------------------
# ---------------------------------------------------------------------
def predict_probability(
    texts: Sequence[str] | str,
    model_name: str,
    model_version: str,
    device: str | None = None,
    max_length: int = 256,
    batch_size: int = 8,
    local_model_dir: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-class probabilities for one or many texts.

    Args:
        texts: Text or list of texts.
        model_name: HF model repo.
        model_version: Semantic version or tag.
        device: Preferred device.
        max_length: Maximum token length.
        batch_size: Maximum number of texts processed per inference batch.
        local_model_dir: Optional local directory to resolve the model from
            instead of downloading from Hugging Face Hub.

    Returns:
        np.ndarray: Array of shape (n_samples, n_classes).
    """
    if isinstance(texts, str):  # type: ignore
        texts = [texts]  # type: ignore
    tokenizer, _config, _id2label, model, _thresholds = load_text_model(
        model_name, model_version, device, local_model_dir
    )
    dev = choose_device(device)
    torch = importlib.import_module("torch")  # type: ignore
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero")

    sigmoid_batches = []
    softmax_batches = []
    texts_list = list(texts)
    if not texts_list:
        n_classes = int(getattr(getattr(model, "config", None), "num_labels", 0))
        empty = np.empty((0, n_classes), dtype=np.float32)
        return empty, empty.copy()
    # Bound activation memory while still amortising tokenisation and model-call
    # overhead; callers can increase ``batch_size`` when their hardware allows it.
    for start in range(0, len(texts_list), batch_size):
        enc = tokenizer(
            texts_list[start : start + batch_size],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        enc = {k: v.to(dev) for k, v in enc.items()}
        with torch.no_grad():
            out = model(**enc)
            logits = out.logits  # (n_samples, n_classes)
            sigmoid_batches.append(torch.sigmoid(logits).cpu().numpy())
            softmax_batches.append(torch.softmax(logits, dim=1).cpu().numpy())
        del enc, out, logits
    return np.vstack(sigmoid_batches), np.vstack(softmax_batches)


def probabilities_to_mask(
    probs: np.ndarray,
    id2label: Mapping[int, str],
    thresholds: Mapping[str, float],
    rule: str | float | int = 0.01,
) -> np.ndarray:
    """Convert probabilities into a binary selection mask.

    Supports numeric thresholds, 'max', and 'top-N' rules.

    Args:
        probs: Array of shape (n_samples, n_classes).
        id2label: Index to label mapping.
        thresholds: Optional per-class threshold map.
        rule: Float/int threshold, 'max', or 'top-N'.

    Returns:
        np.ndarray: Binary mask with same shape as probs.
    """
    n_samples, n_classes = probs.shape
    mask = np.zeros_like(probs, dtype=int)

    # Build per-class thresholds (if numeric rule)
    per_class = None
    if isinstance(rule, int | float):
        per_class = [
            thresholds.get(id2label.get(i, f"label_{i}"), float(rule)) for i in range(n_classes)
        ]

    for i, row in enumerate(probs):
        if rule == "max":
            mask[i, int(np.argmax(row))] = 1
        elif isinstance(rule, str) and rule.startswith("top-"):
            try:
                top_n = int(rule.split("-")[1])
            except ValueError as e:  # pragma: no cover - defensive
                raise ValueError("Invalid top-N rule format: use 'top-N'.") from e
            top_idx = np.argsort(row)[::-1][:top_n]
            mask[i, top_idx] = 1
        elif per_class is not None:
            for j, p in enumerate(row):
                if p >= per_class[j]:
                    mask[i, j] = 1
        else:  # pragma: no cover - unexpected
            raise ValueError("Unsupported threshold rule.")
    return mask


def predict(
    texts: Sequence[str] | str,
    model_name: str,
    model_version: str,
    device: str | None = None,
    max_length: int = 256,
    threshold_rule: str | float | int = 0.01,
    split_sentences: bool = False,
    batch_size: int = 8,
    local_model_dir: str | None = None,
    vector_params: TaxonomyToVectorParams | None = None,
) -> list[dict[str, float]]:
    """Predict labels for input texts.

    Args:
        texts: Text or list of texts.
        model_name: HF model repo.
        model_version: Semantic version or tag.
        device: Preferred device.
        max_length: Maximum token length.
        threshold_rule: Selection rule for probabilities.
        split_sentences: If True, aggregate over sentences using max.
        batch_size: Maximum number of texts per inference batch.
        local_model_dir: Optional local directory to resolve the model from
            instead of downloading from Hugging Face Hub.
        vector_params: Optional `TaxonomyToVectorParams` selecting the
            vectorizer repo that hosts the shared biome hierarchy asset
            (needed for fully offline use); defaults to the environment.

    Returns:
        list[list[str]]: Predicted labels per text.
    """
    texts_list = [texts] if isinstance(texts, str) else list(texts)
    tokenizer, _config, id2label, _model, thresholds = load_text_model(
        model_name, model_version, device, local_model_dir
    )
    # Unused tokenizer variable purposefully retained to ensure cache priming above
    _ = tokenizer  # pragma: no cover

    gold_to_ammend_map, _ = load_biome_herarchy_dict(*shared_asset_params(vector_params))

    if split_sentences:
        agg = []
        agg_softmax = []
        for t in texts_list:
            parts = _split_sentences(t)
            parts.append(t)  # include full context
            p, p_softmax = predict_probability(
                parts,
                model_name=model_name,
                model_version=model_version,
                device=device,
                max_length=max_length,
                batch_size=batch_size,
                local_model_dir=local_model_dir,
            )
            agg.append(p.max(axis=0))
            agg_softmax.append(p_softmax.max(axis=0))
        probs = np.vstack(agg) if agg else np.zeros((0, len(id2label)))
        softmax_probs = np.vstack(agg_softmax) if agg_softmax else np.zeros((0, len(id2label)))
    else:
        probs, softmax_probs = predict_probability(
            texts_list,
            model_name=model_name,
            model_version=model_version,
            device=device,
            max_length=max_length,
            batch_size=batch_size,
            local_model_dir=local_model_dir,
        )

    mask = probabilities_to_mask(
        probs, id2label=id2label, thresholds=thresholds, rule=threshold_rule
    )

    predictions: list[dict[str, float]] = []
    for ind, row in enumerate(mask):
        # if the mask did not select any label, select the max one
        if sum(row) == 0:
            max_ind = int(np.argmax(probs[ind]))
            row[max_ind] = 1
        gold_labels = [str(id2label.get(i, f"label_{i}")) for i, v in enumerate(row) if v == 1]
        # keep softmax probs so that when multisource prediction is unambiguated it has multiclass like probability
        _probs = [float(probs[ind][i]) for i, v in enumerate(row) if v == 1]
        labels = [
            gold_to_ammend_map.get(label, label) for label in gold_labels
        ]  # amended biome ontology
        _predicted = dict(zip(labels, _probs, strict=False))
        predictions.append(_predicted)
    return predictions
