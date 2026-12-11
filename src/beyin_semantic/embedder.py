"""ONNX FastEmbed wrapper with graceful FTS-only fallback and vector math helpers."""

from __future__ import annotations

import array
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover - fallback active in minimal Python envs
    np = None

DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class Embedder(Protocol):
    model_name: str

    def embed_passages(self, texts: Sequence[str]) -> list[bytes]:
        ...

    def embed_query(self, query: str) -> bytes:
        ...


def normalize_vector(vec: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(float(x) * float(x) for x in vec))
    if norm <= 1e-12:
        return [0.0 for _ in vec]
    return [float(x) / norm for x in vec]


def pack_f32(vec: Sequence[float]) -> bytes:
    if np is not None:
        arr = np.asarray(vec, dtype=np.float32)
        norm = float(np.linalg.norm(arr))
        if norm > 1e-12:
            arr = arr / norm
        return arr.tobytes()
    normed = normalize_vector(vec)
    arr_py = array.array("f", normed)
    return arr_py.tobytes()


def unpack_f32(blob: bytes) -> list[float]:
    arr_py = array.array("f")
    arr_py.frombytes(blob)
    return list(arr_py)


def batch_cosine_similarity(query_blob: bytes, doc_blobs: Sequence[bytes]) -> list[float]:
    """Compute cosine similarity between a unit-normalized query vector and stored blobs."""
    if not doc_blobs:
        return []

    if np is not None:
        q = np.frombuffer(query_blob, dtype=np.float32)
        dim = q.shape[0]
        if dim == 0:
            return [0.0] * len(doc_blobs)
        valid_indices = [i for i, b in enumerate(doc_blobs) if len(b) == len(query_blob)]
        scores = [0.0] * len(doc_blobs)
        if valid_indices:
            mat = np.vstack([np.frombuffer(doc_blobs[i], dtype=np.float32) for i in valid_indices])
            sims = mat @ q
            for idx, sim in zip(valid_indices, sims.tolist()):
                scores[idx] = float(sim)
        return scores

    q_vec = unpack_f32(query_blob)
    q_dim = len(q_vec)
    scores_py: list[float] = []
    for blob in doc_blobs:
        d_vec = unpack_f32(blob)
        if len(d_vec) != q_dim:
            scores_py.append(0.0)
        else:
            scores_py.append(sum(a * b for a, b in zip(q_vec, d_vec)))
    return scores_py


def default_min_cosine_for_model(model_name: str) -> float:
    """Choose a model-appropriate baseline cosine threshold for out-of-domain abstention."""
    low = (model_name or "").lower()
    if "multilingual-e5" in low or "e5-" in low:
        return 0.74
    if "bge-m3" in low:
        return 0.38
    return 0.32


@dataclass
class FastEmbedder:
    model_name: str
    cache_dir: str | None = None
    local_files_only: bool = False

    def __post_init__(self) -> None:
        from fastembed import TextEmbedding  # type: ignore

        if self.model_name == "intfloat/multilingual-e5-small":
            supported = {
                m.get("model") for m in TextEmbedding.list_supported_models() if isinstance(m, dict)
            }
            if self.model_name not in supported:
                from fastembed.common.model_description import ModelSource, PoolingType  # type: ignore

                TextEmbedding.add_custom_model(
                    model="intfloat/multilingual-e5-small",
                    pooling=PoolingType.MEAN,
                    normalization=True,
                    sources=ModelSource(hf="intfloat/multilingual-e5-small"),
                    dim=384,
                    model_file="onnx/model.onnx",
                )

        kwargs: dict[str, object] = {"model_name": self.model_name}
        if self.cache_dir:
            kwargs["cache_dir"] = self.cache_dir
        if self.local_files_only:
            kwargs["local_files_only"] = True
        # No retry without local_files_only on TypeError: that retry could download the model.
        self._model = TextEmbedding(**kwargs)

    def embed_passages(self, texts: Sequence[str]) -> list[bytes]:
        if not texts:
            return []
        if hasattr(self._model, "passage_embed"):
            vectors = list(self._model.passage_embed(list(texts)))
        else:
            vectors = list(self._model.embed(list(texts)))
        return [pack_f32(v.tolist() if hasattr(v, "tolist") else list(v)) for v in vectors]

    def embed_query(self, query: str) -> bytes:
        if hasattr(self._model, "query_embed"):
            vectors = list(self._model.query_embed([query]))
        else:
            vectors = list(self._model.embed([query]))
        vec = vectors[0]
        return pack_f32(vec.tolist() if hasattr(vec, "tolist") else list(vec))


def load_embedder(
    model_name: str | None = None,
    *,
    fts_only: bool = False,
    local_files_only: bool = False,
    cache_dir: str | None = None,
) -> tuple[Embedder | None, str | None]:
    """Load FastEmbedder if available and enabled; otherwise return (None, reason)."""
    if fts_only or os.environ.get("BEYIN_SEM_FTS_ONLY", "").strip() in {"1", "true", "yes"}:
        return None, "fts_only_requested"

    chosen_model = model_name or os.environ.get("BEYIN_SEM_MODEL") or DEFAULT_MODEL
    chosen_cache = cache_dir or os.environ.get("FASTEMBED_CACHE_PATH") or str(Path.home() / ".cache" / "fastembed")
    Path(chosen_cache).mkdir(parents=True, exist_ok=True)
    try:
        embedder = FastEmbedder(
            model_name=chosen_model,
            cache_dir=chosen_cache,
            local_files_only=local_files_only,
        )
        return embedder, None
    except ImportError as exc:
        return None, f"fastembed_unavailable:{exc}"
    except Exception as exc:
        return None, f"embedder_init_failed:{type(exc).__name__}:{exc}"
