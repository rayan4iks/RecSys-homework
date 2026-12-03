"""Two-Tower retrieval model implemented from scratch in NumPy.

Architecture (the same idea as YouTube / Pinterest / TikTok candidate generation):

    user tower : mean of "history" item embeddings -> dense layer -> L2 norm
    item tower : item-id embedding + mean genre embedding -> dense layer -> L2 norm

Both towers output unit vectors in the same space; relevance = dot product (cosine).
Training uses an *in-batch sampled softmax*: for a batch of (history, next liked item)
pairs, the other items of the batch act as negatives. Gradients are written by hand,
so the project needs no deep-learning framework (no PyTorch / TensorFlow install).

Because the user tower is built only from the history, the model can score a user it
has never seen (an API request with a few liked movies) without retraining.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .base import Recommender
from .data import LIKE_THRESHOLD, Dataset


def _l2norm(u: np.ndarray, eps: float = 1e-8):
    norm = np.sqrt((u * u).sum(axis=1, keepdims=True)) + eps
    return u / norm, norm


def _l2norm_backward(dz: np.ndarray, z: np.ndarray, norm: np.ndarray) -> np.ndarray:
    return (dz - z * (dz * z).sum(axis=1, keepdims=True)) / norm


class _Adam:
    def __init__(self, params: dict[str, np.ndarray], lr: float, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps, self.t = lr, b1, b2, eps, 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, params: dict[str, np.ndarray], grads: dict[str, np.ndarray]) -> None:
        self.t += 1
        for k, g in grads.items():
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g * g
            mh = self.m[k] / (1 - self.b1 ** self.t)
            vh = self.v[k] / (1 - self.b2 ** self.t)
            params[k] -= self.lr * mh / (np.sqrt(vh) + self.eps)


class TwoTowerRecommender(Recommender):
    name = "two_tower"

    def __init__(self, dim: int = 32, max_history: int = 20, temperature: float = 0.2,
                 lr: float = 0.01, batch_size: int = 512, epochs: int = 10,
                 logq_correction: float = 0.5, seed: int = 0,
                 dtype=np.float32, verbose: bool = False):
        self.dim = dim
        self.max_history = max_history
        self.temperature = temperature
        self.lr = lr
        self.batch_size = batch_size
        self.epochs = epochs
        self.logq_correction = logq_correction  # 0 = off, 1 = full popularity correction
        self.seed = seed
        self.dtype = dtype
        self.verbose = verbose
        self.loss_history: list[float] = []
        self.params: dict[str, np.ndarray] = {}

    # ------------------------------------------------------------------ setup
    def _setup(self, ds: Dataset, init_params: bool = True) -> None:
        self.n_items = ds.n_items
        self.pad = self.n_items  # index used for padding the history
        vocab = {g: i for i, g in enumerate(ds.all_genres)}
        gm = np.zeros((ds.n_items, len(vocab)), dtype=self.dtype)
        for i, gs in enumerate(ds.genres):
            for g in gs:
                gm[i, vocab[g]] = 1.0
        gm /= np.maximum(gm.sum(axis=1, keepdims=True), 1.0)
        self.genre_w = gm
        if not init_params:
            return
        rng = np.random.default_rng(self.seed)
        d, dt = self.dim, self.dtype
        eh = rng.normal(0, 0.1, (self.n_items + 1, d)).astype(dt)
        eh[self.pad] = 0.0
        self.params = {
            "Eh": eh,
            "Wu": (np.eye(d) + rng.normal(0, 0.01, (d, d))).astype(dt),
            "Ei": rng.normal(0, 0.1, (self.n_items, d)).astype(dt),
            "Gg": rng.normal(0, 0.1, (gm.shape[1], d)).astype(dt),
            "Wi": (np.eye(d) + rng.normal(0, 0.01, (d, d))).astype(dt),
        }

    # ---------------------------------------------------------------- towers
    def _user_forward(self, hist: np.ndarray):
        p = self.params
        mask = (hist != self.pad).astype(self.dtype)
        cnt = np.maximum(mask.sum(axis=1), 1.0).astype(self.dtype)
        raw = (p["Eh"][hist] * mask[..., None]).sum(axis=1) / cnt[:, None]
        z, norm = _l2norm(raw @ p["Wu"])
        return z, (hist, mask, cnt, raw, z, norm)

    def _item_forward(self, items: np.ndarray):
        p = self.params
        gen = self.genre_w[items]
        raw = p["Ei"][items] + gen @ p["Gg"]
        z, norm = _l2norm(raw @ p["Wi"])
        return z, (items, gen, raw, z, norm)

    # ----------------------------------------------------------- loss + grads
    def loss_and_grads(self, hist: np.ndarray, items: np.ndarray,
                       log_q: np.ndarray | None = None):
        """In-batch sampled-softmax loss and analytic gradients for every parameter."""
        p = self.params
        zu, cu = self._user_forward(hist)
        zv, ci = self._item_forward(items)
        b = len(items)

        logits = (zu @ zv.T) / self.temperature
        if log_q is not None:
            logits = logits - log_q[None, :]
        dup = (items[:, None] == items[None, :]) & ~np.eye(b, dtype=bool)
        logits = np.where(dup, -1e9, logits)  # same movie twice in a batch is not a negative

        logits = logits - logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)
        loss = float(-np.log(probs[np.arange(b), np.arange(b)] + 1e-12).mean())

        dlogits = probs.copy()
        dlogits[np.arange(b), np.arange(b)] -= 1.0
        dlogits /= b
        dzu = (dlogits @ zv) / self.temperature
        dzv = (dlogits.T @ zu) / self.temperature

        grads = {k: np.zeros_like(v) for k, v in p.items()}
        # user tower
        hist_, mask, cnt, raw_u, z_u, norm_u = cu
        du = _l2norm_backward(dzu, z_u, norm_u)
        grads["Wu"] = raw_u.T @ du
        draw_u = du @ p["Wu"].T
        np.add.at(grads["Eh"], hist_, (draw_u / cnt[:, None])[:, None, :] * mask[..., None])
        # item tower
        items_, gen, raw_i, z_i, norm_i = ci
        dv = _l2norm_backward(dzv, z_i, norm_i)
        grads["Wi"] = raw_i.T @ dv
        draw_i = dv @ p["Wi"].T
        np.add.at(grads["Ei"], items_, draw_i)
        grads["Gg"] = gen.T @ draw_i
        return loss, grads

    # --------------------------------------------------------------- training
    def _build_examples(self, ds: Dataset):
        """(history window, next liked item) pairs, ordered chronologically per user."""
        h = self.max_history
        hists, targets = [], []
        for _, items, ratings in ds.iter_users():
            liked = items[ratings >= LIKE_THRESHOLD]
            k = len(liked)
            if k < 2:
                continue
            padded = np.concatenate([np.full(h, self.pad, dtype=np.int64), liked.astype(np.int64)])
            windows = np.lib.stride_tricks.sliding_window_view(padded, h)[1:k]
            hists.append(windows)
            targets.append(liked[1:])
        if not hists:
            return np.zeros((0, h), dtype=np.int64), np.zeros(0, dtype=np.int64)
        return np.concatenate(hists).astype(np.int64), np.concatenate(targets).astype(np.int64)

    def fit(self, ds: Dataset) -> "TwoTowerRecommender":
        self._setup(ds)
        hist, targets = self._build_examples(ds)
        if len(targets) < 2:
            raise ValueError("Not enough liked-item sequences to train the two-tower model")
        counts = np.bincount(targets, minlength=self.n_items) + 1.0
        log_q_all = np.log(counts / counts.sum())
        opt = _Adam(self.params, self.lr)
        rng = np.random.default_rng(self.seed)
        self.loss_history = []
        for epoch in range(self.epochs):
            perm = rng.permutation(len(targets))
            losses = []
            for s in range(0, len(perm), self.batch_size):
                b = perm[s:s + self.batch_size]
                if len(b) < 2:
                    continue
                log_q = (self.logq_correction * log_q_all[targets[b]]).astype(self.dtype) \
                    if self.logq_correction else None
                loss, grads = self.loss_and_grads(hist[b], targets[b], log_q)
                opt.step(self.params, grads)
                self.params["Eh"][self.pad] = 0.0
                losses.append(loss)
            self.loss_history.append(float(np.mean(losses)))
            if self.verbose:
                print(f"[two_tower] epoch {epoch + 1}/{self.epochs}  loss={self.loss_history[-1]:.4f}")
        self._refresh_item_vectors()
        self.is_fitted = True
        return self

    def _refresh_item_vectors(self) -> None:
        chunks = [self._item_forward(np.arange(s, min(s + 2048, self.n_items)))[0]
                  for s in range(0, self.n_items, 2048)]
        self.item_vecs = np.concatenate(chunks)

    # -------------------------------------------------------------- inference
    def user_vector(self, history: dict[int, float]) -> np.ndarray | None:
        items = list(history.keys())[-self.max_history:]
        if not items:
            return None
        window = np.full((1, self.max_history), self.pad, dtype=np.int64)
        window[0, -len(items):] = items
        return self._user_forward(window)[0][0]

    def score(self, history: dict[int, float]) -> np.ndarray:
        u = self.user_vector(history)
        if u is None:
            return np.zeros(self.n_items)
        return (self.item_vecs @ u).astype(np.float64)

    def similar_items(self, item_idx: int) -> np.ndarray:
        return (self.item_vecs @ self.item_vecs[item_idx]).astype(np.float64)

    # -------------------------------------------------------------- save/load
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = np.array([self.dim, self.max_history, self.n_items, self.genre_w.shape[1]])
        np.savez_compressed(path, meta=meta, temperature=np.array(self.temperature), **self.params)

    @classmethod
    def load(cls, path: str | Path, ds: Dataset) -> "TwoTowerRecommender":
        with np.load(path) as z:
            dim, max_history, n_items, n_genres = (int(x) for x in z["meta"])
            if n_items != ds.n_items or n_genres != len(ds.all_genres):
                raise ValueError("Saved two-tower model does not match this dataset")
            model = cls(dim=dim, max_history=max_history, temperature=float(z["temperature"]))
            model._setup(ds, init_params=False)
            model.params = {k: z[k].astype(model.dtype) for k in ("Eh", "Wu", "Ei", "Gg", "Wi")}
        model._refresh_item_vectors()
        model.is_fitted = True
        return model
