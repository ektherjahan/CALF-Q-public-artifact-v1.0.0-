from __future__ import annotations

"""Unified fresh CALF-Q matrix audit.

This runner combines the controlled kernel/shell model and low-rank baselines from
CALF_SODA27_v12_Reproducibility/scripts/calf/calf_experiment.py with the
thresholded Nyström/abstention logic of CALF-U-Certified.

It deliberately creates a NEW audit. It does not claim to reproduce the missing
historical frozen raw runs.
"""

import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Sequence

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.linalg import eigvalsh, norm
from scipy.optimize import linprog
from scipy.stats import binom

METHODS = (
    "entrywise_uniform",
    "uniform_nystrom",
    "pilot_rls_nystrom",
    "CALF-U",
    "CALF-W",
    "CALF-U-Certified",
)


@dataclass(frozen=True)
class AuditPreset:
    m_values: tuple[int, ...]
    latent_dims: tuple[int, ...]
    n_qubits: tuple[int, ...]
    p_values: tuple[float, ...]
    reps: int
    lowrank_budget_multipliers: tuple[int, ...]
    entrywise_shots_per_pair: tuple[int, ...]
    calibration_fraction: float = 0.05
    landmark_cap_fraction: float = 0.22
    landmark_scale: float = 1.45
    pilot_shots: int = 2
    delta_calibration: float = 0.05
    delta_evaluation: float = 0.05
    uniform_probability_mix: float = 0.20
    factorization_steps: int = 100
    save_arrays: bool = True
    save_matrices: bool = True


PRESETS: dict[str, AuditPreset] = {
    "micro": AuditPreset(
        m_values=(32,), latent_dims=(3,), n_qubits=(8,), p_values=(0.03,),
        reps=1, lowrank_budget_multipliers=(1,), entrywise_shots_per_pair=(2,),
        landmark_cap_fraction=0.35, factorization_steps=40,
    ),
    "validation": AuditPreset(
        m_values=(80, 120), latent_dims=(3, 6), n_qubits=(8, 12),
        p_values=(0.03, 0.08), reps=1,
        lowrank_budget_multipliers=(), entrywise_shots_per_pair=(2,),
        factorization_steps=50,
    ),
    "smoke": AuditPreset(
        m_values=(80, 120), latent_dims=(3, 6), n_qubits=(8, 12),
        p_values=(0.03, 0.08), reps=1,
        lowrank_budget_multipliers=(1, 2), entrywise_shots_per_pair=(2,),
        factorization_steps=80,
    ),
    "full": AuditPreset(
        m_values=(80, 120, 180, 270, 405), latent_dims=(3, 6),
        n_qubits=(8, 12), p_values=(0.03, 0.08), reps=5,
        lowrank_budget_multipliers=(1, 2, 4, 8),
        entrywise_shots_per_pair=(2, 4), factorization_steps=100,
        save_matrices=False,
    ),
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def stable_seed(*parts: object) -> int:
    payload = "|".join(str(x) for x in parts).encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, "little") % (2**63 - 1)


def hash_array(array: np.ndarray) -> str:
    arr = np.ascontiguousarray(array)
    h = hashlib.sha256()
    h.update(str(arr.dtype).encode())
    h.update(str(arr.shape).encode())
    h.update(arr.tobytes())
    return h.hexdigest()


def hash_payload(*arrays: np.ndarray) -> str:
    h = hashlib.sha256()
    for array in arrays:
        arr = np.ascontiguousarray(array)
        h.update(str(arr.dtype).encode())
        h.update(str(arr.shape).encode())
        h.update(arr.tobytes())
    return h.hexdigest()


@lru_cache(maxsize=None)
def shell_channel_bsc_cached(n: int, p_key: int) -> np.ndarray:
    p = p_key / 1_000_000
    A = np.zeros((n + 1, n + 1), dtype=float)
    for ideal_weight in range(n + 1):
        ones_flipped = np.arange(ideal_weight + 1)
        p_ones = binom.pmf(ones_flipped, ideal_weight, p)
        zero_flipped = np.arange(n - ideal_weight + 1)
        p_zero = binom.pmf(zero_flipped, n - ideal_weight, p)
        A[:, ideal_weight] = np.convolve(p_ones[::-1], p_zero)[: n + 1]
    A /= np.maximum(A.sum(axis=0, keepdims=True), 1e-15)
    return A


def shell_channel_bsc(n: int, p: float) -> np.ndarray:
    p = float(np.clip(p, 0.0, 0.499999))
    return shell_channel_bsc_cached(int(n), int(round(p * 1_000_000))).copy()


def shell_distribution_from_fidelity(k: float, n: int) -> np.ndarray:
    """Controlled shell model from the uploaded reproducibility script."""
    k = float(np.clip(k, 0.0, 1.0))
    theta = float(np.clip(0.06 + 0.34 * (1.0 - k), 0.025, 0.44))
    weights = np.arange(n + 1)
    tail = binom.pmf(weights, n, theta).astype(float)
    tail[0] = 0.0
    tail /= max(tail.sum(), 1e-15)
    shell = (1.0 - k) * tail
    shell[0] = k
    return shell


def fidelity_kernel(
    m: int, d: int, rng: np.random.Generator, clustered: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if clustered:
        centers = rng.normal(size=(max(2, d), d))
        centers /= np.maximum(norm(centers, axis=1, keepdims=True), 1e-12)
        labels = rng.integers(0, len(centers), size=m)
        Z = centers[labels] + 0.28 * rng.normal(size=(m, d))
    else:
        Z = rng.normal(size=(m, d))
    Z /= np.maximum(norm(Z, axis=1, keepdims=True), 1e-12)
    gram = Z @ Z.T
    K = gram * gram
    np.fill_diagonal(K, 1.0)
    score = Z[:, 0] ** 2 - (Z[:, 1] ** 2 if d > 1 else 0.0)
    score += 0.15 * rng.normal(size=m)
    y = (score > np.median(score)).astype(int)
    return K, y, Z


def pair_list(m: int) -> np.ndarray:
    return np.asarray([(i, j) for i in range(m) for j in range(i + 1, m)], dtype=np.int32)


def column_edges(m: int, columns: Sequence[int]) -> np.ndarray:
    columns_set = set(map(int, columns))
    edges: set[tuple[int, int]] = set()
    for i in range(m):
        for j in columns_set:
            if i == j:
                continue
            edges.add((i, j) if i < j else (j, i))
    return np.asarray(sorted(edges), dtype=np.int32)


def edge_keys(edges: np.ndarray, m: int) -> np.ndarray:
    return edges[:, 0].astype(np.int64) * m + edges[:, 1].astype(np.int64)


def fill_matrix(m: int, edges: np.ndarray, values: np.ndarray) -> np.ndarray:
    matrix = np.eye(m, dtype=float)
    matrix[edges[:, 0], edges[:, 1]] = values
    matrix[edges[:, 1], edges[:, 0]] = values
    return matrix


def psd_project(matrix: np.ndarray, rank: int | None = None) -> np.ndarray:
    matrix = (np.asarray(matrix) + np.asarray(matrix).T) / 2.0
    values, vectors = np.linalg.eigh(matrix)
    values = np.maximum(values, 0.0)
    if rank is not None and rank < len(values):
        keep = np.argsort(values)[-rank:]
        selected = np.zeros_like(values)
        selected[keep] = values[keep]
        values = selected
    projected = (vectors * values) @ vectors.T
    projected = (projected + projected.T) / 2.0
    diagonal = np.sqrt(np.maximum(np.diag(projected), 1e-12))
    projected /= diagonal[:, None] * diagonal[None, :]
    np.fill_diagonal(projected, 1.0)
    return np.clip(projected, -1.0, 1.0)


def ridge_leverage(matrix: np.ndarray, lam: float) -> np.ndarray:
    values, vectors = np.linalg.eigh((matrix + matrix.T) / 2.0)
    values = np.maximum(values, 0.0)
    shrinkage = values / (values + lam)
    leverage = (vectors * vectors) @ shrinkage
    return np.maximum(leverage, 1e-12)


def rank_leverage(matrix: np.ndarray, rank: int) -> np.ndarray:
    _, vectors = np.linalg.eigh((matrix + matrix.T) / 2.0)
    V = vectors[:, -max(1, rank) :]
    return np.sum(V * V, axis=1)


def effective_rank(matrix: np.ndarray) -> float:
    return float(np.trace(matrix) ** 2 / max(norm(matrix, "fro") ** 2, 1e-15))


def coherence(matrix: np.ndarray, rank: int) -> float:
    _, vectors = np.linalg.eigh((matrix + matrix.T) / 2.0)
    rank = max(1, min(rank, len(matrix)))
    V = vectors[:, -rank:]
    return float(len(matrix) / rank * np.max(np.sum(V * V, axis=1)))


def fixed_split(y: np.ndarray, rng: np.random.Generator, train_frac: float = 0.70) -> tuple[np.ndarray, np.ndarray]:
    idx0 = np.where(y == 0)[0]
    idx1 = np.where(y == 1)[0]
    rng.shuffle(idx0)
    rng.shuffle(idx1)
    n0 = max(1, int(train_frac * len(idx0)))
    n1 = max(1, int(train_frac * len(idx1)))
    train = np.sort(np.r_[idx0[:n0], idx1[:n1]])
    test = np.sort(np.r_[idx0[n0:], idx1[n1:]])
    return train, test


def krr_accuracy(matrix: np.ndarray, y: np.ndarray, train: np.ndarray, test: np.ndarray, lam: float = 0.05) -> float:
    signed = 2 * y[train] - 1
    A = matrix[np.ix_(train, train)] + lam * np.eye(len(train))
    try:
        alpha = np.linalg.solve(A, signed)
    except np.linalg.LinAlgError:
        alpha = np.linalg.pinv(A) @ signed
    prediction = (matrix[np.ix_(test, train)] @ alpha > 0).astype(int)
    return float(np.mean(prediction == y[test]))


def calibrate_p(
    n: int,
    p_true: float,
    ncal: int,
    delta: float,
    rng: np.random.Generator,
) -> tuple[float, float, float, bool, int]:
    ncal = max(int(ncal), 1)
    flips = int(rng.binomial(n * ncal, p_true))
    p_hat = flips / (n * ncal)
    radius = math.sqrt(math.log(2.0 / delta) / (2.0 * n * ncal))
    lower = max(0.0, p_hat - radius)
    upper = min(0.499, p_hat + radius)
    return p_hat, lower, upper, bool(lower <= p_true <= upper), flips


class RobustEstimatorCache:
    """Ridge-stabilized shell observables selected by robust certificates.

    This matches the empirical implementation language in the manuscript: the
    point estimator is ridge-stabilized, while its candidate is selected using
    a worst-case channel bias plus a finite-shot Hoeffding range term.
    """

    def __init__(self, delta_evaluation: float = 0.05):
        self.delta_evaluation = delta_evaluation
        self.cache: dict[tuple, tuple[np.ndarray, float, float, np.ndarray, list[np.ndarray]]] = {}

    def get(
        self,
        n: int,
        p_hat: float,
        p_lower: float,
        p_upper: float,
        shots: int,
    ) -> tuple[np.ndarray, float, float, np.ndarray, list[np.ndarray]]:
        shots = max(1, int(shots))
        key = (
            int(n),
            round(float(p_hat), 7),
            round(float(p_lower), 7),
            round(float(p_upper), 7),
            shots,
            round(self.delta_evaluation, 7),
        )
        if key in self.cache:
            return self.cache[key]

        grid = np.linspace(p_lower, p_upper, 5)
        channels = [shell_channel_bsc(n, float(p)) for p in grid]
        A_hat = shell_channel_bsc(n, p_hat)
        dsh = n + 1
        e0 = np.zeros(dsh)
        e0[0] = 1.0
        evaluation_multiplier = math.sqrt(
            2.0 * math.log(2.0 / self.delta_evaluation) / shots
        )
        ridge_grid = (0.0, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1e-1, 1.0)
        best: tuple[float, np.ndarray, float] | None = None
        for ridge in ridge_grid:
            system = A_hat @ A_hat.T + ridge * np.eye(dsh)
            try:
                weights = np.linalg.solve(system, A_hat @ e0)
            except np.linalg.LinAlgError:
                weights = np.linalg.pinv(system) @ (A_hat @ e0)
            if not np.all(np.isfinite(weights)):
                continue
            bias = max(
                float(norm(channel.T @ weights - e0, np.inf))
                for channel in channels
            )
            certificate = bias + evaluation_multiplier * float(norm(weights, np.inf))
            if best is None or certificate < best[0]:
                best = (certificate, weights, bias)
        if best is None:
            raise RuntimeError("No finite ridge shell estimator candidate")
        certificate, weights, bias_bound = best
        value = (np.asarray(weights, dtype=float), float(certificate), float(bias_bound), A_hat, channels)
        self.cache[key] = value
        return value


class ObservationBank:
    """Pair-specific shared exact categorical streams.

    Every method reading the same pair uses a prefix of the same generated
    Hamming-shell outcome stream. This gives nested, shared observations when
    methods use different shot counts.
    """

    def __init__(self, K: np.ndarray, n: int, p_true: float, base_seed: int):
        self.K = K
        self.m = len(K)
        self.n = n
        self.p_true = p_true
        self.base_seed = base_seed
        self.A_true = shell_channel_bsc(n, p_true)
        self.outcomes: dict[tuple[int, int], np.ndarray] = {}
        self.rngs: dict[tuple[int, int], np.random.Generator] = {}

    def _probabilities(self, i: int, j: int) -> np.ndarray:
        shell = shell_distribution_from_fidelity(float(self.K[i, j]), self.n)
        probabilities = self.A_true @ shell
        probabilities = np.maximum(probabilities, 0.0)
        probabilities /= probabilities.sum()
        return probabilities

    def prefix_histogram(self, i: int, j: int, shots: int) -> np.ndarray:
        if i == j:
            result = np.zeros(self.n + 1, dtype=float)
            result[0] = 1.0
            return result
        if i > j:
            i, j = j, i
        key = (int(i), int(j))
        shots = max(1, int(shots))
        current = self.outcomes.get(key)
        current_size = 0 if current is None else len(current)
        if current_size < shots:
            rng = self.rngs.get(key)
            if rng is None:
                rng = np.random.default_rng(stable_seed(self.base_seed, "pair", i, j))
                self.rngs[key] = rng
            extra = rng.choice(
                self.n + 1,
                size=shots - current_size,
                p=self._probabilities(i, j),
            ).astype(np.uint8)
            current = extra if current is None else np.concatenate([current, extra])
            self.outcomes[key] = current
        counts = np.bincount(current[:shots], minlength=self.n + 1)
        return counts.astype(float) / shots

    def stream_hash(self, edges: np.ndarray, shots: np.ndarray) -> str:
        h = hashlib.sha256()
        for (i, j), s in sorted(
            zip(edges.tolist(), shots.tolist()), key=lambda item: (item[0][0], item[0][1])
        ):
            histogram = self.prefix_histogram(int(i), int(j), int(s))
            h.update(np.asarray([i, j, s], dtype=np.int64).tobytes())
            h.update(histogram.tobytes())
        return h.hexdigest()


@dataclass
class ObservationBatch:
    edges: np.ndarray
    shots: np.ndarray
    values: np.ndarray
    certificates: np.ndarray
    variances: np.ndarray
    sensitivities: np.ndarray
    observation_hash: str


def observe_edges(
    edges: np.ndarray,
    shots: np.ndarray,
    bank: ObservationBank,
    estimator_cache: RobustEstimatorCache,
    p_hat: float,
    p_lower: float,
    p_upper: float,
) -> ObservationBatch:
    edges = np.asarray(edges, dtype=np.int32)
    shots = np.asarray(shots, dtype=np.int64)
    if len(edges) != len(shots):
        raise ValueError("edges and shots must have equal length")
    values = np.empty(len(edges), dtype=float)
    certificates = np.empty(len(edges), dtype=float)
    variances = np.empty(len(edges), dtype=float)
    sensitivities = np.empty(len(edges), dtype=float)

    for idx, ((i, j), shot_count) in enumerate(zip(edges, shots)):
        weights, certificate, _, A_hat, channels = estimator_cache.get(
            bank.n, p_hat, p_lower, p_upper, int(shot_count)
        )
        histogram = bank.prefix_histogram(int(i), int(j), int(shot_count))
        estimate = float(weights @ histogram)
        values[idx] = float(np.clip(estimate, 0.0, 1.0))
        certificates[idx] = certificate
        variances[idx] = max(float((weights * weights) @ histogram - estimate * estimate), 0.0) / max(int(shot_count), 1)

        # Local calibration sensitivity uses only the observed histogram.
        shell_hat = np.linalg.pinv(A_hat) @ histogram
        shell_hat = np.maximum(shell_hat, 0.0)
        if shell_hat.sum() <= 1e-15:
            shell_hat = np.zeros_like(shell_hat)
            shell_hat[0] = values[idx]
            if len(shell_hat) > 1:
                shell_hat[1:] = (1.0 - values[idx]) / (len(shell_hat) - 1)
        else:
            shell_hat /= shell_hat.sum()
        base = float(weights @ (A_hat @ shell_hat))
        sensitivities[idx] = max(
            abs(float(weights @ (channel @ shell_hat)) - base) for channel in channels
        )

    return ObservationBatch(
        edges=edges,
        shots=shots,
        values=values,
        certificates=certificates,
        variances=variances,
        sensitivities=sensitivities,
        observation_hash=bank.stream_hash(edges, shots),
    )


def allocate_integer(total: int, weights: np.ndarray, min_each: int = 0) -> np.ndarray:
    weights = np.maximum(np.asarray(weights, dtype=float), 0.0)
    count = len(weights)
    if count == 0:
        return np.zeros(0, dtype=np.int64)
    if total < min_each * count:
        raise ValueError("budget cannot satisfy minimum allocation")
    allocation = np.full(count, min_each, dtype=np.int64)
    remainder = int(total - allocation.sum())
    if remainder <= 0:
        return allocation
    if weights.sum() <= 0:
        weights = np.ones(count)
    raw = remainder * weights / weights.sum()
    addition = np.floor(raw).astype(np.int64)
    leftover = remainder - int(addition.sum())
    if leftover:
        order = np.argsort(-(raw - addition))
        addition[order[:leftover]] += 1
    return allocation + addition


def allocate_total_with_reuse(
    edges: np.ndarray,
    total_eval_budget: int,
    existing_shots: dict[int, int],
    m: int,
    weights: np.ndarray,
    min_total: int = 2,
) -> np.ndarray | None:
    keys = edge_keys(edges, m)
    base = np.asarray([existing_shots.get(int(key), 0) for key in keys], dtype=np.int64)
    required = np.maximum(min_total - base, 0)
    existing_spend = sum(existing_shots.values())
    remaining = int(total_eval_budget - existing_spend)
    if remaining < int(required.sum()):
        return None
    total = base + required
    extra = remaining - int(required.sum())
    if extra > 0:
        total += allocate_integer(extra, weights, min_each=0)
    return total


def shot_map(edges: np.ndarray, shots: np.ndarray, m: int) -> dict[int, int]:
    return {int(key): int(value) for key, value in zip(edge_keys(edges, m), shots)}


def select_landmarks_uniform(m: int, c: int, rng: np.random.Generator) -> np.ndarray:
    return np.sort(rng.choice(m, size=min(c, m), replace=False).astype(int))


def select_landmarks_by_scores(
    scores: np.ndarray,
    c: int,
    rng: np.random.Generator,
    include: Sequence[int] | None = None,
) -> np.ndarray:
    include_list = [] if include is None else list(map(int, include))
    remaining = np.setdiff1d(np.arange(len(scores)), include_list)
    need = max(0, min(c, len(scores)) - len(include_list))
    if need == 0:
        return np.sort(np.asarray(include_list, dtype=int))
    probability = np.maximum(scores[remaining], 1e-12)
    probability /= probability.sum()
    added = rng.choice(remaining, size=need, replace=False, p=probability)
    return np.sort(np.r_[include_list, added].astype(int))


def nystrom_from_columns(
    m: int,
    columns: np.ndarray,
    edges: np.ndarray,
    values: np.ndarray,
    eta: float = 1e-5,
) -> np.ndarray:
    observed = fill_matrix(m, edges, values)
    columns = np.asarray(columns, dtype=int)
    C = observed[:, columns]
    W = observed[np.ix_(columns, columns)]
    W = (W + W.T) / 2.0
    eigenvalues, eigenvectors = np.linalg.eigh(W)
    floor = max(eta * np.trace(np.maximum(W, 0.0)) / max(len(columns), 1), 1e-8)
    inverse = np.where(eigenvalues > floor, 1.0 / eigenvalues, 0.0)
    W_pinv = (eigenvectors * inverse) @ eigenvectors.T
    return psd_project(C @ W_pinv @ C.T)


def weighted_psd_factorization(
    m: int,
    rank: int,
    edges: np.ndarray,
    values: np.ndarray,
    uncertainty: np.ndarray,
    initial_matrix: np.ndarray,
    steps: int,
    weighted: bool,
    lr: float = 0.03,
) -> np.ndarray:
    values_K, vectors = np.linalg.eigh((initial_matrix + initial_matrix.T) / 2.0)
    indices = np.argsort(values_K)[-max(1, min(rank, m)) :]
    factor = vectors[:, indices] * np.sqrt(np.maximum(values_K[indices], 1e-8))
    factor /= np.maximum(norm(factor, axis=1, keepdims=True), 1e-12)
    a = edges[:, 0]
    b = edges[:, 1]
    if weighted:
        weights = 1.0 / np.maximum(np.asarray(uncertainty, dtype=float), 1e-6)
        weights /= max(float(np.mean(weights)), 1e-12)
        weights = np.clip(weights, 0.05, 20.0)
    else:
        weights = np.ones(len(edges))

    moment1 = np.zeros_like(factor)
    moment2 = np.zeros_like(factor)
    best = factor.copy()
    best_loss = np.inf
    stale = 0
    beta1, beta2 = 0.9, 0.999
    for iteration in range(1, steps + 1):
        prediction = np.sum(factor[a] * factor[b], axis=1)
        error = prediction - values
        coefficient = 2.0 * weights * error / max(len(edges), 1)
        gradient = np.zeros_like(factor)
        np.add.at(gradient, a, coefficient[:, None] * factor[b])
        np.add.at(gradient, b, coefficient[:, None] * factor[a])
        moment1 = beta1 * moment1 + (1.0 - beta1) * gradient
        moment2 = beta2 * moment2 + (1.0 - beta2) * (gradient * gradient)
        corrected1 = moment1 / (1.0 - beta1**iteration)
        corrected2 = moment2 / (1.0 - beta2**iteration)
        factor -= lr * corrected1 / (np.sqrt(corrected2) + 1e-8)
        factor /= np.maximum(norm(factor, axis=1, keepdims=True), 1e-12)
        if iteration % 10 == 0:
            current = np.sum(factor[a] * factor[b], axis=1)
            loss = float(np.mean(weights * (current - values) ** 2))
            if loss < best_loss - 1e-8:
                best_loss = loss
                best = factor.copy()
                stale = 0
            else:
                stale += 1
            if stale >= 3:
                break
    return psd_project(best @ best.T, rank=rank)


@dataclass
class CertifiedResult:
    status: str
    matrix: np.ndarray | None
    retained_rank: int
    threshold: float
    w_error_bound: float
    rth_observed_eigenvalue: float
    min_retained_eigenvalue: float
    oracle_audit_matrix: np.ndarray | None
    oracle_audit_threshold: float
    oracle_audit_retained_rank: int


def certified_reconstruction(
    m: int,
    sampled_landmarks: np.ndarray,
    probabilities: np.ndarray,
    batch: ObservationBatch,
    target_rank: int,
    oracle_audit_threshold: float,
) -> CertifiedResult:
    sampled_landmarks = np.asarray(sampled_landmarks, dtype=int)
    c = len(sampled_landmarks)
    observed = fill_matrix(m, batch.edges, batch.values)
    certificate_matrix = np.zeros((m, m), dtype=float)
    certificate_matrix[batch.edges[:, 0], batch.edges[:, 1]] = batch.certificates
    certificate_matrix[batch.edges[:, 1], batch.edges[:, 0]] = batch.certificates

    B = np.column_stack(
        [
            observed[:, index] / math.sqrt(c * probabilities[index])
            for index in sampled_landmarks
        ]
    )
    W = np.empty((c, c), dtype=float)
    T = np.zeros((c, c), dtype=float)
    for a, i in enumerate(sampled_landmarks):
        for b, j in enumerate(sampled_landmarks):
            scaling = c * math.sqrt(probabilities[i] * probabilities[j])
            W[a, b] = observed[i, j] / scaling
            T[a, b] = 0.0 if i == j else certificate_matrix[i, j] / scaling
    W = (W + W.T) / 2.0
    T = (T + T.T) / 2.0
    w_error_bound = float(norm(T, "fro"))
    eigenvalues, eigenvectors = np.linalg.eigh(W)
    rth = float(eigenvalues[-target_rank]) if target_rank <= len(eigenvalues) else float("-inf")

    # Oracle-threshold reconstruction is saved only as an implementation audit.
    # It is never treated as a certified output or used for acquisition.
    oracle_keep = eigenvalues >= max(float(oracle_audit_threshold), 1e-12)
    oracle_rank = int(np.sum(oracle_keep))
    oracle_matrix = None
    if oracle_rank >= target_rank:
        oracle_pinv = (
            eigenvectors[:, oracle_keep] / eigenvalues[oracle_keep]
        ) @ eigenvectors[:, oracle_keep].T
        oracle_matrix = B @ oracle_pinv @ B.T
        oracle_matrix = (oracle_matrix + oracle_matrix.T) / 2.0

    # Operational certificate: Weyl plus entry-certificate Frobenius bound.
    # If lambda_r(W_hat) <= 2*bound, stability is not certified.
    if not np.isfinite(w_error_bound) or rth <= 2.0 * w_error_bound:
        return CertifiedResult(
            status="abstained_unstable_block",
            matrix=None,
            retained_rank=int(np.sum(eigenvalues > max(w_error_bound, 1e-12))),
            threshold=max(w_error_bound, 1e-12),
            w_error_bound=w_error_bound,
            rth_observed_eigenvalue=rth,
            min_retained_eigenvalue=float("nan"),
            oracle_audit_matrix=oracle_matrix,
            oracle_audit_threshold=float(oracle_audit_threshold),
            oracle_audit_retained_rank=oracle_rank,
        )

    threshold = max(w_error_bound, 1e-12)
    keep = eigenvalues >= threshold
    retained_rank = int(np.sum(keep))
    if retained_rank < target_rank:
        return CertifiedResult(
            status="abstained_rank",
            matrix=None,
            retained_rank=retained_rank,
            threshold=threshold,
            w_error_bound=w_error_bound,
            rth_observed_eigenvalue=rth,
            min_retained_eigenvalue=float(np.min(eigenvalues[keep])) if np.any(keep) else float("nan"),
            oracle_audit_matrix=oracle_matrix,
            oracle_audit_threshold=float(oracle_audit_threshold),
            oracle_audit_retained_rank=oracle_rank,
        )
    W_pinv = (eigenvectors[:, keep] / eigenvalues[keep]) @ eigenvectors[:, keep].T
    reconstructed = B @ W_pinv @ B.T
    reconstructed = (reconstructed + reconstructed.T) / 2.0
    return CertifiedResult(
        status="completed",
        matrix=reconstructed,
        retained_rank=retained_rank,
        threshold=threshold,
        w_error_bound=w_error_bound,
        rth_observed_eigenvalue=rth,
        min_retained_eigenvalue=float(np.min(eigenvalues[keep])),
        oracle_audit_matrix=oracle_matrix,
        oracle_audit_threshold=float(oracle_audit_threshold),
        oracle_audit_retained_rank=oracle_rank,
    )


def relative_spectral_error(estimate: np.ndarray, truth: np.ndarray) -> float:
    denominator = max(float(np.max(eigvalsh(truth))), 1e-12)
    return float(np.max(np.abs(eigvalsh((estimate - truth + (estimate - truth).T) / 2.0))) / denominator)


def relative_frobenius_error(estimate: np.ndarray, truth: np.ndarray) -> float:
    return float(norm(estimate - truth, "fro") / max(norm(truth, "fro"), 1e-15))


def off_diagonal_mae(estimate: np.ndarray, truth: np.ndarray) -> float:
    mask = ~np.eye(len(truth), dtype=bool)
    return float(np.mean(np.abs((estimate - truth)[mask])))


def save_method_artifact(
    artifact_path: Path,
    batch: ObservationBatch,
    columns: np.ndarray,
    matrix: np.ndarray | None,
    extra: dict[str, object],
    save_matrix: bool,
) -> None:
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {
        "edges": batch.edges,
        "shots": batch.shots,
        "values": batch.values,
        "certificates": batch.certificates,
        "variances": batch.variances,
        "sensitivities": batch.sensitivities,
        "columns": np.asarray(columns, dtype=np.int32),
        "metadata_json": np.asarray(json.dumps(extra, sort_keys=True)),
    }
    if save_matrix and matrix is not None:
        payload["reconstructed_matrix"] = matrix
    np.savez_compressed(artifact_path, **payload)


def result_row(
    *,
    identity: dict[str, object],
    method: str,
    status: str,
    K: np.ndarray,
    estimate: np.ndarray | None,
    y: np.ndarray,
    train: np.ndarray,
    test: np.ndarray,
    ideal_accuracy: float,
    batch: ObservationBatch,
    ncal: int,
    nominal_budget: int,
    columns: np.ndarray,
    target_rank: int,
    runtime: float,
    effective_rank_value: float,
    coherence_value: float,
    kernel_hash: str,
    allocation_hash: str,
    extras: dict[str, object] | None = None,
) -> dict[str, object]:
    row: dict[str, object] = dict(identity)
    row.update(
        method=method,
        status=status,
        total_shots=int(ncal + batch.shots.sum()),
        eval_shots=int(batch.shots.sum()),
        cal_shots=int(ncal),
        nominal_budget=int(nominal_budget),
        budget_utilization=float((ncal + batch.shots.sum()) / nominal_budget),
        measured_entries=int(len(batch.edges)),
        landmarks=int(len(np.unique(columns))) if len(columns) else (len(K) if method == "entrywise_uniform" else 0),
        rank_used=int(target_rank),
        mean_certificate=float(np.mean(batch.certificates)) if len(batch.certificates) else float("nan"),
        effective_rank=effective_rank_value,
        coherence=coherence_value,
        runtime_sec=float(runtime),
        kernel_hash=kernel_hash,
        allocation_hash=allocation_hash,
        observation_hash=batch.observation_hash,
    )
    if estimate is None:
        row.update(
            rel_fro=float("nan"), rel_spec=float("nan"), offdiag_mae=float("nan"),
            max_error=float("nan"), accuracy=float("nan"), accuracy_gap=float("nan"),
            matrix_hash="",
        )
    else:
        accuracy_matrix = psd_project(estimate, rank=target_rank) if method == "CALF-U-Certified" else estimate
        accuracy = krr_accuracy(accuracy_matrix, y, train, test)
        row.update(
            rel_fro=relative_frobenius_error(estimate, K),
            rel_spec=relative_spectral_error(estimate, K),
            offdiag_mae=off_diagonal_mae(estimate, K),
            max_error=float(np.max(np.abs(estimate - K))),
            accuracy=accuracy,
            accuracy_gap=ideal_accuracy - accuracy,
            matrix_hash=hash_array(estimate),
        )
    if extras:
        row.update(extras)
    return row


def make_budget_specs(m: int, c: int, preset: AuditPreset) -> list[tuple[str, int]]:
    pairs = m * (m - 1) // 2
    nominal_columns = m * c - c * (c + 1) // 2
    low_base = int(math.ceil(2.2 * nominal_columns / max(1.0 - preset.calibration_fraction, 1e-6)))
    specs = [(f"lowrank_x{mult}", int(mult * low_base)) for mult in preset.lowrank_budget_multipliers]
    specs.extend(
        (f"quadratic_{shots}pp", int(math.ceil(shots * pairs / max(1.0 - preset.calibration_fraction, 1e-6))))
        for shots in preset.entrywise_shots_per_pair
    )
    seen: set[int] = set()
    result: list[tuple[str, int]] = []
    for tag, budget in sorted(specs, key=lambda item: item[1]):
        if budget not in seen:
            result.append((tag, budget))
            seen.add(budget)
    return result


def config_identifiers(base_seed: int, m: int, d: int, n: int, p: float, rep: int) -> tuple[str, int]:
    config_id = f"m{m}_d{d}_n{n}_p{p:.2f}_rep{rep}"
    seed = stable_seed(base_seed, "instance", m, d, n, f"{p:.8f}", rep)
    return config_id, seed


def run_audit(
    preset_name: str,
    output_dir: Path,
    base_seed: int,
    shard_index: int = 0,
    num_shards: int = 1,
    max_base_configs: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    if preset_name not in PRESETS:
        raise ValueError(f"Unknown preset {preset_name!r}")
    preset = PRESETS[preset_name]
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "artifacts").mkdir(exist_ok=True)
    (output_dir / "instances").mkdir(exist_ok=True)
    (output_dir / "figures").mkdir(exist_ok=True)

    estimator_cache = RobustEstimatorCache(preset.delta_evaluation)
    rows: list[dict[str, object]] = []
    calibrations: list[dict[str, object]] = []
    integrity: dict[str, object] = {
        "preset": preset_name,
        "started_at_utc": utc_now(),
        "base_seed": base_seed,
        "shard_index": shard_index,
        "num_shards": num_shards,
        "checks": [],
    }
    start = time.perf_counter()
    config_counter = 0

    all_base_configs = [
        (m, d, n, p, rep)
        for m in preset.m_values
        for d in preset.latent_dims
        for n in preset.n_qubits
        for p in preset.p_values
        for rep in range(preset.reps)
    ]
    selected_configs = [
        config
        for index, config in enumerate(all_base_configs)
        if index % num_shards == shard_index
    ]
    if max_base_configs is not None:
        selected_configs = selected_configs[:max_base_configs]

    for m, d, n, p_true, rep in selected_configs:
        config_counter += 1
        config_id, instance_seed = config_identifiers(base_seed, m, d, n, p_true, rep)
        instance_rng = np.random.default_rng(instance_seed)
        K, y, Z = fidelity_kernel(m, d, instance_rng, clustered=(rep % 2 == 1))
        split_rng = np.random.default_rng(stable_seed(instance_seed, "split"))
        train, test = fixed_split(y, split_rng)
        ideal_accuracy = krr_accuracy(K, y, train, test)
        target_rank = d * (d + 1) // 2
        erank = effective_rank(K)
        mu = coherence(K, max(1, int(round(erank))))
        kernel_hash = hash_array(K)

        c = max(
            target_rank + 2,
            int(math.ceil(preset.landmark_scale * target_rank * math.log(max(m, 3)) / math.log(80))),
        )
        c = min(c, max(target_rank + 2, int(preset.landmark_cap_fraction * m)), m - 1)
        c0 = max(4, min(c // 3, target_rank + 1))
        budget_specs = make_budget_specs(m, c, preset)
        all_pairs = pair_list(m)

        instance_dir = output_dir / "instances" / config_id
        instance_dir.mkdir(parents=True, exist_ok=True)
        if preset.save_arrays:
            np.savez_compressed(
                instance_dir / "instance.npz",
                K=K,
                Z=Z,
                y=y,
                train=train,
                test=test,
                metadata_json=np.asarray(
                    json.dumps(
                        {
                            "config_id": config_id,
                            "instance_seed": instance_seed,
                            "kernel_hash": kernel_hash,
                            "target_rank": target_rank,
                            "clustered": rep % 2 == 1,
                        },
                        sort_keys=True,
                    )
                ),
            )

        for budget_tag, nominal_budget in budget_specs:
            budget_id = f"{config_id}_{budget_tag}"
            budget_seed = stable_seed(instance_seed, "budget", budget_tag, nominal_budget)
            calibration_rng = np.random.default_rng(stable_seed(budget_seed, "calibration"))
            selection_rng = np.random.default_rng(stable_seed(budget_seed, "selection"))
            observation_seed = stable_seed(budget_seed, "observations")
            ncal = max(100, int(preset.calibration_fraction * nominal_budget))
            eval_budget = nominal_budget - ncal
            p_hat, p_lower, p_upper, covered, flips = calibrate_p(
                n, p_true, ncal, preset.delta_calibration, calibration_rng
            )
            calibrations.append(
                {
                    "config_id": config_id,
                    "budget_id": budget_id,
                    "m": m,
                    "d": d,
                    "n": n,
                    "p": p_true,
                    "rep": rep,
                    "budget_tag": budget_tag,
                    "nominal_budget": nominal_budget,
                    "ncal": ncal,
                    "calibration_flips": flips,
                    "p_hat": p_hat,
                    "p_lower": p_lower,
                    "p_upper": p_upper,
                    "covered": covered,
                }
            )
            bank = ObservationBank(K, n, p_true, observation_seed)

            identity = {
                "config_id": config_id,
                "budget_id": budget_id,
                "m": m,
                "d": d,
                "n": n,
                "p": p_true,
                "rep": rep,
                "budget_tag": budget_tag,
                "instance_seed": instance_seed,
                "budget_seed": budget_seed,
                "observation_seed": observation_seed,
                "calibration_covered": covered,
            }

            # Entrywise uniform.
            pair_count = len(all_pairs)
            if eval_budget >= 2 * pair_count:
                allocation = allocate_integer(eval_budget, np.ones(pair_count), min_each=2)
                started = time.perf_counter()
                batch = observe_edges(all_pairs, allocation, bank, estimator_cache, p_hat, p_lower, p_upper)
                estimate = psd_project(fill_matrix(m, all_pairs, batch.values))
                runtime = time.perf_counter() - started
                allocation_hash = hash_payload(all_pairs, allocation)
                row = result_row(
                    identity=identity, method="entrywise_uniform", status="completed",
                    K=K, estimate=estimate, y=y, train=train, test=test,
                    ideal_accuracy=ideal_accuracy, batch=batch, ncal=ncal,
                    nominal_budget=nominal_budget, columns=np.arange(m),
                    target_rank=m, runtime=runtime,
                    effective_rank_value=erank, coherence_value=mu,
                    kernel_hash=kernel_hash, allocation_hash=allocation_hash,
                )
                rows.append(row)
                if preset.save_arrays:
                    save_method_artifact(
                        output_dir / "artifacts" / config_id / budget_tag / "entrywise_uniform.npz",
                        batch, np.arange(m), estimate,
                        {"status": "completed", "allocation_hash": allocation_hash},
                        preset.save_matrices,
                    )

            # Shared pilot for all leverage-based methods.
            pilot_columns = select_landmarks_uniform(m, c0, selection_rng)
            pilot_edges = column_edges(m, pilot_columns)
            pilot_allocation = np.full(len(pilot_edges), preset.pilot_shots, dtype=np.int64)
            pilot_cost = int(pilot_allocation.sum())
            if eval_budget < pilot_cost:
                continue
            pilot_batch = observe_edges(
                pilot_edges, pilot_allocation, bank, estimator_cache,
                p_hat, p_lower, p_upper,
            )
            K0 = nystrom_from_columns(m, pilot_columns, pilot_edges, pilot_batch.values)
            approx_leverage = ridge_leverage(K0, lam=max(1e-3, np.trace(K0) / m * 0.05))
            probabilities = (
                (1.0 - preset.uniform_probability_mix) * approx_leverage / approx_leverage.sum()
                + preset.uniform_probability_mix / m
            )
            probabilities /= probabilities.sum()
            true_leverage = rank_leverage(K, target_rank)
            valid = true_leverage > 1e-12
            beta_hat = float(np.min(target_rank * probabilities[valid] / true_leverage[valid]))
            theorem_c_required = int(
                math.ceil(
                    8.0 * target_rank / max(beta_hat, 1e-12)
                    * math.log(2.0 * target_rank / preset.delta_evaluation)
                )
            )
            existing_pilot = shot_map(pilot_edges, pilot_allocation, m)

            # Uniform Nyström uses no pilot cost.
            uniform_columns = select_landmarks_uniform(
                m, c, np.random.default_rng(stable_seed(budget_seed, "uniform_columns"))
            )
            uniform_edges = column_edges(m, uniform_columns)
            if eval_budget >= 2 * len(uniform_edges):
                uniform_allocation = allocate_integer(eval_budget, np.ones(len(uniform_edges)), min_each=2)
                started = time.perf_counter()
                uniform_batch = observe_edges(
                    uniform_edges, uniform_allocation, bank, estimator_cache,
                    p_hat, p_lower, p_upper,
                )
                uniform_estimate = nystrom_from_columns(
                    m, uniform_columns, uniform_edges, uniform_batch.values
                )
                runtime = time.perf_counter() - started
                allocation_hash = hash_payload(uniform_edges, uniform_allocation)
                rows.append(
                    result_row(
                        identity=identity, method="uniform_nystrom", status="completed",
                        K=K, estimate=uniform_estimate, y=y, train=train, test=test,
                        ideal_accuracy=ideal_accuracy, batch=uniform_batch, ncal=ncal,
                        nominal_budget=nominal_budget, columns=uniform_columns,
                        target_rank=len(uniform_columns), runtime=runtime,
                        effective_rank_value=erank, coherence_value=mu,
                        kernel_hash=kernel_hash, allocation_hash=allocation_hash,
                    )
                )
                if preset.save_arrays:
                    save_method_artifact(
                        output_dir / "artifacts" / config_id / budget_tag / "uniform_nystrom.npz",
                        uniform_batch, uniform_columns, uniform_estimate,
                        {"status": "completed", "allocation_hash": allocation_hash},
                        preset.save_matrices,
                    )

            # Pilot ridge-leverage Nyström.
            rls_columns = select_landmarks_by_scores(
                approx_leverage,
                c,
                np.random.default_rng(stable_seed(budget_seed, "rls_columns")),
                include=pilot_columns,
            )
            rls_edges = column_edges(m, rls_columns)
            rls_allocation = allocate_total_with_reuse(
                rls_edges, eval_budget, existing_pilot, m,
                np.ones(len(rls_edges)), min_total=2,
            )
            if rls_allocation is not None:
                started = time.perf_counter()
                rls_batch = observe_edges(
                    rls_edges, rls_allocation, bank, estimator_cache,
                    p_hat, p_lower, p_upper,
                )
                rls_estimate = nystrom_from_columns(m, rls_columns, rls_edges, rls_batch.values)
                runtime = time.perf_counter() - started
                allocation_hash = hash_payload(rls_edges, rls_allocation)
                rows.append(
                    result_row(
                        identity=identity, method="pilot_rls_nystrom", status="completed",
                        K=K, estimate=rls_estimate, y=y, train=train, test=test,
                        ideal_accuracy=ideal_accuracy, batch=rls_batch, ncal=ncal,
                        nominal_budget=nominal_budget, columns=rls_columns,
                        target_rank=len(rls_columns), runtime=runtime,
                        effective_rank_value=erank, coherence_value=mu,
                        kernel_hash=kernel_hash, allocation_hash=allocation_hash,
                        extras={"beta_hat": beta_hat, "theorem_c_required": theorem_c_required},
                    )
                )
                if preset.save_arrays:
                    save_method_artifact(
                        output_dir / "artifacts" / config_id / budget_tag / "pilot_rls_nystrom.npz",
                        rls_batch, rls_columns, rls_estimate,
                        {"status": "completed", "allocation_hash": allocation_hash, "beta_hat": beta_hat},
                        preset.save_matrices,
                    )

            # CALF-U and CALF-W share acquisition, allocation, and exact observations.
            calf_edges = rls_edges
            # Probe each final edge with pilot_shots; pilot-column observations are reused.
            probe_existing = dict(existing_pilot)
            probe_total = np.asarray(
                [max(probe_existing.get(int(key), 0), preset.pilot_shots) for key in edge_keys(calf_edges, m)],
                dtype=np.int64,
            )
            if int(probe_total.sum()) <= eval_budget:
                probe_batch = observe_edges(
                    calf_edges, probe_total, bank, estimator_cache,
                    p_hat, p_lower, p_upper,
                )
                matrix_sensitivity = np.sqrt(
                    approx_leverage[calf_edges[:, 0]]
                    + approx_leverage[calf_edges[:, 1]]
                    + 1.0 / m
                )
                acquisition_weights = matrix_sensitivity * np.sqrt(
                    np.maximum(probe_batch.variances, 0.0)
                    + probe_batch.sensitivities**2
                    + 1e-10
                )
                extra_budget = eval_budget - int(probe_total.sum())
                calf_allocation = probe_total + allocate_integer(
                    extra_budget, acquisition_weights, min_each=0
                )
                started = time.perf_counter()
                calf_batch = observe_edges(
                    calf_edges, calf_allocation, bank, estimator_cache,
                    p_hat, p_lower, p_upper,
                )
                calf_init = nystrom_from_columns(
                    m, rls_columns, calf_edges, calf_batch.values
                )
                calf_u = weighted_psd_factorization(
                    m, target_rank, calf_edges, calf_batch.values,
                    calf_batch.variances + calf_batch.sensitivities**2,
                    calf_init, steps=preset.factorization_steps, weighted=False,
                )
                calf_u_runtime = time.perf_counter() - started
                started_w = time.perf_counter()
                calf_w = weighted_psd_factorization(
                    m, target_rank, calf_edges, calf_batch.values,
                    calf_batch.variances + calf_batch.sensitivities**2,
                    calf_init, steps=preset.factorization_steps, weighted=True,
                )
                calf_w_runtime = time.perf_counter() - started_w
                allocation_hash = hash_payload(calf_edges, calf_allocation)
                common_extras = {
                    "beta_hat": beta_hat,
                    "theorem_c_required": theorem_c_required,
                    "pilot_columns": len(pilot_columns),
                    "shared_calf_observations": True,
                }
                rows.append(
                    result_row(
                        identity=identity, method="CALF-U", status="completed",
                        K=K, estimate=calf_u, y=y, train=train, test=test,
                        ideal_accuracy=ideal_accuracy, batch=calf_batch, ncal=ncal,
                        nominal_budget=nominal_budget, columns=rls_columns,
                        target_rank=target_rank, runtime=calf_u_runtime,
                        effective_rank_value=erank, coherence_value=mu,
                        kernel_hash=kernel_hash, allocation_hash=allocation_hash,
                        extras=common_extras,
                    )
                )
                rows.append(
                    result_row(
                        identity=identity, method="CALF-W", status="completed",
                        K=K, estimate=calf_w, y=y, train=train, test=test,
                        ideal_accuracy=ideal_accuracy, batch=calf_batch, ncal=ncal,
                        nominal_budget=nominal_budget, columns=rls_columns,
                        target_rank=target_rank, runtime=calf_w_runtime,
                        effective_rank_value=erank, coherence_value=mu,
                        kernel_hash=kernel_hash, allocation_hash=allocation_hash,
                        extras=common_extras,
                    )
                )
                if preset.save_arrays:
                    for method_name, matrix in (("CALF-U", calf_u), ("CALF-W", calf_w)):
                        save_method_artifact(
                            output_dir / "artifacts" / config_id / budget_tag / f"{method_name}.npz",
                            calf_batch, rls_columns, matrix,
                            {
                                "status": "completed",
                                "allocation_hash": allocation_hash,
                                "beta_hat": beta_hat,
                                "shared_with": "CALF-W" if method_name == "CALF-U" else "CALF-U",
                            },
                            preset.save_matrices,
                        )

            # CALF-U-Certified: rescaled with-replacement sampling and operational abstention.
            certified_rng = np.random.default_rng(stable_seed(budget_seed, "certified_landmarks"))
            sampled_landmarks = certified_rng.choice(m, size=c, replace=True, p=probabilities).astype(int)
            unique_certified_columns = np.unique(sampled_landmarks)
            certified_edges = column_edges(m, unique_certified_columns)
            certified_probe = np.asarray(
                [max(existing_pilot.get(int(key), 0), preset.pilot_shots) for key in edge_keys(certified_edges, m)],
                dtype=np.int64,
            )
            if int(certified_probe.sum()) <= eval_budget:
                cert_probe_batch = observe_edges(
                    certified_edges, certified_probe, bank, estimator_cache,
                    p_hat, p_lower, p_upper,
                )
                certified_matrix_sensitivity = np.sqrt(
                    approx_leverage[certified_edges[:, 0]]
                    + approx_leverage[certified_edges[:, 1]]
                    + 1.0 / m
                )
                certified_weights = certified_matrix_sensitivity * np.sqrt(
                    np.maximum(cert_probe_batch.variances, 0.0)
                    + cert_probe_batch.sensitivities**2
                    + 1e-10
                )
                certified_extra = eval_budget - int(certified_probe.sum())
                certified_allocation = certified_probe + allocate_integer(
                    certified_extra, certified_weights, min_each=0
                )
                started = time.perf_counter()
                certified_batch = observe_edges(
                    certified_edges, certified_allocation, bank, estimator_cache,
                    p_hat, p_lower, p_upper,
                )
                positive_kernel_eigenvalues = eigvalsh(K)
                lambda_r_true = float(positive_kernel_eigenvalues[-target_rank])
                certified = certified_reconstruction(
                    m, sampled_landmarks, probabilities, certified_batch, target_rank,
                    oracle_audit_threshold=lambda_r_true / 4.0,
                )
                runtime = time.perf_counter() - started
                allocation_hash = hash_payload(certified_edges, certified_allocation)
                rows.append(
                    result_row(
                        identity=identity, method="CALF-U-Certified",
                        status=certified.status,
                        K=K, estimate=certified.matrix, y=y, train=train, test=test,
                        ideal_accuracy=ideal_accuracy, batch=certified_batch, ncal=ncal,
                        nominal_budget=nominal_budget, columns=unique_certified_columns,
                        target_rank=target_rank, runtime=runtime,
                        effective_rank_value=erank, coherence_value=mu,
                        kernel_hash=kernel_hash, allocation_hash=allocation_hash,
                        extras={
                            "beta_hat": beta_hat,
                            "theorem_c_required": theorem_c_required,
                            "sampled_landmarks_with_replacement": c,
                            "unique_sampled_landmarks": len(unique_certified_columns),
                            "retained_rank": certified.retained_rank,
                            "certified_threshold": certified.threshold,
                            "w_error_bound": certified.w_error_bound,
                            "rth_observed_eigenvalue": certified.rth_observed_eigenvalue,
                            "min_retained_eigenvalue": certified.min_retained_eigenvalue,
                            "oracle_audit_threshold": certified.oracle_audit_threshold,
                            "oracle_audit_retained_rank": certified.oracle_audit_retained_rank,
                            "oracle_audit_rel_spec": (
                                relative_spectral_error(certified.oracle_audit_matrix, K)
                                if certified.oracle_audit_matrix is not None else float("nan")
                            ),
                            "oracle_audit_rel_fro": (
                                relative_frobenius_error(certified.oracle_audit_matrix, K)
                                if certified.oracle_audit_matrix is not None else float("nan")
                            ),
                            "oracle_audit_offdiag_mae": (
                                off_diagonal_mae(certified.oracle_audit_matrix, K)
                                if certified.oracle_audit_matrix is not None else float("nan")
                            ),
                        },
                    )
                )
                if preset.save_arrays:
                    save_method_artifact(
                        output_dir / "artifacts" / config_id / budget_tag / "CALF-U-Certified.npz",
                        certified_batch, sampled_landmarks, certified.matrix,
                        {
                            "status": certified.status,
                            "allocation_hash": allocation_hash,
                            "beta_hat": beta_hat,
                            "retained_rank": certified.retained_rank,
                            "threshold": certified.threshold,
                            "w_error_bound": certified.w_error_bound,
                            "oracle_audit_threshold": certified.oracle_audit_threshold,
                            "oracle_audit_retained_rank": certified.oracle_audit_retained_rank,
                        },
                        preset.save_matrices,
                    )

            # Integrity checks per budget.
            budget_rows = [row for row in rows if row["budget_id"] == budget_id]
            hashes = {row["method"]: row["kernel_hash"] for row in budget_rows}
            common_kernel = len(set(hashes.values())) <= 1
            calf_rows = {row["method"]: row for row in budget_rows if row["method"] in {"CALF-U", "CALF-W"}}
            shared_calf = (
                len(calf_rows) == 2
                and calf_rows["CALF-U"]["allocation_hash"] == calf_rows["CALF-W"]["allocation_hash"]
                and calf_rows["CALF-U"]["observation_hash"] == calf_rows["CALF-W"]["observation_hash"]
            )
            within_budget = all(float(row["budget_utilization"]) <= 1.0000001 for row in budget_rows)
            integrity["checks"].append(
                {
                    "budget_id": budget_id,
                    "common_kernel": common_kernel,
                    "calf_u_w_shared_observations": shared_calf,
                    "all_methods_within_budget": within_budget,
                    "methods_present": sorted(row["method"] for row in budget_rows),
                }
            )

        pd.DataFrame(rows).to_csv(output_dir / "raw_results_checkpoint.csv", index=False)
        pd.DataFrame(calibrations).to_csv(output_dir / "calibration_checkpoint.csv", index=False)

    raw = pd.DataFrame(rows)
    calibration_df = pd.DataFrame(calibrations)
    raw.to_csv(output_dir / "raw_results.csv", index=False)
    calibration_df.to_csv(output_dir / "calibration_results.csv", index=False)

    if len(raw):
        summary = (
            raw.groupby(["m", "d", "n", "p", "budget_tag", "nominal_budget", "method"], dropna=False)
            .agg(
                runs=("status", "size"),
                completion_rate=("status", lambda values: float(np.mean(values == "completed"))),
                total_shots=("total_shots", "mean"),
                measured_entries=("measured_entries", "mean"),
                landmarks=("landmarks", "mean"),
                rel_spec_median=("rel_spec", "median"),
                rel_fro_median=("rel_fro", "median"),
                offdiag_mae_median=("offdiag_mae", "median"),
                accuracy_median=("accuracy", "median"),
                runtime_median=("runtime_sec", "median"),
                beta_hat_median=("beta_hat", "median"),
                budget_utilization_max=("budget_utilization", "max"),
            )
            .reset_index()
        )
    else:
        summary = pd.DataFrame()
    summary.to_csv(output_dir / "summary.csv", index=False)

    by_size = (
        raw.groupby(["m", "method"], dropna=False)
        .agg(
            runs=("status", "size"),
            completion_rate=("status", lambda values: float(np.mean(values == "completed"))),
            median_rel_spec=("rel_spec", "median"),
            median_rel_fro=("rel_fro", "median"),
            median_offdiag_mae=("offdiag_mae", "median"),
            median_total_shots=("total_shots", "median"),
            median_measured_entries=("measured_entries", "median"),
            median_runtime=("runtime_sec", "median"),
            median_beta_hat=("beta_hat", "median"),
        )
        .reset_index()
        if len(raw)
        else pd.DataFrame()
    )
    by_size.to_csv(output_dir / "summary_by_size_method.csv", index=False)

    integrity["completed_at_utc"] = utc_now()
    integrity["elapsed_seconds"] = time.perf_counter() - start
    integrity["base_configs_completed"] = config_counter
    integrity["rows"] = len(raw)
    integrity["all_common_kernel_checks_pass"] = all(check["common_kernel"] for check in integrity["checks"])
    integrity["all_calf_shared_checks_pass"] = all(
        check["calf_u_w_shared_observations"]
        for check in integrity["checks"]
        if {"CALF-U", "CALF-W"}.issubset(set(check["methods_present"]))
    )
    integrity["all_budget_checks_pass"] = all(check["all_methods_within_budget"] for check in integrity["checks"])
    integrity["raw_results_sha256"] = hashlib.sha256((output_dir / "raw_results.csv").read_bytes()).hexdigest()
    with open(output_dir / "integrity_checks.json", "w", encoding="utf-8") as handle:
        json.dump(integrity, handle, indent=2)

    metadata = {
        "created_at_utc": utc_now(),
        "purpose": "fresh shared-observation audit; not historical frozen-run reproduction",
        "preset": preset_name,
        "preset_config": asdict(preset),
        "base_seed": base_seed,
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy_available": True,
        "methods": list(METHODS),
        "shard_index": shard_index,
        "num_shards": num_shards,
        "elapsed_seconds": integrity["elapsed_seconds"],
    }
    with open(output_dir / "run_metadata.json", "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    make_figures(raw, by_size, output_dir / "figures")
    return raw, by_size, integrity


def make_figures(raw: pd.DataFrame, by_size: pd.DataFrame, figure_dir: Path) -> None:
    figure_dir.mkdir(parents=True, exist_ok=True)
    if not len(raw):
        return
    completed = raw[raw["status"] == "completed"]
    if len(completed):
        plot = completed.groupby(["method", "total_shots"], as_index=False)["rel_spec"].median()
        plt.figure(figsize=(8.0, 5.0))
        for method, group in plot.groupby("method"):
            plt.plot(group["total_shots"], group["rel_spec"], marker="o", label=method)
        plt.xscale("log")
        plt.yscale("log")
        plt.xlabel("Total shots including calibration")
        plt.ylabel("Median relative spectral error")
        plt.title("Fresh shared-observation audit")
        plt.legend(fontsize=7, ncol=2)
        plt.tight_layout()
        plt.savefig(figure_dir / "spectral_error_vs_total_shots.png", dpi=200)
        plt.close()

    certified = by_size[by_size["method"] == "CALF-U-Certified"]
    if len(certified):
        plt.figure(figsize=(7.2, 4.6))
        plt.plot(certified["m"], certified["completion_rate"], marker="o")
        plt.ylim(0.0, 1.05)
        plt.xlabel("Kernel size m")
        plt.ylabel("Completion rate")
        plt.title("CALF-U-Certified completion/abstention")
        plt.tight_layout()
        plt.savefig(figure_dir / "certified_completion_rate.png", dpi=200)
        plt.close()


def merge_shards(shard_dirs: Sequence[Path], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_frames = [pd.read_csv(path / "raw_results.csv") for path in shard_dirs]
    calibration_frames = [pd.read_csv(path / "calibration_results.csv") for path in shard_dirs]
    raw = pd.concat(raw_frames, ignore_index=True)
    calibration = pd.concat(calibration_frames, ignore_index=True)
    raw.to_csv(output_dir / "raw_results.csv", index=False)
    calibration.to_csv(output_dir / "calibration_results.csv", index=False)
    summary = (
        raw.groupby(["m", "method"], dropna=False)
        .agg(
            runs=("status", "size"),
            completion_rate=("status", lambda values: float(np.mean(values == "completed"))),
            median_rel_spec=("rel_spec", "median"),
            median_rel_fro=("rel_fro", "median"),
            median_total_shots=("total_shots", "median"),
        )
        .reset_index()
    )
    summary.to_csv(output_dir / "summary_by_size_method.csv", index=False)
    make_figures(raw, summary, output_dir / "figures")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=sorted(PRESETS), default="smoke")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--base-seed", type=int, default=20260725)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--max-base-configs", type=int)
    parser.add_argument("--merge-shards", nargs="*", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.merge_shards:
        merge_shards(args.merge_shards, args.output_dir)
        print(f"Merged output: {args.output_dir}")
        return
    raw, by_size, integrity = run_audit(
        preset_name=args.preset,
        output_dir=args.output_dir,
        base_seed=args.base_seed,
        shard_index=args.shard_index,
        num_shards=args.num_shards,
        max_base_configs=args.max_base_configs,
    )
    print(by_size.to_string(index=False))
    print(json.dumps({
        "rows": len(raw),
        "elapsed_seconds": integrity["elapsed_seconds"],
        "all_common_kernel_checks_pass": integrity["all_common_kernel_checks_pass"],
        "all_calf_shared_checks_pass": integrity["all_calf_shared_checks_pass"],
        "all_budget_checks_pass": integrity["all_budget_checks_pass"],
        "output_dir": str(args.output_dir),
    }, indent=2))


if __name__ == "__main__":
    main()
