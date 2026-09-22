#!/usr/bin/env python3
"""Experiments for Structured Perturbation Bounds for Bracket-Closed Matrix Subspaces.

Paper authors: Sooraj K.C. and Vivek Mishra.

Run all four experiments:
    python LAMA_all_experiments.py --cpu
Run selected experiments:
    python LAMA_all_experiments.py 1 4 --output results
Run a short installation check:
    python LAMA_all_experiments.py --smoke

Requires Python 3.10 or later, NumPy, SciPy, and Matplotlib.
This file runs independently of the supporting scripts and archived data.
Calculations use CPU float64. The output directory must be new or empty.

Experiments 1 and 2 study noise and spectral-gap dependence. Experiment 3
compares closure statistics. Experiment 4 implements Theorem 3.2 and includes
both graph-coordinate and transformation-data recovery trials. The separate
conditional iteration in Theorem 3.12 is not implemented here.

The default uses the paper's full settings. The smoke option reduces trial
counts and uses d=4 in Experiment 3. These reduced runs do not reproduce the
paper's tables. Floating-point results can differ across numerical libraries.

The relative tensor statistic is e_SC. Experiment 3 reports a sampled mean
square and the exhaustive basis maximum C_B. Thresholds are selected from
the observed samples. Convergence outside a sufficient radius is empirical.

No manuscript file is required to run the experiments.
"""


from pathlib import Path
from itertools import combinations
from contextlib import contextmanager, redirect_stdout, redirect_stderr
from datetime import datetime
import argparse
import csv
import os
import platform
import traceback
import scipy
from scipy.linalg import null_space

import sys, time, warnings, json
import numpy as np
from scipy.linalg import expm, logm
from scipy.linalg import svd as scipy_svd
from scipy.linalg import qr as scipy_qr
from scipy.linalg import orthogonal_procrustes

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# Array operations

_TORCH = False
_DEV = "cpu"
torch = None

class Backend:
    def __init__(self, use_gpu=False):
        self.use_torch = _TORCH and use_gpu
        self.device = torch.device(_DEV) if self.use_torch else "cpu"
        tag = f"PyTorch on {self.device}" if self.use_torch else "NumPy (CPU)"
        print(f"  Backend: {tag}")

    def to_backend(self, x):
        if self.use_torch:
            return torch.as_tensor(np.asarray(x, dtype=np.float32), device=self.device)
        return np.asarray(x, dtype=np.float64)

    def to_numpy(self, x):
        if self.use_torch and isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy()
        return np.asarray(x)

    def item(self, x):
        return x.item() if self.use_torch and isinstance(x, torch.Tensor) else float(x)

    def zeros(self, shape):
        return torch.zeros(shape, device=self.device) if self.use_torch else np.zeros(shape)

    def randn(self, *s):
        return torch.randn(*s, device=self.device) if self.use_torch else np.random.randn(*s)

    def rand(self, *s):
        return torch.rand(*s, device=self.device) if self.use_torch else np.random.rand(*s)

    def norm(self, x, ord="fro"):
        if self.use_torch:
            return torch.norm(x, p="fro") if ord == "fro" else torch.linalg.norm(x, ord=ord)
        return np.linalg.norm(x, ord=ord)

    def norm_batch(self, x):
        if self.use_torch:
            return torch.norm(x, dim=1, keepdim=True)
        return np.linalg.norm(x, axis=1, keepdims=True)

    def eigvalsh(self, x):
        return torch.linalg.eigvalsh(x) if self.use_torch else np.linalg.eigvalsh(x)

    def einsum(self, s, *o):
        return torch.einsum(s, *o) if self.use_torch else np.einsum(s, *o)

    def expm_batch(self, X):
        if self.use_torch:
            return torch.linalg.matrix_exp(X)
        return np.array([expm(X[i]) for i in range(X.shape[0])])

    def logm_batch(self, T):
        if self.use_torch:
            ev, V = torch.linalg.eig(T)
            return torch.bmm(torch.bmm(V, torch.diag_embed(torch.log(ev))),
                             torch.linalg.inv(V)).real
        r = np.zeros_like(T)
        for i in range(T.shape[0]):
            L = logm(T[i])
            r[i] = L.real if np.iscomplexobj(L) else L
        return r

    def svd(self, x, full_matrices=False):
        if self.use_torch:
            return torch.linalg.svd(x, full_matrices=full_matrices)
        return scipy_svd(x, full_matrices=full_matrices)

    def qr(self, x):
        if self.use_torch:
            return torch.linalg.qr(x)
        return scipy_qr(x, mode="economic")

    def stack(self, arrays, axis=0):
        return torch.stack(arrays, dim=axis) if self.use_torch else np.stack(arrays, axis=axis)


_backend = None

def get_backend(use_gpu=False):
    global _backend
    if _backend is None:
        _backend = Backend(use_gpu)
    return _backend


# ALGEBRA BASES (cached -- built once, reused across all trials)

_basis_cache = {}

def so_basis(d, be=None):
    if be is None: be = get_backend()
    key = ("so", d)
    if key in _basis_cache:
        return _basis_cache[key]
    k = d * (d - 1) // 2
    b = np.zeros((k, d, d))
    idx = 0
    s = 1.0 / np.sqrt(2.0)
    for i in range(d):
        for j in range(i + 1, d):
            b[idx, i, j] = s; b[idx, j, i] = -s; idx += 1
    result = be.to_backend(b)
    _basis_cache[key] = result
    return result


def sl_basis(d, be=None):
    if be is None: be = get_backend()
    key = ("sl", d)
    if key in _basis_cache:
        return _basis_cache[key]
    mats = []
    for i in range(d):
        for j in range(d):
            if i != j:
                B = np.zeros((d, d)); B[i, j] = 1.0; mats.append(B)
    for i in range(d - 1):
        B = np.zeros((d, d)); B[i, i] = 1.0; B[i + 1, i + 1] = -1.0
        mats.append(B / np.linalg.norm(B))
    k = d * d - 1
    Q, R = scipy_qr(np.array([m.ravel() for m in mats]).T, mode="economic")
    keep = np.abs(np.diag(R)) > 1e-12
    Q = Q[:, keep][:, :k]
    result = be.to_backend(Q.T.reshape(k, d, d))
    _basis_cache[key] = result
    return result


def sp_basis(d, be=None):
    if be is None: be = get_backend()
    assert d % 2 == 0
    key = ("sp", d)
    if key in _basis_cache:
        return _basis_cache[key]
    h = d // 2
    mats = []
    for i in range(h):
        for j in range(h):
            X = np.zeros((d, d)); X[i, j] = 1; X[h + j, h + i] = -1
            n = np.linalg.norm(X)
            if n > 1e-10: mats.append(X / n)
    for i in range(h):
        for j in range(i, h):
            X = np.zeros((d, d))
            if i == j: X[i, h + j] = 1
            else: X[i, h + j] = X[j, h + i] = 1 / np.sqrt(2)
            n = np.linalg.norm(X)
            if n > 1e-10: mats.append(X / n)
    for i in range(h):
        for j in range(i, h):
            X = np.zeros((d, d))
            if i == j: X[h + i, j] = 1
            else: X[h + i, j] = X[h + j, i] = 1 / np.sqrt(2)
            n = np.linalg.norm(X)
            if n > 1e-10: mats.append(X / n)
    k = d * (d + 1) // 2
    Q, R = scipy_qr(np.array([m.ravel() for m in mats[:k]]).T, mode="economic")
    keep = np.abs(np.diag(R)) > 1e-12
    Q = Q[:, keep][:, :k]
    result = be.to_backend(Q.T.reshape(k, d, d))
    _basis_cache[key] = result
    return result


def get_algebra_basis(name, d, be=None):
    if name == "so": return so_basis(d, be)
    elif name == "sl": return sl_basis(d, be)
    elif name == "sp": return sp_basis(d, be)
    else: raise ValueError(name)


def algebra_dimension(name, d):
    if name == "so": return d * (d - 1) // 2
    elif name == "sl": return d * d - 1
    elif name == "sp": return d * (d + 1) // 2
    else: raise ValueError(name)


# METRICS

def project_to_algebra(X, basis, be=None):
    """Project X onto span(basis) via Frobenius inner products."""
    if be is None: be = get_backend()
    k, d, _ = basis.shape
    squeeze = (len(X.shape) == 2)
    if squeeze:
        X = X.unsqueeze(0) if be.use_torch else X[np.newaxis]
    n = X.shape[0]
    bf = basis.reshape(k, d * d)
    xf = X.reshape(n, d * d)
    if be.use_torch:
        P = torch.mm(torch.mm(xf, bf.T), bf).reshape(n, d, d)
    else:
        P = ((xf @ bf.T) @ bf).reshape(n, d, d)
    return P[0] if squeeze else P


_MAX_PAIRS = 5000  # MC samples for large-k closure defect

# Dedicated generator for Monte Carlo pair sampling and synthetic basis
# construction. Kept separate from the global NumPy stream so that results do
# not depend on how many draws other parts of the program have consumed, which
# is what made Experiment 3 non-reproducible across runs.
_AUX_RNG = np.random.default_rng(20250911)


def reset_aux_rng(seed=20250911):
    """Reseed the auxiliary generator. Call at the start of each experiment."""
    global _AUX_RNG
    _AUX_RNG = np.random.default_rng(seed)

def closure_defect(basis, be=None):
    """Mean-square residual = (1/k^2) sum_{ij} ||[Bi,Bj] - P_S([Bi,Bj])||^2.
    Exact for k <= ~70; Monte Carlo sampled for large k."""
    if be is None: be = get_backend()
    k, d, _ = basis.shape

    if k * k <= _MAX_PAIRS:
        return _closure_defect_full(basis, be)

    # Monte Carlo: sample random (i,j) pairs
    m = _MAX_PAIRS
    idx_i = _AUX_RNG.integers(0, k, size=m)
    idx_j = _AUX_RNG.integers(0, k, size=m)

    if be.use_torch:
        Bi = basis[idx_i]; Bj = basis[idx_j]
        brackets = torch.bmm(Bi, Bj) - torch.bmm(Bj, Bi)
        bk = brackets.reshape(m, d * d)
        bf = basis.reshape(k, d * d)
        proj = torch.mm(torch.mm(bk, bf.T), bf)
        return torch.sum((bk - proj) ** 2) / m
    else:
        b = be.to_numpy(basis)
        Bi = b[idx_i]; Bj = b[idx_j]
        brackets = Bi @ Bj - Bj @ Bi
        bk = brackets.reshape(m, d * d)
        bf = b.reshape(k, d * d)
        proj = (bk @ bf.T) @ bf
        return float(np.sum((bk - proj) ** 2) / m)


def _closure_defect_full(basis, be):
    """Non-MC mean square leakage for small k. See closure_defect_np for the
    exact quantity returned and how it relates to the paper's C(S)."""
    k, d, _ = basis.shape
    if be.use_torch:
        Bi = basis.unsqueeze(1); Bj = basis.unsqueeze(0)
        bk = (torch.matmul(Bi, Bj) - torch.matmul(Bj, Bi)).reshape(k * k, d * d)
        bf = basis.reshape(k, d * d)
        proj = torch.mm(torch.mm(bk, bf.T), bf)
        return torch.sum((bk - proj) ** 2) / (k * k)
    else:
        b = be.to_numpy(basis)
        bk = (b[:, np.newaxis] @ b[np.newaxis] - b[np.newaxis] @ b[:, np.newaxis]).reshape(k * k, d * d)
        bf = b.reshape(k, d * d)
        proj = (bk @ bf.T) @ bf
        return float(np.sum((bk - proj) ** 2) / (k * k))


def closure_defect_np(basis):
    """Mean square leakage over basis pairs: (1/k^2) * sum_ij ||[Bi,Bj] - P[Bi,Bj]||_F^2.

    NOTE: this is the SQUARE of an RMS over basis pairs, not the paper's
    C(S) (a sup over the unit ball) nor C_B(S) (a maximum over basis pairs).
    Experiment 1 uses this full statistic. Experiment 3 uses closure_defect,
    which samples pairs for large k. A sampled estimate cannot replace the
    full average in a deterministic upper bound for the closure defect.
    """
    k, d, _ = basis.shape
    bk = (basis[:, np.newaxis] @ basis[np.newaxis] -
          basis[np.newaxis] @ basis[:, np.newaxis]).reshape(k * k, d * d)
    bf = basis.reshape(k, d * d)
    proj = (bk @ bf.T) @ bf
    return float(np.sum((bk - proj) ** 2) / (k * k))


def structure_constants_np(basis):
    k, d, _ = basis.shape
    brackets = (basis[:, np.newaxis] @ basis[np.newaxis] -
                basis[np.newaxis] @ basis[:, np.newaxis]).reshape(k, k, d * d)
    return np.einsum("ijd,ld->ijl", brackets, basis.reshape(k, d * d))


def grassmannian_distance(basis1, basis2):
    """d_Grass = sin(max principal angle)."""
    k1, d, _ = basis1.shape; k2 = basis2.shape[0]
    B1 = basis1.reshape(k1, d * d).T; B2 = basis2.reshape(k2, d * d).T
    Q1, _ = scipy_qr(B1, mode='economic'); Q2, _ = scipy_qr(B2, mode='economic')
    _, s, _ = scipy_svd(Q1.T @ Q2)
    min_k = min(k1, k2)
    angles = np.arccos(np.clip(s[:min_k], 0, 1))
    if k1 != k2:
        angles = np.concatenate([angles, np.full(abs(k1 - k2), np.pi / 2)])
    return float(np.sin(np.max(angles))) if len(angles) > 0 else 0.0


def structure_constant_distance(basis_hat, basis_true):
    """Relative error e_SC after ambient-frame Procrustes alignment."""
    k_hat, d, _ = basis_hat.shape
    k_true = basis_true.shape[0]
    k = min(k_hat, k_true)
    V_hat = basis_hat[:k].reshape(k, d * d).T
    V_true = basis_true[:k].reshape(k, d * d).T
    R, _ = orthogonal_procrustes(V_hat, V_true)
    aligned = (V_hat @ R).T.reshape(k, d, d)
    c_hat = structure_constants_np(aligned)
    c_true = structure_constants_np(basis_true[:k])
    return np.linalg.norm(c_hat - c_true) / (np.linalg.norm(c_true) + 1e-10)


def orthonormalize_generators(generators, be=None):
    if be is None: be = get_backend()
    if be.use_torch:
        n, d, _ = generators.shape
        U, s, _ = torch.linalg.svd(generators.reshape(n, d * d).T, full_matrices=False)
        tol = 1e-10 * s[0]
        k = int(torch.sum(s > tol).item())
        if k == 0: return be.zeros((1, d, d)), 0
        return U[:, :k].T.reshape(k, d, d), k
    else:
        gen = be.to_numpy(generators)
        n, d, _ = gen.shape
        U, s, _ = scipy_svd(gen.reshape(n, d * d).T, full_matrices=False)
        tol = 1e-10 * s[0] if len(s) > 0 else 1e-10
        k = int(np.sum(s > tol))
        if k == 0: return np.zeros((1, d, d)), 0
        return U[:, :k].T.reshape(k, d, d), k


# Data generation

def generate_lie_data_numpy(basis, n, M, delta, d, rng, gap_control=1.0):
    """Generate T_i = exp(X_i + E_i).  Pure numpy for Exp 1-2.
    gap_control < 1 concentrates data in fewer directions (smaller gamma)."""
    k = basis.shape[0]
    T = np.zeros((n, d, d))
    X_true = np.zeros((n, d, d))
    for i in range(n):
        weights = np.array([gap_control ** (j / max(k - 1, 1)) for j in range(k)])
        alpha = rng.standard_normal(k) * weights
        norm_alpha = np.linalg.norm(alpha)
        if norm_alpha > 1e-15:
            alpha *= M * rng.uniform(0.5, 1.0) / norm_alpha
        X_i = np.einsum("l,lij->ij", alpha, basis)
        X_true[i] = X_i
        E_i = rng.normal(0.0, delta / d, size=(d, d))
        T[i] = expm(X_i + E_i)
    return T, X_true


def recover_subspace(T, k, d):
    """Recover k-dim subspace via matrix logarithm + SVD."""
    n = T.shape[0]
    X_hat = np.zeros((n, d, d))
    for i in range(n):
        X_hat[i] = logm(T[i]).real
    gen_mat = X_hat.reshape(n, d * d).T   # (d^2, n)
    U, s, _ = scipy_svd(gen_mat, full_matrices=False)
    k_eff = min(k, U.shape[1])
    basis_hat = U[:, :k_eff].T.reshape(k_eff, d, d)
    s_padded = np.zeros(max(k + 1, len(s)))
    s_padded[:len(s)] = s
    return basis_hat, s_padded, X_hat


def be_to_numpy_basis(name, d):
    """Get basis as pure numpy array."""
    be = get_backend()
    return be.to_numpy(get_algebra_basis(name, d, be))


# -- Non-Lie data generation (for Exp 3) --

def generate_non_lie_basis(data_type, d, be=None):
    """Construct a comparison basis for the closure-residual experiment."""
    if be is None: be = get_backend()
    if data_type == "random":
        k = d * (d - 1) // 2
        Q, _ = scipy_qr(_AUX_RNG.standard_normal((d * d, k)), mode="economic")
        return be.to_backend(Q.T[:k].reshape(k, d, d))
    elif data_type == "symmetric":
        # A random k-dimensional subspace of Sym(d), k = dim so(d), so that this
        # class has the SAME dimension as the positive class. (Sym(d) itself has
        # dimension d(d+1)/2 > k.) Before noise, [S, T] is skew-symmetric
        # and orthogonal to this symmetric subspace; its norm is the leakage.
        k = d * (d - 1) // 2
        mats = []
        for _ in range(k):
            S = _AUX_RNG.standard_normal((d, d)); S = 0.5 * (S + S.T)
            mats.append(S.ravel())
        Q, _ = scipy_qr(np.array(mats).T, mode="economic")
        return be.to_backend(Q.T[:k].reshape(k, d, d))
    elif data_type == "mixture":
        basis_so_np = be.to_numpy(so_basis(d, be))
        k_so = basis_so_np.shape[0]
        extra = _AUX_RNG.standard_normal((d, d)); extra = 0.5 * (extra + extra.T)
        ef = extra.ravel(); sf = basis_so_np.reshape(k_so, d * d)
        ef -= (ef @ sf.T) @ sf; extra = ef.reshape(d, d)
        extra /= (np.linalg.norm(extra) + 1e-10)
        # Replace the last so(d) generator with the symmetric direction so the
        # class keeps dimension k = dim so(d): (k-1) skew directions + 1 symmetric.
        mixed = basis_so_np.copy(); mixed[-1] = extra
        return be.to_backend(mixed)
    elif data_type == "perturbed_lie":
        basis_so_np = be.to_numpy(so_basis(d, be))
        k = basis_so_np.shape[0]
        p = basis_so_np.copy()
        for i in range(min(k, 5)):
            sym = _AUX_RNG.standard_normal((d, d)); sym = 0.5 * (sym + sym.T)
            p[i] += sym / np.linalg.norm(sym) * 0.15
        Q, _ = scipy_qr(p.reshape(k, d * d).T, mode="economic")
        return be.to_backend(Q.T[:k].reshape(k, d, d))
    else:
        raise ValueError(data_type)


# EXPERIMENT 1: Stability Analysis
# so(16), n=200, M=0.5, 20 trials
# Illustrates noise dependence; the theorem is a conditional upper bound

def generator_trial_diagnostics(T, X_true, X_hat, k, observed_svals, d_grass):
    """Check the generator-space sufficient condition on one realized trial.

    The theorem can use either data set as reference. Record both gaps, and
    report a bound check only when the corresponding sufficient condition
    holds. The observed transformation radius is descriptive here; no
    near-identity hypothesis is needed for the generator-space statement.
    """
    n, d, _ = X_true.shape
    true_svals = scipy_svd(X_true.reshape(n, d * d).T, compute_uv=False)

    def gap(svals):
        return float(svals[k - 1] - (svals[k] if k < len(svals) else 0.0))

    delta_X = float(np.max(np.linalg.norm(X_hat - X_true, axis=(1, 2))))
    gamma_true, gamma_noisy = gap(true_svals), gap(observed_svals)
    numerator = 2 * np.sqrt(n) * delta_X
    result = {
        "delta_X": delta_X, "gamma_true": gamma_true, "gamma": gamma_noisy,
        "rho": float(max(np.linalg.norm(t - np.eye(d), ord=2) for t in T)),
    }
    for label, gamma in [("true", gamma_true), ("noisy", gamma_noisy)]:
        positive_gap = bool(np.isfinite(gamma) and gamma > 0)
        ratio = float(numerator / gamma) if positive_gap else None
        holds = bool(positive_gap and np.isfinite(numerator) and numerator <= gamma)
        result["gap_ratio_" + label] = ratio
        result["smallness_" + label] = holds
        result["d_grass_bound_" + label] = ratio if holds else None
        result["bound_holds_" + label] = bool(d_grass <= ratio + 1e-10) if holds else None
    return result


def print_generator_diagnostics(rows, setting_name):
    """Summarize per-trial checks without using nominal noise or averaged gaps."""
    print("\n  Realized generator-space checks: 2*sqrt(n)*delta_X <= gap")
    for setting, trials in rows.items():
        total = len(trials)
        counts = [sum(row["smallness_" + side] for row in trials) for side in ["true", "noisy"]]
        checked = [sum(row["bound_holds_" + side] is True for row in trials) for side in ["true", "noisy"]]
        print(f"    {setting_name}={setting:g}: condition satisfied (true/noisy reference) "
              f"{counts[0]}/{total}, {counts[1]}/{total}; "
              f"measured subspace bound holds in {checked[0]}/{counts[0]}, {checked[1]}/{counts[1]} applicable trials")
        print(f"      max delta_X={max(row['delta_X'] for row in trials):.6g}; "
              f"min gap true/noisy={min(row['gamma_true'] for row in trials):.6g}/"
              f"{min(row['gamma'] for row in trials):.6g}; "
              f"max observed transformation radius={max(row['rho'] for row in trials):.6g}")
    print("  The transformation radius is descriptive; these generator-space checks do not require near-identity.")
    print("  No prescribed slope or neighborhood compatibility is tested by these checks.")


def run_experiment_1(n_trials=20, seed=42, use_gpu=False):
    reset_aux_rng(42)
    _ = get_backend(use_gpu)
    print("EXPERIMENT 1: Stability Analysis [so(16), n=200, M=0.5]")

    d, n, M = 16, 200, 0.5
    k = algebra_dimension("so", d)  # 120
    basis_true = be_to_numpy_basis("so", d)
    deltas = [1e-4, 1e-3, 1e-2, 1e-1]

    res = {delta: {"d_grass": [], "d_sc": [], "rho": [], "gamma": []}
           for delta in deltas}
    diagnostics = {delta: [] for delta in deltas}

    for trial in range(n_trials):
        rng = np.random.default_rng(seed + trial)
        for delta in deltas:
            T, X_true = generate_lie_data_numpy(basis_true, n, M, delta, d, rng)
            bh, svals, X_hat = recover_subspace(T, k, d)
            res[delta]["d_grass"].append(grassmannian_distance(bh, basis_true))
            res[delta]["d_sc"].append(structure_constant_distance(bh, basis_true))
            row = generator_trial_diagnostics(T, X_true, X_hat, k, svals, res[delta]["d_grass"][-1])
            row.update(trial=trial + 1, seed=seed + trial, d_grass=float(res[delta]["d_grass"][-1]),
                       e_SC=float(res[delta]["d_sc"][-1]))
            diagnostics[delta].append(row)
            res[delta]["rho"].append(row["rho"])
            res[delta]["gamma"].append(row["gamma"])
        if (trial + 1) % 5 == 0:
            print(f"    trial {trial + 1}/{n_trials}")

    # Table
    print(f"\n  Table: Estimation error vs noise level for so(16), n=200, {n_trials} trials")
    print(f"  {'delta_noise':>12s}  {'d_Grass':>12s}  {'e_SC':>12s}  {'dG ratio':>8s}")
    prev_dg = None
    mean_dg, mean_ds = [], []
    for delta in deltas:
        dg = np.mean(res[delta]["d_grass"])
        ds = np.mean(res[delta]["d_sc"])
        mean_dg.append(dg); mean_ds.append(ds)
        ratio = f"{dg / prev_dg:.1f}x" if prev_dg else "--"
        print(f"  {delta:>12.0e}  {dg:>12.2e}  {ds:>12.2e}  {ratio:>8s}")
        prev_dg = dg

    slope = np.polyfit(np.log10(deltas), np.log10(mean_dg), 1)[0]
    print(f"  Fitted slope: {slope:.2f}  (empirical slope)")
    tensor_slope = np.polyfit(np.log10(deltas), np.log10(mean_ds), 1)[0]
    print(f"  Relative tensor e_SC slope: {tensor_slope:.2f} (empirical)")
    _RESULTS[1] = f"Grassmannian slope {slope:.2f}; relative tensor slope {tensor_slope:.2f}"

    print_generator_diagnostics(diagnostics, "delta_noise")
    with open("exp1_trials.json", "w") as stream:
        json.dump(diagnostics, stream, indent=2, allow_nan=False)

    # Figure 1
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5))
    ax1.loglog(deltas, mean_dg, "o-", color="tab:blue", lw=2, ms=8)
    ax1.loglog(deltas, [mean_dg[0] * (d_ / deltas[0]) for d_ in deltas],
               "--", color="gray", alpha=.5, label="slope 1 reference")
    ax1.set_xlabel(r"Noise scale $\delta_{\mathrm{noise}}$", fontsize=12)
    ax1.set_ylabel(r"$d_{\mathrm{Grass}}(\hat{\mathfrak{g}}, \mathfrak{g})$", fontsize=12)
    ax1.set_title(f"Grassmannian distance  (slope = {slope:.2f})")
    ax1.legend(); ax1.grid(True, alpha=.3)

    cd_list = []
    for delta in deltas:
        rng_cd = np.random.default_rng(seed)
        T_cd, _ = generate_lie_data_numpy(basis_true, n, M, delta, d, rng_cd)
        bh_cd, _, _ = recover_subspace(T_cd, k, d)
        cd_list.append(closure_defect_np(bh_cd))
    ax2.loglog(deltas, cd_list, "s-", color="tab:orange", lw=2, ms=8)
    ax2.set_xlabel(r"Noise scale $\delta_{\mathrm{noise}}$", fontsize=12)
    ax2.set_ylabel(r"Mean square $\widehat{\mathcal{C}}_{\mathrm{avg}}$", fontsize=12)
    ax2.set_title("Full mean-square closure residual"); ax2.grid(True, alpha=.3)
    fig.suptitle("Experiment 1: Stability Analysis -- so(16)", fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig("exp1_stability.png", dpi=150, bbox_inches="tight"); plt.close()
    print("\n  Saved exp1_stability.png")

    np.savez("exp1_results.npz",
             delta_noise=np.array(deltas), d_grass=np.array(mean_dg, dtype=np.float64),
             d_grass_std=np.array([np.std(res[d_]["d_grass"]) for d_ in deltas]),
             e_SC=np.array(mean_ds),
             gamma=np.array([np.mean(res[d_]["gamma"]) for d_ in deltas]),
             closure_mean_square=np.array(cd_list), closure_plot_seed=seed)
    return res


# EXPERIMENT 2: Spectral Gap Dependence
# so(8), delta=1e-3, 20 trials
# Illustrates gap dependence of the relative Procrustes tensor statistic

def run_experiment_2(n_trials=20, seed=100, use_gpu=False):
    reset_aux_rng(100)
    _ = get_backend(use_gpu)
    print("EXPERIMENT 2: Spectral Gap Dependence [so(8), delta=1e-3]")

    d, n, M, delta = 8, 100, 0.5, 1e-3
    k = algebra_dimension("so", d)  # 28
    basis_true = be_to_numpy_basis("so", d)
    gap_controls = [0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0]

    res = {gc: {"gamma": [], "d_sc": []} for gc in gap_controls}
    diagnostics = {gc: [] for gc in gap_controls}

    for trial in range(n_trials):
        rng = np.random.default_rng(seed + trial)
        for gc in gap_controls:
            T, X_true = generate_lie_data_numpy(basis_true, n, M, delta, d, rng, gap_control=gc)
            bh, svals, X_hat = recover_subspace(T, k, d)
            gamma = svals[min(k - 1, len(svals) - 1)] - (svals[k] if len(svals) > k else 0.0)
            ds = structure_constant_distance(bh, basis_true)
            res[gc]["gamma"].append(gamma)
            res[gc]["d_sc"].append(ds)
            dg = grassmannian_distance(bh, basis_true)
            row = generator_trial_diagnostics(T, X_true, X_hat, k, svals, dg)
            row.update(trial=trial + 1, seed=seed + trial, d_grass=float(dg), e_SC=float(ds))
            diagnostics[gc].append(row)
        if (trial + 1) % 5 == 0:
            print(f"    trial {trial + 1}/{n_trials}")

    # Table
    print(f"\n  Table: Structure constant error vs spectral gap, so(8), delta=1e-3")
    print(f"  {'Gap ctrl':>8s}  {'gamma':>10s}  {'1/gamma':>10s}  {'e_SC':>12s}")
    gammas, inv_gammas, d_scs = [], [], []
    for gc in gap_controls:
        g = np.mean(res[gc]["gamma"])
        ds = np.mean(res[gc]["d_sc"])
        gammas.append(g); inv_gammas.append(1.0 / g); d_scs.append(ds)
        print(f"  {gc:>8.1f}  {g:>10.4f}  {1 / g:>10.1f}  {ds:>12.2e}")

    slope = np.polyfit(np.log10(inv_gammas), np.log10(d_scs), 1)[0]
    print(f"  Fitted slope (e_SC vs 1/gamma): {slope:+.2f}  (empirical slope)")
    _RESULTS[2] = f"slope = {slope:+.2f}"

    print_generator_diagnostics(diagnostics, "gap control")
    with open("exp2_trials.json", "w") as stream:
        json.dump(diagnostics, stream, indent=2, allow_nan=False)

    # Figure 2
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5))
    ax1.loglog(gammas, d_scs, "o-", color="tab:red", lw=2, ms=8)
    ax1.set_xlabel(r"$\gamma$", fontsize=12)
    ax1.set_ylabel(r"$e_{\mathrm{SC}}$", fontsize=12)
    ax1.set_title(r"$e_{\mathrm{SC}}$ vs $\gamma$"); ax1.grid(True, alpha=.3)

    ax2.loglog(inv_gammas, d_scs, "o-", color="tab:red", lw=2, ms=8)
    x_fit = np.logspace(np.log10(min(inv_gammas)), np.log10(max(inv_gammas)), 50)
    ax2.loglog(x_fit, d_scs[0] * (x_fit / inv_gammas[0]) ** slope,
               "--", color="gray", alpha=.5, label=f"slope = {slope:+.2f}")
    ax2.set_xlabel(r"$1/\gamma$", fontsize=12)
    ax2.set_ylabel(r"$e_{\mathrm{SC}}$", fontsize=12)
    ax2.set_title(f"Fitted slope = {slope:+.2f}")
    ax2.legend(); ax2.grid(True, alpha=.3)
    fig.suptitle("Experiment 2: Spectral Gap Dependence -- so(8)", fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig("exp2_spectral_gap.png", dpi=150, bbox_inches="tight"); plt.close()
    print("\n  Saved exp2_spectral_gap.png")

    np.savez("exp2_results.npz",
             gap_controls=np.array(gap_controls),
             gamma=np.array(gammas), e_SC=np.array(d_scs))
    return res


# EXPERIMENT 3: Closure Residuals for Selected Subspaces
# d=32, n=100, delta=1e-3, 50 trials
# Empirical separation of selected samples; does not prove compatibility

def basis_closure_defect_max(basis_np, chunk=4096):
    """Theorem 3.1(iii) statistic: max over i<j of ||[Bi,Bj] - P_S [Bi,Bj]||_F.

    Exact over all C(k,2) unordered pairs -- the diagonal vanishes and j<i
    duplicates the same norm by antisymmetry, so ordered pairs are never needed.
    Batched so that memory stays at chunk * d^2 doubles regardless of k.
    """
    k, d, _ = basis_np.shape
    Bf = basis_np.reshape(k, d * d)               # orthonormal rows
    iu, ju = np.triu_indices(k, k=1)              # i<j
    best = 0.0
    for s0 in range(0, iu.size, chunk):
        i = iu[s0:s0 + chunk]; j = ju[s0:s0 + chunk]
        Bi = basis_np[i]; Bj = basis_np[j]
        br = (Bi @ Bj - Bj @ Bi).reshape(-1, d * d)
        resid = br - (br @ Bf.T) @ Bf              # (I - P_S)[Bi, Bj]
        best = max(best, float(np.sqrt((resid ** 2).sum(axis=1)).max()))
    return best


def _closure_after_noise(basis_np, delta, be):
    """Noise, QR, and residual evaluation for one Experiment 3 candidate.

    Take a complete k-element basis (k = d(d-1)/2 for the so(d)-sized classes,
    d^2-1 for sl), add i.i.d. Gaussian noise of scale delta to every entry,
    re-orthonormalize by QR, and evaluate the closure statistic on the full
    k-dimensional subspace. The sl(d) reference has a different dimension, and the three-generator
    modification is redrawn for each trial. The same noise-and-QR operation
    is used after constructing each candidate.
    """
    k = basis_np.shape[0]
    d = basis_np.shape[1]
    noise = _AUX_RNG.standard_normal(basis_np.shape) * delta
    bn = basis_np + noise
    M = bn.reshape(k, d * d).T
    # Acceptance check: the noisy basis must have full rank k. A rank-deficient
    # negative would make the QR output partly arbitrary and could fake a clean
    # separation, so we measure the rank explicitly rather than trusting QR.
    sv = np.linalg.svd(M, compute_uv=False)
    rank = int(np.sum(sv > sv[0] * max(M.shape) * np.finfo(float).eps * 1e3))
    Q, _ = np.linalg.qr(M)
    basis_noisy_np = Q.T[:k].reshape(k, d, d)
    basis_noisy = be.to_backend(basis_noisy_np)
    rms2 = be.item(closure_defect(basis_noisy, be))
    cmax = basis_closure_defect_max(basis_noisy_np)
    return rms2, cmax, rank


def _run_class(name, basis_np, delta, n_trials, be, diag):
    """Run a fixed initial basis through repeated noise-and-QR trials."""
    k = basis_np.shape[0]
    vals, maxs, ranks = [], [], []
    _CLASS_TRIALS[name] = []
    for trial in range(n_trials):
        state = _AUX_RNG.bit_generator.state
        c, cm, r = _closure_after_noise(basis_np, delta, be)
        vals.append(c); maxs.append(cm); ranks.append(r)
        _CLASS_TRIALS[name].append(dict(trial=trial+1, k=k, rank=r,
                                      mean_square=c, C_B=cm, delta_noise=delta,
                                      rng_state_before_noise=state))
        if (trial+1) % 10 == 0 or trial+1 == n_trials:
            print(f"    {name}: trial {trial+1}/{n_trials}", flush=True)
    vals = np.array(vals); maxs = np.array(maxs)
    diag.append(dict(cls=name, k=k, delta=delta, rank_min=min(ranks), rank_max=max(ranks),
                     mean=vals.mean(), std=vals.std(), lo=vals.min(), hi=vals.max(),
                     mmean=maxs.mean(), mstd=maxs.std(), mlo=maxs.min(), mhi=maxs.max()))
    _MAXSTAT[name] = list(maxs)
    return list(vals)


# Per-class max-based defect (Theorem 3.1(iii)); filled by _run_class.
_MAXSTAT = {}
_CLASS_TRIALS = {}


def _print_diagnostics(diag):
    print("\n  Design checks: dimension, nominal noise scale, rank, and residuals")
    print(f"  {'class':14s} {'k':>5s} {'delta':>8s} {'rank':>9s} | {'MS mean':>10s} {'MS std':>9s} {'MS min':>10s} {'MS max':>10s} | {'C_B mean':>10s} {'C_B std':>9s} {'C_B min':>10s} {'C_B max':>10s}")
    bad = []
    for r in diag:
        rk = f"{r['rank_min']}" if r['rank_min'] == r['rank_max'] else f"{r['rank_min']}-{r['rank_max']}"
        flag = "" if r['rank_min'] == r['k'] else "  <-- RANK DEFICIENT"
        if flag: bad.append(r['cls'])
        print(f"  {r['cls']:14s} {r['k']:5d} {r['delta']:8.0e} {rk:>9s} | {r['mean']:10.3e} {r['std']:9.2e} {r['lo']:10.3e} {r['hi']:10.3e} | "
              f"{r['mmean']:10.3e} {r['mstd']:9.2e} {r['mlo']:10.3e} {r['mhi']:10.3e}{flag}")
    ks = {r['k'] for r in diag if r['cls'] != 'sl'}
    ds = {r['delta'] for r in diag}
    print(f"  same k across so-sized classes: {'YES' if len(ks)==1 else 'NO ' + str(sorted(ks))}   |   "
          f"same delta: {'YES' if len(ds)==1 else 'NO'}   |   full rank everywhere: {'YES' if not bad else 'NO ' + str(bad)}")
    return not bad and len(ks) == 1 and len(ds) == 1


def run_experiment_3(d=32, delta=1e-3, n_trials=50, use_gpu=False):
    reset_aux_rng(7)
    _MAXSTAT.clear()
    _CLASS_TRIALS.clear()
    be = get_backend(use_gpu)
    print("EXPERIMENT 3: Closure Residuals for Selected Subspaces")
    print(f"d={d}, delta={delta}, trials={n_trials}  (all classes: full k-dim basis + noise + QR)\n")
    diag = []

    lie_closure, non_lie_closure = {}, {}

    # Perturbed reference classes
    print("Perturbed reference classes:")
    for alg in ["so", "sl"]:
        closures = []
        basis_np = be.to_numpy(get_algebra_basis(alg, d, be))
        closures = _run_class(alg, basis_np, delta, n_trials, be, diag)
        lie_closure[alg] = closures
        print(f"  {alg}({d}): mean_square = {np.mean(closures):.2e} +/- {np.std(closures):.2e}")

    # Random-subspace comparisons
    print("\nRandom-subspace comparison classes:")
    for ntype in ["random", "symmetric"]:
        closures = []
        prebuilt_np = be.to_numpy(generate_non_lie_basis(ntype, d, be))
        closures = _run_class(ntype, prebuilt_np, delta, n_trials, be, diag)
        non_lie_closure[ntype] = closures
        print(f"  {ntype}: mean_square = {np.mean(closures):.2e} +/- {np.std(closures):.2e}")

    # One- and five-generator modifications
    print("\nModified-basis comparison classes:")
    for ntype in ["mixture", "perturbed_lie"]:
        closures = []
        prebuilt_np = be.to_numpy(generate_non_lie_basis(ntype, d, be))
        closures = _run_class(ntype, prebuilt_np, delta, n_trials, be, diag)
        non_lie_closure[ntype] = closures
        print(f"  {ntype}: mean_square = {np.mean(closures):.2e} +/- {np.std(closures):.2e}")

    # Three-generator modifications, redrawn each trial
    closures_near, near_max, near_ranks = [], [], []
    so_basis_np = be.to_numpy(so_basis(d, be))
    k_so = so_basis_np.shape[0]
    target_scale = 0.5 + 0.02 * d
    _CLASS_TRIALS["near_lie"] = []
    for trial in range(n_trials):
        state = _AUX_RNG.bit_generator.state
        b_np = so_basis_np.copy()
        for idx in range(min(3, k_so)):
            sym = _AUX_RNG.standard_normal((d, d)); sym = 0.5 * (sym + sym.T)
            sym *= target_scale / np.linalg.norm(sym)
            b_np[idx] = b_np[idx] + sym
            b_np[idx] /= np.linalg.norm(b_np[idx])
        c, cm, r = _closure_after_noise(b_np, delta, be)
        closures_near.append(c); near_max.append(cm); near_ranks.append(r)
        _CLASS_TRIALS["near_lie"].append(dict(trial=trial+1, k=k_so, rank=r,
                                            mean_square=c, C_B=cm, delta_noise=delta,
                                            rng_state_before_modification=state))
        if (trial+1) % 10 == 0 or trial+1 == n_trials:
            print(f"    near_lie: trial {trial+1}/{n_trials}", flush=True)
    non_lie_closure["near_lie"] = closures_near
    _v = np.array(closures_near); _m = np.array(near_max)
    diag.append(dict(cls="near_lie", k=so_basis_np.shape[0], delta=delta, rank_min=min(near_ranks),
                     rank_max=max(near_ranks), mean=_v.mean(), std=_v.std(), lo=_v.min(), hi=_v.max(),
                     mmean=_m.mean(), mstd=_m.std(), mlo=_m.min(), mhi=_m.max()))
    _MAXSTAT["near_lie"] = list(near_max)
    print(f"  near_lie (3 generators modified): mean_square = {np.mean(closures_near):.2e} +/- {np.std(closures_near):.2e}")

    print("  sl has dimension d^2-1; other classes have dimension d(d-1)/2.")
    print("  The three-generator modification is redrawn in every trial.")
    print("  No logarithm or near-identity condition applies to Experiment 3.")
    accepted = _print_diagnostics(diag)
    if not accepted:
        print("  Design checks failed: inspect the saved ranks and dimensions.")

    # Threshold: computed ONLY from the distributions of this run
    max_lie = max(max(lie_closure[a]) for a in lie_closure)
    min_non = min(min(non_lie_closure[t]) for t in non_lie_closure)
    tau = (max_lie + min_non) / 2
    separated = max_lie < min_non
    print(f"\n  Retrospective threshold t_MC = {tau:.2e}")
    print(f"  Largest reference mean square: {max_lie:.2e}")
    print(f"  Smallest comparison mean square: {min_non:.2e}")
    print(f"  Separation in these samples: {'YES' if separated else 'NO'}")

    # Same analysis for the max-based statistic of Theorem 3.1(iii)
    lie_keys = [a for a in lie_closure]; non_keys = [t for t in non_lie_closure]
    max_lie_m = max(max(_MAXSTAT[a]) for a in lie_keys)
    min_non_m = min(min(_MAXSTAT[t]) for t in non_keys)
    tau_m = (max_lie_m + min_non_m) / 2
    sep_m = max_lie_m < min_non_m
    print(f"\n  [basis maximum C_B, Theorem 3.1(iii)]")
    print(f"  Retrospective threshold t_max = {tau_m:.2e}")
    print(f"  Largest reference C_B: {max_lie_m:.2e}")
    print(f"  Smallest comparison C_B: {min_non_m:.2e}")
    print(f"  Ratio smallest comparison / largest reference: {min_non_m / max_lie_m:.2f}x")
    print(f"  Separation in these samples: {'YES' if sep_m else 'NO'}")
    _RESULTS[3] = (f"sample separation: mean square {'yes' if separated else 'no'}, "
                   f"maximum {'yes' if sep_m else 'no'}")

    # Direct-basis experiment: no logarithm or near-identity condition applies.

    # Figure 3 (3-panel)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # (a) Distribution
    ax = axes[0]
    lie_c = [c for a in lie_closure for c in lie_closure[a]]
    easy_c = [c for t in ["random", "symmetric"] if t in non_lie_closure
              for c in non_lie_closure[t]]
    adv_c = [c for t in ["mixture", "perturbed_lie", "near_lie"] if t in non_lie_closure
             for c in non_lie_closure[t]]
    all_c = lie_c + easy_c + adv_c
    bins = np.logspace(np.log10(min(all_c) * 0.5), np.log10(max(all_c) * 2), 30)
    ax.hist(lie_c, bins=bins, alpha=0.7, label="Perturbed references", color="blue")
    ax.hist(easy_c, bins=bins, alpha=0.7, label="Random subspaces", color="red")
    ax.hist(adv_c, bins=bins, alpha=0.7, label="Modified bases", color="orange")
    ax.axvline(tau, color="green", ls="--", lw=2, label=f"t_MC = {tau:.2e}")
    ax.set_xscale("log")
    ax.set(xlabel=r"$\widehat{\mathcal{C}}_{\mathrm{MC}}$", ylabel="Count",
           title="(a) Sampled mean-square residuals")
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3)

    # (b) Separation curve
    ax = axes[1]
    thresholds = np.logspace(np.log10(min(all_c) * 0.5), np.log10(max(all_c) * 2), 200)
    all_labels = [1]*len(lie_c) + [0]*len(easy_c) + [0]*len(adv_c)
    all_vals = lie_c + easy_c + adv_c
    tpr_curve = [sum(1 for v, l in zip(all_vals, all_labels) if l == 1 and v <= t) / max(1, sum(all_labels))
                 for t in thresholds]
    fpr_curve = [sum(1 for v, l in zip(all_vals, all_labels) if l == 0 and v <= t) / max(1, len(all_labels) - sum(all_labels))
                 for t in thresholds]
    ax.plot(thresholds, tpr_curve, "b-", lw=2, label="Reference fraction")
    ax.plot(thresholds, fpr_curve, "r-", lw=2, label="Comparison fraction")
    ax.axvline(tau, color="green", ls="--", lw=2)
    ax.set_xscale("log")
    ax.set(xlabel=r"Retrospective threshold $t_{\mathrm{MC}}$", ylabel="Rate", title="(b) Separation Curve")
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3)

    # (c) Box plot
    ax = axes[2]
    cats = ["so", "sl", "random", "symmetric", "mixture", "perturbed_lie", "near_lie"]
    cat_labels = ["so\n(ref.)", "sl\n(ref.)", "random", "symm.",
                  "1\nchanged", "5\nchanged", "3\nchanged"]
    data = [lie_closure.get(c, non_lie_closure.get(c, [])) for c in cats]
    bp = ax.boxplot(data, patch_artist=True)
    ax.set_xticks(np.arange(1, len(cat_labels)+1))
    ax.set_xticklabels(cat_labels, fontsize=8)
    clrs = ["blue", "blue", "red", "red", "orange", "orange", "orange"]
    for patch, color in zip(bp["boxes"], clrs):
        patch.set_facecolor(color); patch.set_alpha(0.5)
    ax.axhline(tau, color="green", ls="--", lw=2)
    ax.set_yscale("log")
    ax.set(ylabel=r"$\widehat{\mathcal{C}}_{\mathrm{MC}}$", title="(c) Residuals by class")
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig("exp3_closure_residuals.png", dpi=300, bbox_inches="tight"); plt.close()
    print("\n  Saved exp3_closure_residuals.png")

    # Preserve the legacy fields and additionally archive every reported trial.
    all_trials = {"mean_square_" + key: np.asarray(value)
                  for key, value in {**lie_closure, **non_lie_closure}.items()}
    all_trials.update({"maximum_" + key: np.asarray(value)
                       for key, value in _MAXSTAT.items()})
    np.savez("exp3_results.npz",
             lie_closure_so=lie_closure.get("so", []),
             lie_closure_sl=lie_closure.get("sl", []),
             non_lie_closure_near=closures_near,
             tau=tau, separated=separated, tau_max=tau_m, separated_max=sep_m,
             **all_trials)
    with open("exp3_diagnostics.json", "w") as stream:
        json.dump(diag, stream, indent=2, allow_nan=False)
    with open("exp3_trials.json", "w") as stream:
        json.dump(_CLASS_TRIALS, stream, indent=2, allow_nan=False)
    with open("exp3_design.json", "w") as stream:
        json.dump(dict(d=d, delta_noise=delta, trials_per_class=n_trials,
                       auxiliary_seed=7, class_order=list(_CLASS_TRIALS),
                       sampled_pairs=_MAX_PAIRS, standard_deviation_ddof=0,
                       thresholds="retrospective", initial_basis_redrawn=["near_lie"]),
                  stream, indent=2)
    if not accepted:
        raise RuntimeError("Experiment 3 design checks failed; diagnostic outputs were saved.")
    return {"lie_closure": lie_closure, "non_lie_closure": non_lie_closure}


# Summary table

# Populated by each experiment as it runs, so the summary reports measured
# values rather than hardcoded ones.
_RESULTS = {}


# EXPERIMENT 4: DIRECT LOCAL RECOVERY

def comm(x, y):
    return x @ y - y @ x


def direct_so_basis(d):
    b = []
    for i, j in combinations(range(d), 2):
        x = np.zeros((d, d))
        x[i, j], x[j, i] = 1 / np.sqrt(2), -1 / np.sqrt(2)
        b.append(x.ravel())
    return np.array(b).T


def orth(u):
    return np.linalg.qr(u, mode="reduced")[0]


def gap(u, v):
    # Projector differences avoid cancellation in sqrt(1 - sigma_min**2).
    return float(np.linalg.norm(u @ u.T - v @ v.T, 2))


class DirectRecovery:
    def __init__(self, b):
        self.b = b
        self.d = int(round(np.sqrt(b.shape[0])))
        self.k = b.shape[1]
        self.f = null_space(b.T)
        self.p = self.f.shape[1]
        self.pairs = list(combinations(range(self.k), 2))
        cols = []
        for j in range(self.p * self.k):
            a = np.zeros((self.p, self.k))
            a.flat[j] = 1
            cols.append(self.linear_residual(a).ravel())
        self.L = np.array(cols).T
        _, sv, vh = np.linalg.svd(self.L, full_matrices=True)
        rank = np.count_nonzero(sv > 1e-10)
        self.kappa = float(sv[rank - 1])
        self.K = vh[rank:].T
        self.PK = self.K @ self.K.T
        dc = []
        for j in range(self.d**2):
            z = np.zeros((self.d, self.d))
            z.flat[j] = 1
            dz = np.column_stack([
                self.f.T @ comm(z, b[:, i].reshape(self.d, self.d)).ravel()
                for i in range(self.k)
            ])
            dc.append(dz.ravel())
        self.D = np.array(dc).T
        self.Dplus = np.linalg.pinv(self.D, rcond=1e-10)
        sd = np.linalg.svd(self.D, compute_uv=False)
        sd = sd[sd > 1e-10]
        self.tau = float(sd[-1]) if len(sd) else None
        self.r = min(1.0, self.kappa / (48 * self.k))
        self.s = self.r / 2
        if self.tau is not None:
            self.s = min(self.s, self.tau / 8,
                         self.tau**2 / (256 * np.sqrt(self.k)))
        self.radius = self.s / (4 * np.sqrt(self.k))
        self.constant = 2 * np.sqrt(len(self.pairs)) / self.kappa

    def bracket_coordinates(self, x):
        return np.column_stack([
            comm(x[:, i].reshape(self.d, self.d),
                 x[:, j].reshape(self.d, self.d)).ravel()
            for i, j in self.pairs
        ])

    def graph(self, u):
        return self.f.T @ u @ np.linalg.inv(self.b.T @ u)

    def residual(self, a):
        brackets = self.bracket_coordinates(self.b + self.f @ a)
        return (self.f.T - a @ self.b.T) @ brackets

    def linear_residual(self, a):
        da = self.f @ a
        cols = []
        for i, j in self.pairs:
            bi = self.b[:, i].reshape(self.d, self.d)
            bj = self.b[:, j].reshape(self.d, self.d)
            ai = da[:, i].reshape(self.d, self.d)
            aj = da[:, j].reshape(self.d, self.d)
            cols.append(self.f.T @ (comm(bi, aj) + comm(ai, bj)).ravel()
                        - a @ (self.b.T @ comm(bi, bj).ravel()))
        return np.array(cols).T

    def orbit(self, u):
        z = (self.Dplus @ u).reshape(self.d, self.d)
        q, qi = expm(z), expm(-z)
        basis = np.column_stack([
            (q @ self.b[:, i].reshape(self.d, self.d) @ qi).ravel()
            for i in range(self.k)
        ])
        return self.graph(basis), orth(basis), z

    def closure(self, u):
        residual = self.bracket_coordinates(u)
        residual -= u @ (u.T @ residual)
        # For k=3 every bivector is decomposable; this is exactly C(S).
        # For larger k it is an upper bound, not necessarily equality.
        return float(np.linalg.norm(residual, 2))

    def recover(self, candidate, tolerance=2e-15, max_iterations=100):
        a = self.graph(candidate)
        v = self.PK @ a.ravel()
        u = np.zeros_like(v)
        trace = []
        converged = False
        for iteration in range(1, max_iterations + 1):
            qgraph, _, _ = self.orbit(u)
            unext = v - self.PK @ (qgraph.ravel() - u)
            step = float(np.linalg.norm(unext - u))
            trace.append({"iteration": iteration, "step": step,
                          "u_norm": float(np.linalg.norm(unext))})
            u = unext
            if step <= tolerance:
                converged = True
                break
        qgraph, recovered, z = self.orbit(u)
        tangent_residual = float(np.linalg.norm(self.PK @ (qgraph - a).ravel()))
        return recovered, z, {
            "iterations": iteration, "converged": converged,
            "tangent_residual": tangent_residual,
            "max_u_norm": max(t["u_norm"] for t in trace), "trace": trace,
        }


def run_experiment_4(output, trials_per_group=25):
    output.mkdir(parents=True, exist_ok=True)
    model = DirectRecovery(direct_so_basis(3))
    assert abs(model.kappa - 1 / np.sqrt(2)) < 1e-12
    assert abs(model.tau - np.sqrt(3)) < 1e-12
    assert np.linalg.norm(model.D @ model.Dplus - model.PK) < 1e-12
    records, traces, inputs, recovered_z = [], [], [], []
    seed_base = 20260913
    kinds = ["generic", "normal", "tangent", "near_conjugate"]
    factors = [0.25, 0.75, 2.0, 10.0]
    for kind_index, kind in enumerate(kinds):
        for factor_index, factor in enumerate(factors):
            for trial in range(trials_per_group):
                seed = seed_base + kind_index * 10000 + factor_index * 100 + trial
                rng = np.random.default_rng(seed)
                a = rng.normal(size=(model.p, model.k))
                if kind == "normal":
                    a = (a.ravel() - model.PK @ a.ravel()).reshape(a.shape)
                elif kind == "tangent":
                    a = (model.PK @ a.ravel()).reshape(a.shape)
                elif kind == "near_conjugate":
                    tangent = model.PK @ rng.normal(size=a.size)
                    tangent *= 0.3 * model.s / np.linalg.norm(tangent)
                    orbit_a, _, _ = model.orbit(tangent)
                    a = orbit_a + 0.05 * model.s * a / np.linalg.norm(a)
                # Set the Grassmannian distance exactly to the chosen multiple.
                delta = factor * model.radius
                a *= delta / np.sqrt(1 - delta**2) / np.linalg.norm(a, 2)
                candidate = orth(model.b + model.f @ a)
                # Arbitrary frame rotations test the subspace-level formulation.
                candidate = candidate @ orth(rng.normal(size=(model.k, model.k)))
                recovered, z, info = model.recover(candidate)
                closure = model.closure(candidate)
                distance = gap(candidate, recovered)
                measured_gap = gap(candidate, model.b)
                rec = {
                    "kind": kind, "factor": factor, "trial": trial, "seed": seed,
                    "reference_gap": measured_gap, "certified_radius": model.radius,
                    "inside_certified_radius": bool(measured_gap <= model.radius * (1 + 1e-10)),
                    "initial_closure": closure, "final_closure": model.closure(recovered),
                    "recovery_distance": distance,
                    "bound_ratio": distance / (model.constant * closure),
                    "iterations": info["iterations"], "converged": info["converged"],
                    "tangent_residual": info["tangent_residual"],
                    "max_u_norm": info["max_u_norm"],
                    "graph_frobenius": float(np.linalg.norm(model.graph(candidate))),
                }
                records.append(rec)
                traces.append({"seed": seed, "trace": info["trace"]})
                inputs.append(candidate)
                recovered_z.append(z)
    with (output / "trials.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (output / "iteration_traces.json").write_text(json.dumps(traces, indent=2))
    np.savez_compressed(output / "matrices.npz", reference=model.b,
                        candidates=np.array(inputs), conjugators_log=np.array(recovered_z),
                        conjugators=np.array([expm(z) for z in recovered_z]))
    summary = {
        "python": platform.python_version(), "numpy": np.__version__,
        "scipy": scipy.__version__, "trials": len(records), "kappa": model.kappa,
        "tau": model.tau, "radius": model.radius, "distance_constant": model.constant,
        "failures": sum(not r["converged"] for r in records),
        "inside_certified_radius": sum(r["inside_certified_radius"] for r in records),
        "groups": [],
    }
    for factor in factors:
        group = [r for r in records if r["factor"] == factor]
        summary["groups"].append({
            "factor": factor, "trials": len(group),
            "certified": all(r["inside_certified_radius"] for r in group),
            "initial_closure_min": min(r["initial_closure"] for r in group),
            "initial_closure_max": max(r["initial_closure"] for r in group),
            "max_final_closure": max(r["final_closure"] for r in group),
            "max_bound_ratio": max(r["bound_ratio"] for r in group),
            "iterations_min": min(r["iterations"] for r in group),
            "iterations_max": max(r["iterations"] for r in group),
            "failures": sum(not r["converged"] for r in group),
            "max_tangent_residual": max(r["tangent_residual"] for r in group),
        })
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    print_direct_summary(summary)
    _RESULTS[4] = (f"{summary['trials']-summary['failures']}/{summary['trials']} converged; "
                   f"{summary['inside_certified_radius']} inside sufficient radius")
    return summary


def print_direct_summary(summary):
    """Display measured values with the paper's conservative upward rounding."""
    print(f"  kappa_embed = {summary['kappa']:.16g}; tau = {summary['tau']:.16g}")
    print(f"  Sufficient radius = {summary['radius']:.16g}")
    print(f"  Distance constant = {summary['distance_constant']:.16g}")
    print("\n  factor   inside   trials  updates   max final defect  max ratio   failures")
    for group in summary['groups']:
        value=group['max_final_closure']
        if value>0:
            scale=10.0**(2-np.floor(np.log10(value)))
            value=np.ceil(value*scale)/scale
        ratio=np.ceil(group['max_bound_ratio']*10000)/10000
        updates=f"{group['iterations_min']}-{group['iterations_max']}"
        inside='yes' if group['certified'] else 'no'
        print(f"  {group['factor']:6g}   {inside:6s}  {group['trials']:6d}  {updates:7s}"
              f"   {value:13.2e}   {ratio:8.4f}   {group['failures']}")
    print("  Ratios use the measured distance divided by C_dir * initial closure.")
    print("  Rows outside the sufficient radius are exploratory.")
    print("  Finite-iterate and floating-point errors are distinct from the limiting theorem bound.")


def run_transformation_recovery(output, trials_per_scale=20):
    """Experiment 4 extension: transformation noise, logarithm, SVD, recovery.

    The hidden algebra is a small fixed nonorthogonal conjugate of the supplied
    reference. Noise levels and seeds are fixed before computing any outcomes.
    Every trial, including any numerical failure, is recorded.
    """
    output.mkdir(parents=True, exist_ok=True)
    model = DirectRecovery(direct_so_basis(3))
    d, k, n, M = 3, 3, 40, 0.3
    scales = [1e-7, 1e-6, 1e-5]
    seed_base = 202609140
    z_true = model.radius / 8 * np.diag([1., -1., 0.])
    q_true, qi_true = expm(z_true), expm(-z_true)
    true_basis = orth(np.column_stack([
        (q_true @ model.b[:, i].reshape(d, d) @ qi_true).ravel()
        for i in range(k)
    ]))
    true_reference_gap = gap(true_basis, model.b)
    records, traces, matrices = [], [], []
    for scale_index, scale in enumerate(scales):
        for trial in range(trials_per_scale):
            seed = seed_base + 100 * scale_index + trial
            rng = np.random.default_rng(seed)
            coeff = rng.normal(size=(n, k))
            coeff /= np.linalg.norm(coeff, axis=1)[:, None]
            coeff *= rng.uniform(M/2, M, size=n)[:, None]
            x_true = (coeff @ true_basis.T).reshape(n, d, d)
            t_true = np.array([expm(x) for x in x_true])
            noise = rng.normal(size=t_true.shape) * scale / d
            observed = t_true + noise
            row = dict(noise_scale=scale, trial=trial, seed=seed,
                       delta_T=float(np.max(np.linalg.norm(noise, axis=(1, 2)))),
                       true_reference_gap=true_reference_gap, radius=model.radius,
                       rho=None, gamma_true=None, gamma_noisy=None, delta_X=None,
                       near_identity=False, smallness=False, data_locality_bound=None,
                       locality_from_data=False, inside_reference_radius=False,
                       reference_gap=None, initial_true_gap=None, final_true_gap=None,
                       initial_closure=None, final_closure=None, recovery_distance=None,
                       bound_ratio=None, finite_iterate_bound=None, iterations=0,
                       last_step=None, tangent_residual=None, converged=False, error=None)
            stored = dict(true_generators=x_true, true_transformations=t_true,
                          observed_transformations=observed,
                          recovered_generators=np.full_like(x_true, np.nan),
                          candidate=np.full_like(model.b, np.nan),
                          recovered_basis=np.full_like(model.b, np.nan),
                          conjugator_log=np.full((d, d), np.nan))
            trace = []
            try:
                raw_logs = np.array([logm(t) for t in observed])
                if np.max(np.abs(raw_logs.imag)) > 1e-12:
                    raise ValueError('A computed logarithm has a material imaginary part.')
                x_hat = raw_logs.real
                stored['recovered_generators'] = x_hat
                u, noisy_sv, _ = np.linalg.svd(x_hat.reshape(n, d*d).T, full_matrices=False)
                candidate = u[:, :k]
                stored['candidate'] = candidate
                true_sv = np.linalg.svd(x_true.reshape(n, d*d).T, compute_uv=False)
                gamma = float(true_sv[k-1] - true_sv[k])
                row['gamma_true'] = gamma
                row['gamma_noisy'] = float(noisy_sv[k-1] - noisy_sv[k])
                row['delta_X'] = float(np.max(np.linalg.norm(x_hat-x_true, axis=(1, 2))))
                row['rho'] = max(float(np.linalg.norm(t-np.eye(d), 2))
                                 for t in np.concatenate([t_true, observed]))
                row['near_identity'] = row['rho'] <= 0.5
                row['smallness'] = bool(4*np.sqrt(n)*row['delta_T'] <= gamma)
                if gamma <= 0:
                    raise ValueError('The noiseless generator matrix has no positive gap.')
                data_bound = true_reference_gap + 4*np.sqrt(n)*row['delta_T']/gamma
                row['data_locality_bound'] = float(data_bound)
                row['locality_from_data'] = bool(row['near_identity'] and row['smallness']
                                                and data_bound <= model.radius)
                row['reference_gap'] = gap(candidate, model.b)
                row['inside_reference_radius'] = bool(row['reference_gap'] <= model.radius)
                row['initial_true_gap'] = gap(candidate, true_basis)
                row['initial_closure'] = model.closure(candidate)
                recovered, z, info = model.recover(candidate)
                trace = info['trace']
                stored['recovered_basis'], stored['conjugator_log'] = recovered, z
                row.update(final_true_gap=gap(recovered, true_basis),
                           final_closure=model.closure(recovered),
                           recovery_distance=gap(candidate, recovered),
                           iterations=info['iterations'], converged=info['converged'],
                           last_step=trace[-1]['step'], tangent_residual=info['tangent_residual'])
                denominator = model.constant * row['initial_closure']
                row['bound_ratio'] = row['recovery_distance']/denominator if denominator else None
                row['finite_iterate_bound'] = denominator + 5/3*row['last_step']
                if not info['converged']:
                    row['error'] = 'Iteration reached its update limit.'
            except Exception as error:
                row['converged'] = False
                row['error'] = f'{type(error).__name__}: {error}'
            records.append(row)
            matrices.append(stored)
            traces.append(dict(seed=seed, trace=trace))
    _write_json(output/'trials.json', records)
    _write_json(output/'iteration_traces.json', traces)
    with (output/'trials.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    np.savez_compressed(output/'matrices.npz', reference=model.b, true_basis=true_basis,
                        true_conjugator_log=z_true,
                        **{key:np.array([r[key] for r in matrices]) for key in matrices[0]})
    summary = dict(trials=len(records), d=d, k=k, n=n, M=M, noise_scales=scales,
                   seed_base=seed_base, radius=model.radius, distance_constant=model.constant,
                   true_reference_gap=true_reference_gap,
                   failures=sum(not r['converged'] for r in records), groups=[])
    for scale in scales:
        group = [r for r in records if r['noise_scale']==scale]
        successes = [r for r in group if r['converged']]
        entry = dict(noise_scale=scale, trials=len(group), successes=len(successes),
                     failures=len(group)-len(successes),
                     locality_from_data=sum(r['locality_from_data'] for r in group),
                     inside_reference_radius=sum(r['inside_reference_radius'] for r in group),
                     common_neighborhood=sum(r['near_identity'] for r in group),
                     smallness=sum(r['smallness'] for r in group))
        for field in ['initial_true_gap', 'final_true_gap', 'initial_closure']:
            vals = [r[field] for r in group if r[field] is not None]
            entry['mean_'+field] = float(np.mean(vals)) if vals else None
        for field in ['rho', 'reference_gap', 'final_closure', 'bound_ratio', 'tangent_residual']:
            vals = [r[field] for r in group if r[field] is not None]
            entry['max_'+field] = max(vals) if vals else None
        entry['iterations_min'] = min((r['iterations'] for r in successes), default=None)
        entry['iterations_max'] = max((r['iterations'] for r in successes), default=None)
        summary['groups'].append(entry)
    _write_json(output/'summary.json', summary)
    print('\n  Transformation data: additive matrix noise, logarithms, SVD, direct recovery')
    print('  scale    trials   locality from data   inside radius   mean initial gap   mean final gap   failures')
    for g in summary['groups']:
        print(f"  {g['noise_scale']:.0e}     {g['trials']:3d}          {g['locality_from_data']:3d}"
              f"                {g['inside_reference_radius']:3d}          "
              f"{g['mean_initial_true_gap']}   {g['mean_final_true_gap']}   {g['failures']}")
    print('  Data locality uses the triangle inequality and the transformation-space gap bound.')
    print('  Changes in error to the hidden algebra are empirical, not a monotonicity guarantee.')
    return summary


def print_summary(selected=None):
    selected=selected or [1,2,3,4]
    names={1:'Noise dependence',2:'Spectral-gap dependence',
           3:'Closure statistics',4:'Direct local recovery'}
    print("\n"+"="*78)
    print("Summary: measured experimental results")
    for eid in selected:
        print(f"  {eid}. {names[eid]}: {_RESULTS.get(eid,'not run')}")
    print("Slopes and sample separation are empirical; no theorem-validation pass is assigned.")


class _Tee:
    def __init__(self, terminal, logfile):
        self.terminal=terminal
        self.logfile=logfile
    def write(self, value):
        self.terminal.write(value)
        self.logfile.write(value)
        self.flush()
        return len(value)
    def flush(self):
        self.terminal.flush()
        self.logfile.flush()
    def isatty(self):
        return False


@contextmanager
def _working_directory(path):
    previous=Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def _write_json(path, data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def _environment():
    import io
    buf=io.StringIO()
    with redirect_stdout(buf):
        np.show_config()
    return dict(python=platform.python_version(),numpy=np.__version__,
                scipy=scipy.__version__,matplotlib=matplotlib.__version__,
                platform=platform.platform(),backend="NumPy/SciPy CPU float64",
                numpy_configuration=buf.getvalue(),
                thread_environment={key:os.environ[key] for key in
                    ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'] if key in os.environ})


def main(argv=None):
    parser=argparse.ArgumentParser(
        description="Run the four experiments in the revised LAMA manuscript (CPU float64).",
        epilog="Examples: python LAMA_all_experiments.py --cpu | "
               "python LAMA_all_experiments.py 4 --output recovery_run | "
               "python LAMA_all_experiments.py --smoke")
    parser.add_argument("experiments",type=int,nargs="*",metavar="N",
                        help="Experiment numbers 1-4; omitted means all four.")
    parser.add_argument("--cpu",action="store_true",help="Use CPU float64 (already the default).")
    parser.add_argument("--output",type=Path,help="New or empty output directory.")
    parser.add_argument("--smoke",action="store_true",
                        help="Reduced trial counts and d=4 for Experiment 3; not paper results.")
    args=parser.parse_args(argv)
    if any(e not in [1,2,3,4] for e in args.experiments):
        parser.error("Experiment numbers must be 1, 2, 3, or 4.")
    selected=list(dict.fromkeys(args.experiments or [1,2,3,4]))
    stamp=datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output=(args.output or Path(f"lama_{'smoke' if args.smoke else 'results'}_{stamp}")).expanduser().resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error(f"Output must be new or empty; existing files were preserved: {output}")
    output.mkdir(parents=True,exist_ok=True)
    settings={
        1:dict(d=16,n=200,trials=1 if args.smoke else 20,seed_base=42,
               noise_scales=[1e-4,1e-3,1e-2,1e-1]),
        2:dict(d=8,n=100,trials=1 if args.smoke else 20,seed_base=100,
               noise_scale=1e-3,gap_controls=[0.1,0.2,0.3,0.5,0.7,0.9,1.0]),
        3:dict(d=4 if args.smoke else 32,trials_per_class=2 if args.smoke else 50,
               auxiliary_seed=7,noise_scale=1e-3,sampled_pairs=_MAX_PAIRS),
        4:dict(d=3,trials_per_group=2 if args.smoke else 25,seed_base=20260913,
               factors=[0.25,0.75,2.0,10.0],kinds=['generic','normal','tangent','near_conjugate'],
               transformation_data=dict(n=40,M=0.3,trials_per_scale=2 if args.smoke else 20,
                                        seed_base=202609140,noise_scales=[1e-7,1e-6,1e-5])),
    }
    manifest=dict(started=datetime.now().astimezone().isoformat(),status='running',
                  profile='smoke (not paper results)' if args.smoke else 'paper',
                  selected_experiments=selected,settings=settings,environment=_environment(),
                  results={},meaning='Empirical measurements; no claim of validating unproved compatibility.')
    _write_json(output/'run_manifest.json',manifest)
    readme="""LAMA experiment output
======================
Each experiment has its own subdirectory. run.log records console output.
run_manifest.json records the environment, settings, and completion status.
Only profile=paper uses the manuscript's full trial counts.

Experiments 1 and 2: expN_trials.json records realized generator errors,
true/noisy gaps, hypothesis checks, subspace distances, and relative e_SC.
expN_results.npz stores the aggregate values. Experiment 1 additionally saves
the full mean-square values and seed used in the second plot.

Experiment 3: exp3_trials.json records both statistics and rank for every trial,
plus the auxiliary RNG state before noise or before the redrawn modification.
exp3_results.npz contains all seven classes' mean_square_* and maximum_* arrays.
The names so/sl describe perturbed reference classes. mixture, perturbed_lie,
and near_lie denote the one-, five-, and three-generator modifications.
Standard deviations use divisor N. Thresholds are retrospective.

Experiment 4: trials.csv, iteration_traces.json, matrices.npz, and summary.json
record the input subspaces, conjugating matrices, iteration steps, residuals,
distances, sufficient-radius checks, and every convergence outcome.
The transformation_data subdirectory additionally records the complete
transformation-noise/logarithm/SVD/recovery study, including the true and observed
matrices, hypothesis checks, all seeds, every trial and iteration trace.

Figures use revised labels and are new outputs. Existing manuscript figures
and archived paper results are never replaced by this runner.
"""
    (output/'README.txt').write_text(readme,encoding='utf-8')
    _RESULTS.clear()
    np.random.seed(42)
    exit_code=0
    with (output/'run.log').open('w',encoding='utf-8') as logfile:
        with redirect_stdout(_Tee(sys.stdout,logfile)), redirect_stderr(_Tee(sys.stderr,logfile)):
            print("LAMA: Experiments 1-4 for the revised manuscript")
            print(f"Profile: {manifest['profile']}; output: {output}")
            print(f"Python {platform.python_version()}, NumPy {np.__version__}, SciPy {scipy.__version__}")
            print("CPU float64; no GPU or companion script is required.")
            if args.smoke:
                print("SMOKE RUN: reduced sample sizes; these are not manuscript table values.")
            get_backend(False)
            try:
                for eid in selected:
                    path=output/f'experiment_{eid}'
                    path.mkdir()
                    print(f"\nStarting Experiment {eid}; outputs: {path}")
                    if eid==3 and not args.smoke:
                        print("The d=32 exhaustive basis maximum can take tens of minutes.")
                    started=time.perf_counter()
                    manifest['active_experiment']=eid
                    _write_json(output/'run_manifest.json',manifest)
                    try:
                        with _working_directory(path):
                            if eid==1:
                                run_experiment_1(n_trials=settings[1]['trials'],use_gpu=False)
                            elif eid==2:
                                run_experiment_2(n_trials=settings[2]['trials'],use_gpu=False)
                            elif eid==3:
                                run_experiment_3(d=settings[3]['d'],n_trials=settings[3]['trials_per_class'],use_gpu=False)
                            else:
                                print("EXPERIMENT 4: Direct Local Recovery near so(3)")
                                print("Theorem 3.2 and Example 3.3; distinct from the conditional iteration.")
                                summary=run_experiment_4(path,trials_per_group=settings[4]['trials_per_group'])
                                extension=run_transformation_recovery(path/'transformation_data',
                                    trials_per_scale=settings[4]['transformation_data']['trials_per_scale'])
                                _RESULTS[4] += (f"; transformation data {extension['trials']-extension['failures']}"
                                                f"/{extension['trials']} converged")
                                if summary['failures'] or extension['failures']:
                                    raise RuntimeError(f"{summary['failures']+extension['failures']} recovery trials failed; all were archived.")
                        elapsed=time.perf_counter()-started
                        manifest['results'][eid]=dict(status='completed',seconds=elapsed,
                                                       measured_summary=_RESULTS.get(eid,''))
                        print(f"Completed Experiment {eid}: {elapsed:.1f}s")
                    except Exception as error:
                        exit_code=1
                        _RESULTS[eid]=f'run failed: {error}'
                        manifest['results'][eid]=dict(status='failed',error=str(error),
                                                       seconds=time.perf_counter()-started)
                        traceback.print_exc()
                    _write_json(output/'run_manifest.json',manifest)
            except KeyboardInterrupt:
                exit_code=130
                print("Run interrupted. Completed experiments and available diagnostics are preserved.")
            manifest['status']='completed' if exit_code==0 else ('interrupted' if exit_code==130 else 'failed')
            manifest['finished']=datetime.now().astimezone().isoformat()
            manifest.pop('active_experiment',None)
            _write_json(output/'run_manifest.json',manifest)
            print_summary(selected)
            print(f"Run status: {manifest['status']}; outputs: {output}")
    return exit_code


if __name__=='__main__':
    raise SystemExit(main())
