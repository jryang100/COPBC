# MIT License
#
# Copyright (c) 2023 EleutherAI
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""LEACE following Belrose et al., including the label-conditioned study control."""
import numpy as np


def optimal_linear_shrinkage(s, n):
    p = s.shape[0]
    tr = np.trace(s)
    sigma0_norm_sq = (tr * tr) / max(p, 1)
    s_norm_sq = np.sum(s * s)
    prod_trace = sigma0_norm_sq
    top = (tr * tr) * sigma0_norm_sq / max(float(n), 1.0)
    bottom = s_norm_sq * sigma0_norm_sq - prod_trace * prod_trace
    eps = np.finfo(s.dtype).eps
    alpha = 1.0 - (top + eps) / (bottom + eps)
    beta = (1.0 - alpha) * (prod_trace + eps) / (sigma0_norm_sq + eps)
    return alpha * s + beta * (tr / max(p, 1)) * np.eye(p, dtype=s.dtype)


class Eraser:
    def __init__(self, mean, P, rank):
        self.mean = mean
        self.P = P
        self.rank = rank

    def transform(self, z):
        return (z - self.mean) @ self.P.T + self.mean


def _concept_matrix(c):
    c = np.asarray(c, dtype=np.float64)
    if c.ndim == 1:
        vals = c.astype(int)
        classes = np.unique(vals)
        out = np.zeros((len(vals), len(classes)), dtype=np.float64)
        for j, cls in enumerate(classes):
            out[:, j] = vals == cls
        return out
    return c


def fit_leace(z, concept):
    z = np.asarray(z, dtype=np.float64)
    c = _concept_matrix(concept)
    n, d = z.shape
    mean_z = z.mean(axis=0)
    mean_c = c.mean(axis=0)
    x = z - mean_z
    q = c - mean_c
    # The common scale is immaterial for whitening, but use the official
    # unbiased covariance convention for the cross-covariance.
    sigma_xz = (x.T @ q) / max(n - 1, 1)
    sigma = optimal_linear_shrinkage((x.T @ x) / max(n, 1), n)
    sigma = (sigma + sigma.T) / 2
    val, vec = np.linalg.eigh(sigma)
    machine_mask = val > (val[-1] * d * np.finfo(np.float64).eps)
    val = np.maximum(val, 0.0)
    inv_vals = np.where(machine_mask, 1.0 / np.sqrt(np.maximum(val, 1e-30)), 0.0)
    vals = np.where(machine_mask, np.sqrt(val), 0.0)
    W = (vec * inv_vals) @ vec.T
    W_inv = (vec * vals) @ vec.T
    u, s, _ = np.linalg.svd(W @ sigma_xz, full_matrices=False)
    keep = s > 0.01
    u = u[:, keep]
    rank = int(np.sum(keep))
    P = np.eye(d) - (W_inv @ u) @ (u.T @ W)
    if rank:
        old_trace = np.trace(sigma)
        new_trace = np.trace(P @ sigma @ P.T)
        if new_trace > old_trace:
            Q = np.eye(d) - u @ u.T
            xq = new_trace
            yq = 2 * np.trace(P @ sigma @ Q.T)
            zq = np.trace(Q @ sigma @ Q.T)
            wq = old_trace
            discr = max(0.0, 4*wq*xq - 4*wq*yq + 4*wq*zq - 4*xq*zq + yq*yq)
            denom = xq - yq + zq
            if abs(denom) > 1e-12:
                a1 = (-yq/2 + zq - np.sqrt(discr)/2) / denom
                a2 = (-yq/2 + zq + np.sqrt(discr)/2) / denom
                alpha = a1 if a1 > 0 else a2
                alpha = float(np.clip(alpha, 0.0, 1.0))
                P = alpha * P + (1.0 - alpha) * Q
    return Eraser(mean_z, P, rank)


def conditional_concept(labels, attrs):
    labels = np.asarray(labels).astype(int).reshape(-1)
    attrs = np.asarray(attrs).astype(float).reshape(-1)
    out = np.zeros((len(labels), len(np.unique(labels))), dtype=np.float64)
    for j, label in enumerate(np.unique(labels)):
        mask = labels == label
        out[mask, j] = attrs[mask] - attrs[mask].mean()
    return out
