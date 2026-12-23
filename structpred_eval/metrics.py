"""Pure-numpy structure metrics. No model-specific code lives here."""
from __future__ import annotations
import numpy as np
from scipy.optimize import linear_sum_assignment

LDDT_THRESHOLDS = (0.5, 1.0, 2.0, 4.0)


def kabsch(P: np.ndarray, Q: np.ndarray):
    """Rotation R and translation t minimising ||(P@R.T + t) - Q||. Returns R, t, rmsd."""
    pc, qc = P.mean(0), Q.mean(0)
    H = (P - pc).T @ (Q - qc)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1, 1, d])
    R = Vt.T @ D @ U.T
    t = qc - pc @ R.T
    rmsd = float(np.sqrt((((P @ R.T + t) - Q) ** 2).sum(1).mean()))
    return R, t, rmsd


def lddt(ref: np.ndarray, pred: np.ndarray, res_id: np.ndarray, chain_id: np.ndarray | None = None,
         radius: float = 15.0, inter_chain_only: bool = False):
    """All-atom lDDT over matched atoms (ref[i] <-> pred[i]); superposition-free.
    Pairs inside the same residue are excluded. If inter_chain_only, only cross-chain pairs
    count (interface lDDT). Returns (global_score, per_atom_scores)."""
    n = len(ref)
    dr = np.linalg.norm(ref[:, None] - ref[None], axis=-1)
    dp = np.linalg.norm(pred[:, None] - pred[None], axis=-1)
    same_res = res_id[:, None] == res_id[None, :]
    mask = (dr < radius) & ~same_res
    if inter_chain_only:
        assert chain_id is not None
        mask &= chain_id[:, None] != chain_id[None, :]
    diff = np.abs(dr - dp)
    kept = np.zeros_like(diff)
    for th in LDDT_THRESHOLDS:
        kept += diff < th
    kept /= len(LDDT_THRESHOLDS)
    cnt = mask.sum(1)
    per_atom = np.where(cnt > 0, (kept * mask).sum(1) / np.maximum(cnt, 1), np.nan)
    tot = mask.sum()
    glob = float((kept * mask).sum() / tot) if tot else float("nan")
    return glob, per_atom


def match_ligand_atoms(ref_names, ref_elems, ref_xyz, pred_names, pred_elems, pred_xyz):
    """Match ligand atoms. Exact by name if the name sets agree; otherwise element-constrained
    Hungarian assignment on pocket-aligned coordinates (permissive: ignores bond graph, so it
    can only UNDER-estimate RMSD for symmetric ligands - flagged via `symmetry_resolved`)."""
    if sorted(ref_names) == sorted(pred_names):
        idx = {n: i for i, n in enumerate(pred_names)}
        return np.array([idx[n] for n in ref_names]), False
    cost = np.linalg.norm(ref_xyz[:, None] - pred_xyz[None], axis=-1)
    same = np.array([[a == b for b in pred_elems] for a in ref_elems])
    cost = np.where(same, cost, 1e6)
    r, c = linear_sum_assignment(cost)
    order = np.empty(len(ref_names), dtype=int)
    order[r] = c
    return order, True


def ligand_rmsd_pocket_aligned(ref_pocket, pred_pocket, ref_lig, pred_lig, order=None):
    """Align prediction onto reference using pocket atoms, then heavy-atom ligand RMSD."""
    R, t, _ = kabsch(pred_pocket, ref_pocket)
    pl = pred_lig @ R.T + t
    if order is not None:
        pl = pl[order]
    return float(np.sqrt(((pl - ref_lig) ** 2).sum(1).mean()))
