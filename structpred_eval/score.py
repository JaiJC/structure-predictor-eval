"""Score one (reference, prediction) pair -> flat dict of metrics."""
from __future__ import annotations
import numpy as np
from .io import load_complex, match_polymer
from .metrics import lddt, kabsch, match_ligand_atoms, ligand_rmsd_pocket_aligned


def score_pair(ref_path, pred_path, pocket_radius=10.0, chain_map=None):
    ref, pred = load_complex(ref_path), load_complex(pred_path)
    ir, ip = match_polymer(ref, pred, chain_map)
    out = dict(n_matched_atoms=int(len(ir)),
               coverage=float(len(ir) / max(1, len(ref.key))))
    if len(ir) < 10:
        return out
    R, P = ref.xyz[ir], pred.xyz[ip]
    out["lddt"], _ = lddt(R, P, ref.res[ir])
    if len(set(ref.chain[ir])) > 1:
        out["lddt_interface"], _ = lddt(R, P, ref.res[ir], ref.chain[ir], inter_chain_only=True)
    ca = ref.is_ca[ir]
    if ca.sum() >= 3:
        out["ca_rmsd_global"] = kabsch(P[ca], R[ca])[2]
    # ligands: best match over predicted ligands with identical heavy-atom count
    best = None
    for rl in ref.ligands:
        d = np.linalg.norm(R[ca][:, None] - rl["xyz"][None], axis=-1).min(1)
        pocket = ca.nonzero()[0][d < pocket_radius]
        if len(pocket) < 3:
            continue
        for pl in pred.ligands:
            if len(pl["atoms"]) != len(rl["atoms"]):
                continue
            order, sym = match_ligand_atoms(rl["atoms"], rl["elems"], rl["xyz"],
                                            pl["atoms"], pl["elems"], pl["xyz"])
            v = ligand_rmsd_pocket_aligned(R[pocket], P[pocket], rl["xyz"], pl["xyz"], order)
            if best is None or v < best["ligand_rmsd"]:
                best = dict(ligand_rmsd=v, ligand_name=rl["name"],
                            ligand_heavy_atoms=len(rl["atoms"]), symmetry_resolved=sym)
    if best:
        out.update(best); out["ligand_success_2A"] = bool(best["ligand_rmsd"] < 2.0)
    return out
