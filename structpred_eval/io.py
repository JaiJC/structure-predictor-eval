"""Load mmCIF/PDB into flat, matchable arrays using label_seq_id so numbering gaps don't matter."""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
import gemmi

WATER = {"HOH", "WAT", "DOD"}


@dataclass
class Complex:
    # polymer atoms (heavy only)
    key: list = field(default_factory=list)        # (chain, seq_pos, atom_name)
    xyz: np.ndarray = None
    chain: np.ndarray = None
    res: np.ndarray = None                          # global residue index
    is_ca: np.ndarray = None
    ligands: list = field(default_factory=list)    # dicts: chain, name, atoms, elems, xyz


def load_complex(path: str) -> Complex:
    st = gemmi.read_structure(str(path))
    st.setup_entities()
    st.remove_hydrogens()
    model = st[0]
    c = Complex()
    keys, xyz, chains, res, ca = [], [], [], [], []
    rid = 0
    for ch in model:
        for r in ch:
            if r.name in WATER:
                continue
            is_poly = r.entity_type == gemmi.EntityType.Polymer or \
                gemmi.find_tabulated_residue(r.name) is not None and \
                gemmi.find_tabulated_residue(r.name).is_amino_acid()
            if is_poly:
                pos = r.label_seq if r.label_seq is not None else r.seqid.num
                for a in r:
                    keys.append((ch.name, pos, a.name))
                    xyz.append(a.pos.tolist()); chains.append(ch.name); res.append(rid)
                    ca.append(a.name == "CA")
                rid += 1
            else:
                if len(r) < 2 and gemmi.find_tabulated_residue(r.name) and \
                        gemmi.find_tabulated_residue(r.name).is_water():
                    continue
                c.ligands.append(dict(chain=ch.name, name=r.name,
                                      atoms=[a.name for a in r],
                                      elems=[a.element.name for a in r],
                                      xyz=np.array([a.pos.tolist() for a in r])))
    c.key = keys
    c.xyz = np.array(xyz); c.chain = np.array(chains); c.res = np.array(res); c.is_ca = np.array(ca)
    # drop single-atom ligands (ions) - not meaningful for pose RMSD
    c.ligands = [l for l in c.ligands if len(l["atoms"]) >= 5]
    return c


def match_polymer(ref: Complex, pred: Complex, chain_map: dict | None = None):
    """Index arrays (i_ref, i_pred) of atoms present in both, matched on (chain, seq_pos, atom)."""
    chain_map = chain_map or {}
    pidx = {(k[0], k[1], k[2]): i for i, k in enumerate(pred.key)}
    ir, ip = [], []
    for i, (ch, pos, an) in enumerate(ref.key):
        j = pidx.get((chain_map.get(ch, ch), pos, an))
        if j is not None:
            ir.append(i); ip.append(j)
    return np.array(ir), np.array(ip)
