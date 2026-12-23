"""Writes a synthetic complex (protein dimer + ligand) as PDB, perturbs it, scores it."""
import numpy as np
from structpred_eval.score import score_pair

def write_pdb(path, coords_a, coords_b, lig, shift=0.0, seed=0):
    rng = np.random.default_rng(seed)
    lines, n = [], 1
    def atom(rec, name, resn, ch, resi, xyz, el):
        nonlocal n
        lines.append(f"{rec:<6}{n:5d} {name:<4} {resn:>3} {ch}{resi:4d}    "
                     f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00  0.00          {el:>2}")
        n += 1
    for ch, C in (("A", coords_a), ("B", coords_b)):
        for i, c in enumerate(C):
            c = c + rng.normal(size=3) * shift
            atom("ATOM", "CA", "ALA", ch, i + 1, c, "C")
            atom("ATOM", "CB", "ALA", ch, i + 1, c + [1.5, 0, 0], "C")
    for j, (c, el) in enumerate(zip(lig, "CCCCCCNO")):
        atom("HETATM", f"{el}{j+1}", "LIG", "C", 1, c + rng.normal(size=3) * shift, el)
    open(path, "w").write("\n".join(lines) + "\nEND\n")

def test_pipeline(tmp_path):
    rng = np.random.default_rng(1)
    A = np.cumsum(rng.normal(size=(40, 3)) * 2.0, 0); B = A + [6, 0, 0]
    lig = A[18] + rng.normal(size=(8, 3)) * 1.5 + [0, 4, 0]
    write_pdb(tmp_path / "ref.pdb", A, B, lig, 0.0)
    write_pdb(tmp_path / "good.pdb", A, B, lig, 0.1)
    write_pdb(tmp_path / "bad.pdb", A, B, lig, 3.0, seed=5)
    g = score_pair(tmp_path / "ref.pdb", tmp_path / "good.pdb")
    b = score_pair(tmp_path / "ref.pdb", tmp_path / "bad.pdb")
    assert g["lddt"] > 0.95 and g["coverage"] == 1.0
    assert g["ligand_rmsd"] < 0.5 and g["ligand_success_2A"] is True
    assert b["lddt"] < g["lddt"] and b["ligand_rmsd"] > g["ligand_rmsd"]
