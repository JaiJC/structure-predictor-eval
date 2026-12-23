import numpy as np
from structpred_eval.metrics import kabsch, lddt, ligand_rmsd_pocket_aligned

rng = np.random.default_rng(0)

def rot(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

def test_kabsch_recovers_rigid_transform():
    P = rng.normal(size=(50, 3)) * 10
    Q = P @ rot(0.7).T + np.array([3, -2, 5])
    assert kabsch(P, Q)[2] < 1e-9

def test_kabsch_no_reflection():
    P = rng.normal(size=(50, 3)); Q = P * np.array([1, 1, -1])
    R, _, _ = kabsch(P, Q)
    assert np.linalg.det(R) > 0

def test_lddt_identity_and_invariance():
    X = rng.normal(size=(120, 3)) * 8
    res = np.arange(120) // 4
    assert lddt(X, X, res)[0] == 1.0
    Y = X @ rot(1.1).T + 7
    assert lddt(X, Y, res)[0] == 1.0          # superposition-free

def test_lddt_degrades_with_noise():
    X = rng.normal(size=(120, 3)) * 8; res = np.arange(120) // 4
    s = [lddt(X, X + rng.normal(size=X.shape) * sg, res)[0] for sg in (0.1, 1.0, 4.0)]
    assert s[0] > s[1] > s[2]

def test_interface_lddt_only_counts_cross_chain():
    X = rng.normal(size=(80, 3)) * 5; res = np.arange(80) // 4
    ch = np.array([0] * 40 + [1] * 40)
    Y = X.copy(); Y[40:] += np.array([20, 0, 0])   # displace chain B
    full, _ = lddt(X, Y, res)
    iface, _ = lddt(X, Y, res, ch, inter_chain_only=True)
    assert iface < full

def test_ligand_rmsd_pocket_aligned():
    pocket = rng.normal(size=(30, 3)) * 6
    lig = rng.normal(size=(12, 3)) * 2
    T = rot(0.4)
    assert ligand_rmsd_pocket_aligned(pocket, pocket @ T.T + 5, lig, lig @ T.T + 5) < 1e-9
    assert ligand_rmsd_pocket_aligned(pocket, pocket, lig, lig + 3.0) > 4.0
