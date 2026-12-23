"""targets.tsv row -> chai-lab FASTA + reference mmCIF download."""
import sys, requests, pandas as pd
tsv, pid, fasta, ref = sys.argv[1:5]
r = pd.read_csv(tsv, sep="\t").set_index("pdb_id").loc[pid]
with open(fasta, "w") as f:
    for i, s in enumerate(r.protein_seqs.split("|")):
        f.write(f">protein|name=chain{i}\n{s}\n")
    f.write(f">ligand|name={r.ligand_id}\n{r.ligand_smiles}\n")
open(ref, "wb").write(requests.get(f"https://files.rcsb.org/download/{pid}.cif", timeout=120).content)
