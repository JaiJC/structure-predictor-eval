"""Sample post-cutoff protein-ligand PDB entries from RCSB (Search API v2 + Data API). Needs network."""
import argparse, random, sys, requests, yaml, pandas as pd

IGNORE = set("HOH NA CL K MG ZN CA FE MN CU CO NI CD SO4 PO4 GOL EDO PEG PG4 PGE ACT DMS FMT TRS MPD BME "
             "EPE MES IMD NO3 SCN IOD BR CIT TAR ACY FLC OXY NH4 PE4 1PE 2PE EOH IPA".split())
S = "https://search.rcsb.org/rcsbsearch/v2/query"
D = "https://data.rcsb.org/rest/v1/core"

def q(cfg):
    t = lambda a, op, v: {"type": "terminal", "service": "text",
                          "parameters": {"attribute": a, "operator": op, "value": v}}
    return {"query": {"type": "group", "logical_operator": "and", "nodes": [
                t("rcsb_accession_info.initial_release_date", "greater_or_equal", cfg["release_after"]),
                t("rcsb_entry_info.resolution_combined", "less_or_equal", cfg["max_resolution"]),
                t("rcsb_entry_info.nonpolymer_entity_count", "greater_or_equal", 1),
                t("rcsb_entry_info.polymer_entity_count_protein", "greater_or_equal", 1),
                t("rcsb_entry_info.deposited_polymer_entity_instance_count", "less_or_equal", cfg["max_polymer_chains"]),
                t("rcsb_entry_info.polymer_entity_count_DNA", "equals", 0),
                t("rcsb_entry_info.polymer_entity_count_RNA", "equals", 0)]},
            "return_type": "entry", "request_options": {"return_all_hits": True}}

def main():
    cfg = yaml.safe_load(open(sys.argv[1])); out = sys.argv[2]
    ids = [h["identifier"] for h in requests.post(S, json=q(cfg), timeout=120).json()["result_set"]]
    random.Random(cfg["seed"]).shuffle(ids)
    rows = []
    for pid in ids:
        if len(rows) >= cfg["n_targets"]: break
        e = requests.get(f"{D}/entry/{pid}", timeout=60).json()
        ents = e["rcsb_entry_container_identifiers"]
        poly, nonpoly = ents.get("polymer_entity_ids", []), ents.get("non_polymer_entity_ids", [])
        seqs, ok = [], True
        for i in poly:
            pe = requests.get(f"{D}/polymer_entity/{pid}/{i}", timeout=60).json()
            seqs.append(pe["entity_poly"]["pdbx_seq_one_letter_code_can"].replace("\n", ""))
        if sum(map(len, seqs)) > cfg["max_total_residues"]: continue
        lig = None
        for i in nonpoly:
            ne = requests.get(f"{D}/nonpolymer_entity/{pid}/{i}", timeout=60).json()
            cid = ne["pdbx_entity_nonpoly"]["comp_id"]
            if cid in IGNORE: continue
            cc = requests.get(f"{D}/chemcomp/{cid}", timeout=60).json()
            smi = (cc.get("rcsb_chem_comp_descriptor") or {}).get("smiles")
            hv = cc["chem_comp"].get("formula_weight") or 0
            if smi and 150 < hv < 700: lig = (cid, smi, hv); break
        if not lig: continue
        rows.append(dict(pdb_id=pid, release=e["rcsb_accession_info"]["initial_release_date"][:10],
                         resolution=e["rcsb_entry_info"]["resolution_combined"][0],
                         protein_seqs="|".join(seqs), ligand_id=lig[0], ligand_smiles=lig[1], ligand_mw=lig[2]))
        print(f"[{len(rows)}/{cfg['n_targets']}] {pid} {lig[0]}", file=sys.stderr)
    pd.DataFrame(rows).to_csv(out, sep="\t", index=False)

if __name__ == "__main__": main()
