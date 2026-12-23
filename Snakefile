configfile: "config.yaml"
import pandas as pd, os
TARGETS = pd.read_csv("work/targets.tsv", sep="\t").pdb_id.tolist() if os.path.exists("work/targets.tsv") else []

rule all:
    input: "results/report.html"

rule select_targets:
    output: "work/targets.tsv"
    shell: "python scripts/select_targets.py config.yaml {output}"

rule prepare:
    input: "work/targets.tsv"
    output: fasta="work/{pid}/input.fasta", ref="work/{pid}/ref.cif"
    shell: "python scripts/prepare_inputs.py {input} {wildcards.pid} {output.fasta} {output.ref}"

rule predict:       # swap this rule to evaluate any other model; everything downstream is model-agnostic
    input: "work/{pid}/input.fasta"
    output: directory("work/{pid}/pred")
    params: msa="--use-msa-server" if config["use_msa_server"] else "", n=config["num_samples"]
    resources: gpu=1
    shell: "chai-lab fold {params.msa} --num-diffn-samples {params.n} {input} {output}"

rule score:
    input: ref="work/{pid}/ref.cif", pred="work/{pid}/pred"
    output: "work/{pid}/scores.tsv"
    shell: "python scripts/score_target.py {wildcards.pid} {input.ref} {input.pred} {output}"

rule report:
    input: expand("work/{pid}/scores.tsv", pid=TARGETS), "work/targets.tsv"
    output: tsv="results/results.tsv", html="results/report.html"
    shell: "python scripts/report.py 'work/*/scores.tsv' work/targets.tsv {output.tsv} {output.html}"
