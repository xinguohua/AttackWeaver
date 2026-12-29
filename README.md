# AttackWeaver

**Match then Reason through GNN-LLM Synergy for Provenance-based Threat Hunting**

[Project website](https://sites.google.com/view/attackweaver/home) · [Local guide](website/code-guide.html) · [Graph pairs](data/README.md) · [Annotations](data/annotations/scenarios.csv) · [Prompts](website/prompt-templates.html) · [RQ4](supplementary/rq4/README.md)

## Overview

AttackWeaver searches system audit logs for behavior described in a threat report. A graph neural network (GNN) matches the report query against provenance communities and scores the supporting evidence. A language model then follows observed events to reconstruct paths that collectively explain the report.

## Framework

1. **Prepare the graphs.** Represent audit events as directed entity–relation–entity triples. Simplify repeated structures and partition the graph with weighted Leiden clustering.
2. **Match the query.** Encode the graphs with TransE and a five-layer GNN. Use cross-graph interactions to score edges, then encode the weighted evidence graph to estimate the match probability.
3. **Reconstruct the paths.** Start from the highest-scoring entities, explore incoming and outgoing events across communities, and select up to seven events per round. Stop when the paths cover the reported steps or the search reaches depth six. The matcher scores simplified nodes. Path expansion and coverage checks use the original event IDs, directed endpoints and timestamps.

The [model settings](attackweaver/config.py) use Leiden resolution γ = 1.0, node and edge state dimensions of 32 and 16, compactness weight λ = 0.3 and matching threshold T = 0.4.

## Installation

Use Python 3.9–3.12. Extract `AttackWeaver.zip` and open a terminal in the folder where you extracted it. On macOS or Linux, run

```bash
cd AttackWeaver
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

Install `python -m pip install -e ".[training,test]"` for local language-model inference, LoRA training and tests. Run `python -m pytest -q` to check the implementation.

## Quick Start

```bash
attackweaver --help
attackweaver demo
```

The offline demo runs a small graph through an untrained matcher and a deterministic path selector. Its JSON output includes community scores, node and event importance, selected event IDs and a coverage decision.

The following small example runs one optimization step and reloads the resulting checkpoint.

```bash
attackweaver prepare data/examples/events.csv --output events.jsonl --graph graph.json
attackweaver build-pairs --events events.jsonl --dataset example --size 3 --limit 30 --output pairs
attackweaver train --pairs pairs --steps 1 --epochs 1 --output checkpoints
attackweaver hunt --events events.jsonl --report data/examples/report.txt --weights checkpoints --allow-partial --offline
```

Use a new or empty output directory for each `build-pairs` and `train` run. If any benign split yields no pairs, sampling stops without saving the run. For the small example, keep `--size 3`. To compress normalized events, use `--output events.jsonl.gz` and pass the same filename to `--events`.

## Data Preparation

`prepare` accepts CDM18 and CDM20 JSON, OpTC arrays, JSONL or CSV, and ATLAS security events or directed DOT. Pass related files together to resolve cross-file identifiers. Use `--after` and `--before` for a half-open time interval. The [data guide](data/README.md) describes event fields and graph construction.

The matcher fits TransE on training pairs only. At inference, it uses the mean training embedding for unseen entities of a known type and a global mean for unseen types or relations. The output includes these counts under `oov`.

The [example report](data/examples/report.txt) shows the explicit triple syntax. For prose reports, pass a typed graph with `--query`. To import [EXTRACTOR](https://github.com/ksatvat/Extractor) output, install Graphviz and use `--query report.dot`. The loader also accepts an `ExtractionArtifact` or `QueryGraphArtifact` and checks its report digest.

For a local language model, install the training dependencies and set `MODEL` to the directory containing the model and tokenizer. Run the quick start above, then use the six examples to train an adapter and run a small search.

```bash
MODEL=models/Qwen2.5-14B
attackweaver train --model "$MODEL" --lora-samples data/examples/instructions.jsonl --epochs 1 --output adapter
head -n 2 events.jsonl > observed.jsonl
attackweaver hunt --events observed.jsonl --report data/examples/report.txt --weights checkpoints --allow-partial --model "$MODEL" --adapter adapter --constrained
```

For a full training run, supply a benign pair directory, an instruction file in the example format, a report, its query and the observed events. The trainer also accepts preformatted text in the `input` field. For step selection, place each choice on a separate line under `Options:` and use a letter such as `A.` as its prefix. For coverage, use `True` or `False` as the answer.

```bash
attackweaver train --pairs data/graph_pairs/benign/e3-theia --output weights
attackweaver train --model "$MODEL" --lora-samples instructions.jsonl --output tuned
attackweaver hunt --events deployment.jsonl --report report.txt --query query.json --weights weights --model "$MODEL" --adapter tuned --constrained
```

The matcher uses Adam with learning rate 0.0001 and batches of 20 pairs for 500,000 steps. LoRA uses rank 8 and five epochs. The adapter directory includes `training_stats.json` with the SHA-256 digest of the instruction file. Use `--epochs` to set the number of TransE or LoRA epochs. Set `--device` for training and inference. For separate devices, use `hunt --llm-device` to override the language model device. On Apple Silicon, LoRA training supports `--device mps`. Use CPU inference for long prompts on memory-limited Macs. For structured local inference, `hunt --constrained` limits decoding to candidate event IDs and a joint coverage decision. This mode leaves both step-description arrays empty. Supply local checkpoints for model inference. The hunt command takes no ground-truth labels.

## Graph Pairs and Annotations

Pair IDs identify individual pairs. Graph IDs identify their query and candidate graphs.

The [data guide](data/README.md) links the graph shards and explains the labeling procedure. The [scenario index](data/annotations/scenarios.csv) maps 26 scenarios to [query graph examples](data/query_graphs/), [nodes](data/annotations/nodes/) and [events](data/annotations/edges/). The 80,000 benign pairs use chronological splits. The report collection includes 26,000 pairs from 26 report excerpts. The [query mappings](data/annotations/query_mappings.csv) connect report relations to observed events. Each example links to its source event IDs and graph files in the [data guide](data/README.md). [Source event extraction](attackweaver/annotations.py) links observations to log records.

## Prompt Templates

See the [runtime prompt builders](attackweaver/prompts.py), [rendered prompts](website/prompt-templates.html) and [six instruction examples](data/examples/instructions.jsonl). The examples cover step selection and collective path coverage.

## Citation

Guohua Xin, Guangquan Xu, Yao Zhang, Xiaofei Xie, Tuoyu Chen, Hongpeng Bai, Zhihong Tian, Wei Yu and Daxin Tian. *AttackWeaver: Match then Reason through GNN-LLM Synergy for Provenance-based Threat Hunting.* [Project website](https://sites.google.com/view/attackweaver/home)

## License

The AttackWeaver source code is available under the [MIT License](LICENSE). The datasets and third-party materials retain their respective terms. See [third-party notices](THIRD_PARTY_NOTICES.md).
