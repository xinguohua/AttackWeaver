# Graph pairs and annotations

[Scenario index](annotations/scenarios.csv) · [Download guide](../website/code-guide.html#pairs) · [Construction code](../attackweaver/pairs.py) · [Data sources](../THIRD_PARTY_NOTICES.md)

Pair IDs identify individual pairs. Graph IDs identify their query and candidate graphs.

## Benign-derived graph pairs

Split each provenance graph chronologically in an 8:1:1 ratio before sampling. Within each split, sample two weakly connected subgraphs independently by breadth-first traversal. Draw the query size uniformly from 2 to 20 on each attempt and use 20 nodes for the candidate. Keep the directed relations among the sampled nodes. The seed is 2026.

VF2 assigns **1** when an injective mapping preserves node types, relation types and edge directions from the query into the candidate. Otherwise the label is **0**. Only the training split is used to fit the matcher.

| Source index | Train | Validation | Test | Positive | Negative |
|---|---:|---:|---:|---:|---:|
| [E3-Trace](graph_pairs/benign/e3-trace/index.json) | 8,000 | 1,000 | 1,000 | 9,292 | 708 |
| [E3-Theia](graph_pairs/benign/e3-theia/index.json) | 8,000 | 1,000 | 1,000 | 4,139 | 5,861 |
| [E3-Cadets](graph_pairs/benign/e3-cadets/index.json) | 8,000 | 1,000 | 1,000 | 7,122 | 2,878 |
| [E3-ClearScope](graph_pairs/benign/e3-clearscope/index.json) | 8,000 | 1,000 | 1,000 | 1,970 | 8,030 |
| [E5-Theia](graph_pairs/benign/e5-theia/index.json) | 8,000 | 1,000 | 1,000 | 3,228 | 6,772 |
| [E5-Cadets](graph_pairs/benign/e5-cadets/index.json) | 8,000 | 1,000 | 1,000 | 1,414 | 8,586 |
| [ATLAS](graph_pairs/benign/atlas/index.json) | 8,000 | 1,000 | 1,000 | 3,956 | 6,044 |
| [OpTC](graph_pairs/benign/optc/index.json) | 8,000 | 1,000 | 1,000 | 6,497 | 3,503 |
| **Total** | 64,000 | 8,000 | 8,000 | **37,618** | **42,382** |

Theia uses the all-zero UUID for an absent second object. The reader skips it in that position and retains valid second objects with the suffix `:2`. OpTC process creation maps to SPAWN. File and thread creation retain CREATE. The reader preserves file paths, process images, network endpoints and operation attributes. Conflicting event IDs stop the import. The E5-Theia window uses the first 260,000 records to support 20-node candidates in all three splits.

For CDM logs, entity declarations take precedence. When declarations lack names, the reader uses the executable recorded on the event and the absolute path of the corresponding operand. Only operations with clear file semantics can supply a missing file type. Each split resolves its own event evidence. Training aliases exclude ambiguous names and entities absent from sampled training graphs.

Each source index lists the source file, timestamps, event counts, graph shards and pair shards. Use `after` (inclusive), `before` (exclusive) and `record_limit` when present as the arguments to `prepare --after … --before … --limit …`. The ATLAS index uses the S2 interval preceding the first positive source marker. All 21,312 source records in this interval have negative markers. Timestamps for ATLAS retain the source host clock. The remaining timestamps are Unix nanoseconds.

## Report-derived graph pairs

Three doctoral researchers in system security verified the query graphs and attack annotations used in the study. The annotated attack nodes for each scenario form its ground-truth community $G_{\mathrm{gt}}$.

Each report section below links to the annotations for that excerpt. A candidate receives **1** if it contains all annotated nodes and directed relations for the excerpt, and **0** otherwise. Repeated events with the same endpoints and relation describe one directed edge. A reported inbound connection can appear in the log as a receive operation. In E5 §8.6.5, Firefox wrote and executed `/run/shm/lc` at 18:54:45 UTC. Later in the same attack, sshd (PID 1162) opened `/var/log/sshdlog` with `O_WRONLY|O_CREAT` at 18:58:19 UTC. The corresponding CDM20 event is `OPEN`. In OpTC, two flow starts and a file creation record the browser download.

| Scenario | Report section and IDs | Nodes | Events | Positive | Negative |
|---|---|---:|---:|---:|---:|
| [01-e3-theia](graph_pairs/report/01-e3-theia/index.json) | [E3 §3.3.4](annotations/01-e3-theia.json) | 4 | 2 | 1 | 999 |
| [02-e3-theia](graph_pairs/report/02-e3-theia/index.json) | [E3 §3.11.5.1](annotations/02-e3-theia.json) | 2 | 1 | 5 | 995 |
| [03-e3-theia](graph_pairs/report/03-e3-theia/index.json) | [E3 §4.6.2–4.6.3](annotations/03-e3-theia.json) | 9 | 17 | 1 | 999 |
| [04-e3-trace](graph_pairs/report/04-e3-trace/index.json) | [E3 §3.2.4](annotations/04-e3-trace.json) | 6 | 3 | 1 | 999 |
| [05-e3-trace](graph_pairs/report/05-e3-trace/index.json) | [E3 §3.15.2](annotations/05-e3-trace.json) | 2 | 1 | 1 | 999 |
| [06-e3-cadets](graph_pairs/report/06-e3-cadets/index.json) | [E3 §3.1.3](annotations/06-e3-cadets.json) | 2 | 90 | 1 | 999 |
| [07-e3-cadets](graph_pairs/report/07-e3-cadets/index.json) | [E3 §3.13.4.3](annotations/07-e3-cadets.json) | 3 | 263 | 18 | 982 |
| [08-e3-cadets](graph_pairs/report/08-e3-cadets/index.json) | [E3 §3.14.4.3](annotations/08-e3-cadets.json) | 3 | 127 | 1 | 999 |
| [09-e3-clearscope](graph_pairs/report/09-e3-clearscope/index.json) | [E3 §3.6.4.3](annotations/09-e3-clearscope.json) | 6 | 3 | 1 | 999 |
| [10-e3-clearscope](graph_pairs/report/10-e3-clearscope/index.json) | [E3 §4.2.5.2](annotations/10-e3-clearscope.json) | 3 | 2 | 13 | 987 |
| [11-atlas](graph_pairs/report/11-atlas/index.json) | [ATLAS Table 2, S-1 (PL)](annotations/11-atlas.json) | 2 | 2 | 2 | 998 |
| [12-atlas](graph_pairs/report/12-atlas/index.json) | [ATLAS Table 2, S-2 (PL)](annotations/12-atlas.json) | 2 | 2 | 2 | 998 |
| [13-atlas](graph_pairs/report/13-atlas/index.json) | [ATLAS Table 2, S-3 (PA)](annotations/13-atlas.json) | 2 | 3 | 2 | 998 |
| [14-atlas](graph_pairs/report/14-atlas/index.json) | [ATLAS Table 2, S-4 (PA)](annotations/14-atlas.json) | 2 | 3 | 3 | 997 |
| [15-atlas](graph_pairs/report/15-atlas/index.json) | [ATLAS Table 2, M-1 (PL)](annotations/15-atlas.json) | 2 | 2 | 2 | 998 |
| [16-atlas](graph_pairs/report/16-atlas/index.json) | [ATLAS Table 2, M-2 (PL)](annotations/16-atlas.json) | 2 | 2 | 2 | 998 |
| [17-atlas](graph_pairs/report/17-atlas/index.json) | [ATLAS Table 2, M-3 (PL)](annotations/17-atlas.json) | 2 | 4 | 5 | 995 |
| [18-atlas](graph_pairs/report/18-atlas/index.json) | [ATLAS Table 2, M-4 (PA)](annotations/18-atlas.json) | 2 | 3 | 10 | 990 |
| [19-atlas](graph_pairs/report/19-atlas/index.json) | [ATLAS Table 2, M-5 (PL)](annotations/19-atlas.json) | 2 | 1 | 1 | 999 |
| [20-atlas](graph_pairs/report/20-atlas/index.json) | [ATLAS Table 2, M-6 (PA)](annotations/20-atlas.json) | 2 | 3 | 3 | 997 |
| [21-e5-theia](graph_pairs/report/21-e5-theia/index.json) | [E5 §8.6.3](annotations/21-e5-theia.json) | 7 | 27 | 1 | 999 |
| [22-e5-theia](graph_pairs/report/22-e5-theia/index.json) | [E5 §8.6.5 (14:54 EDT)](annotations/22-e5-theia.json) | 2 | 2 | 1 | 999 |
| [23-e5-theia](graph_pairs/report/23-e5-theia/index.json) | [E5 §8.6.5](annotations/23-e5-theia.json) | 2 | 1 | 1 | 999 |
| [24-e5-cadets](graph_pairs/report/24-e5-cadets/index.json) | [E5 §9.3.3.4](annotations/24-e5-cadets.json) | 3 | 2 | 1 | 999 |
| [25-e5-cadets](graph_pairs/report/25-e5-cadets/index.json) | [E5 §10.4, ta1-cadets-2](annotations/25-e5-cadets.json) | 3 | 152 | 1 | 999 |
| [26-optc](graph_pairs/report/26-optc/index.json) | [OpTC Day 1, h201, 11:23:29](annotations/26-optc.json) | 4 | 3 | 1 | 999 |
| **Total** | | | | **81** | **25,919** |

### Annotations

For each scenario, the index identifies the node and event tables in `node_file` and `edge_file`. Events may involve endpoints outside the node list. For each report excerpt, `node_ids` and `event_ids` in `behavior_file` identify the nodes and directed events used to label its graph pairs.

The [scenario index](annotations/scenarios.csv) lists the report reference, log interval, source filenames and relative file paths for all 26 scenarios. The [query mappings](annotations/query_mappings.csv) link report relations to event IDs and distinguish direct, indirect and contextual evidence.

- **Nodes** list the identifier and entity type. The flag `matched_in_source` indicates whether the identifier occurs in the inspected log interval.
- **Events** retain the event UUID, actor, operation, object, timestamp, annotated direction and source file and row. Multiple events may describe the same directed relation. For CDM events, the second object has the event UUID followed by `:2`. The ClearScope host UUID is stored in `host_id` when present. For ATLAS, the row number counts tab-delimited Windows records, including the header. The marker_rows field links to one or more compatible host-1 observations at the same second. A match can cover several file accesses within that second.
- **Query graphs** map a scenario and report section to typed entities and directed triples. ATLAS examples illustrate phishing links and attachments from Table 2 of the ATLAS paper.
- **Observations** identify interactions between listed nodes or source events marked positive by ATLAS. ATLAS rows identify the archive member, host, one-based position in the event array, clock time, marker and SHA-256 of the event string. For file accesses, the access field retains the Windows operation. Within each host trace, process_id hashes the PID and image name joined by a colon, and file_id hashes the path. Both use SHA-256 on the UTF-8 source fields.

The E3 Firefox examples map the report’s browser activity to distinct process IDs. In E3 §3.3.4, the query covers the Firefox web connection and file write. The scenario logs also record a separate Fluxbox connection.

ATLAS report examples use the host-1 browser connection or document read in the indicated campaign. Source event IDs combine the scenario, host and record number. The log parser tracks each process by host, PID and the first event of its lifetime, resetting on creation, exit or an image change. The observation file retains the source PID and image hash for marker lookup.

From the [ATLAS revision](https://github.com/purseclab/ATLAS/tree/e46096d1947e4f059e73a0ac2b9a9707812fd4bc), extract `raw_logs/S1.zip` and `raw_logs/S2.zip` for Windows events. Keep the marker archive `paper_experiments/S1.zip` compressed. To link CDM or OpTC events, supply the node CSV with the original audit logs.

~~~bash
attackweaver prepare S2/logs/security_events.txt --before 1536857434000000000 --output s2.jsonl
attackweaver build-pairs --dataset atlas --events s2.jsonl --query-min 2 --output s2-benign
attackweaver prepare paper_experiments/S1.zip --atlas-annotations --output markers.csv.gz
attackweaver prepare S1/logs/security_events.txt --output s1.jsonl
attackweaver build-pairs --dataset atlas --events s1.jsonl --query data/query_graphs/11-atlas.json --annotation data/annotations/11-atlas.json --output s1-pairs
attackweaver prepare trace.json --link-nodes data/annotations/nodes/05-e3-trace.csv --output links.csv.gz
~~~

## Read a pair

Each gzip JSONL record specifies `pair_id`, `dataset`, `scenario_id`, `split`, `query_graph_id`, `candidate_graph_id` and `label`. Graph IDs are SHA-256 digests of the compact, key-sorted JSON graph. Nodes map entity IDs to types. Observed edges store `[source, relation, target, timestamp, event_id]`. Report edges contain the first three fields.

```python
from attackweaver.pairs import load_pairs, vf2_label

row, query, candidate = next(load_pairs("data/graph_pairs/benign/e3-trace", "test"))
assert row["label"] == int(vf2_label(query, candidate))

row, query, candidate = next(load_pairs("data/graph_pairs/report/03-e3-theia", "report"))
print(row["scenario_id"], len(candidate["nodes"]), row["label"])
```

## Build pairs

When present, `actor_attributes` and `object_attributes` describe the executable, arguments, file path or network endpoints. The `event_attributes` object records operation-specific fields such as size and flags. During hunting, repeated events with matching attributes can share an edge if no incoming event at its source or outgoing event at its destination intervenes. Each edge keeps its earliest timestamp and the IDs of its constituent events. Entities with missing or conflicting semantic evidence stay separate. The matcher can score equivalent entities together. The reasoner expands each selected representative into its original members and verifies that consecutive events share an endpoint in the right direction and that known timestamps never decrease.

Run commands from the project root. The [CSV example](examples/events.csv) uses OpTC field names. The JSONL output uses `event_id`, `actor_id`, `actor_type`, `object_id`, `object_type`, `relation` and `timestamp`.

```bash
attackweaver prepare ta1-theia-e3-official-5m.json.tar.gz --after 1522540800000000000 --before 1523377200000000000 --limit 180000 --output benign.jsonl
attackweaver build-pairs --dataset e3-theia --events benign.jsonl --query-min 2 --output benign-pairs
attackweaver prepare ta1-theia-e3-official-6r.bin.json --after 1523382120000000000 --before 1523382360000000000 --output attack.jsonl
attackweaver build-pairs --dataset e3-theia --events attack.jsonl --query data/query_graphs/03-e3-theia.json --annotation data/annotations/03-e3-theia.json --one-hop --pair-offset 1000 --output report-pairs
```

The report sampler applies the same simplification and weighted Leiden partitioning as `hunt`, restores entity IDs and shuffles communities with seed 2026. It samples whole communities and 20-node BFS subgraphs. Scenarios 03, 12 and 26 also sample one-hop neighborhoods (`--one-hop --pair-offset 1000`). Communities with the same sole external neighbor are also sampled together with that neighbor. OpTC Parquet input requires `.[optc]`. Candidates are deduplicated by node set. Only the containment test uses the annotated entities and relations.

## Instruction examples

[Six examples](examples/instructions.jsonl) include the complete scenario description, ATT&CK technique, candidate triples or paths and target answer. Each source record includes its metadata file, host-log archive, member, one-based line numbers, Sysmon event IDs, UTC timestamps and SHA-256 checksums. The [prompt examples](../website/prompt-templates.html) link to the corresponding reports and logs at the recorded OTRF commit. Option letters follow the listed evidence order.

Verify the files from the repository root with `shasum -a 256 -c data/SHA256SUMS`.
