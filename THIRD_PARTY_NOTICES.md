# Third-party notices

## Provenance graphs and annotations

- DARPA [Transparent Computing](https://github.com/darpa-i2o/Transparent-Computing) E3 and E5 and [OpTC](https://github.com/FiveDirections/OpTC-data) provide audit logs and threat reports. Graph shards contain typed subgraphs and source event identifiers.
- [ATLAS](https://github.com/purseclab/ATLAS/tree/e46096d1947e4f059e73a0ac2b9a9707812fd4bc) provides Windows event logs under `raw_logs/` and the corresponding markers under `paper_experiments/`. Query examples follow Table 2 of the [ATLAS paper](https://www.usenix.org/system/files/sec21-alsaheel.pdf). See [Apache License 2.0](licenses/Apache-2.0.txt). Abdulellah Alsaheel, Yuhong Nan, Shiqing Ma, Le Yu, Gregory Walkup, Z. Berkay Celik, Xiangyu Zhang and Dongyan Xu. “ATLAS: A Sequence-Based Learning Approach for Attack Investigation.” USENIX Security 2021, pp. 3005–3022.
- The [scenario index](data/annotations/scenarios.csv) lists the source files for the [node and event annotations](https://api.github.com/repositories/1239596674/contents/Ground_Truth?ref=9ad517ab4522be193cf1a8031b95540720165446). See [Apache License 2.0](licenses/Apache-2.0.txt).

## Instruction data

- [OTRF Security Datasets](https://github.com/OTRF/Security-Datasets/tree/d9d40ef123d2c87d5d3df28c96bcab4f0faccc87). Copyright © 2021 Open Threat Research Forge. [MIT License](licenses/OTRF-MIT.txt). The six examples combine scenario descriptions, ATT&CK mappings and triples derived from host events.
- [Comprehensive Advanced Persistent Threats Dataset](https://github.com/AbSamad99/APTsDataset). Abdulrahman Syed, Boubakr Nour, Makan Pourzandi, Chadi Assi and Mourad Debbabi, *IEEE Networking Letters*, 2025. [DOI](https://doi.org/10.1109/LNET.2025.3551989). [CC BY 4.0](licenses/APTsDataset-CC-BY-4.0.txt).
- [Splunk Attack Data](https://github.com/splunk/attack_data). Copyright Splunk Inc. [Apache License 2.0](licenses/Splunk-Apache-2.0.txt).

The paper uses the latter two sources for scenario descriptions and technique mappings alongside OTRF.
