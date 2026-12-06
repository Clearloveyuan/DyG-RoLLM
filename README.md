<div align="center">

# DyG-RoLLM

### Node Role-Guided LLMs for Dynamic Graph Clustering

**Dongyuan Li · Ying Zhang · Yaozu Wu · Renhe Jiang**

*The ACM Web Conference 2026 (WWW '26)*

[![WWW 2026](https://img.shields.io/badge/WWW-2026-1f6feb?style=flat-square)](https://doi.org/10.1145/3774904.3792704)
[![arXiv](https://img.shields.io/badge/arXiv-2603.13799-b31b1b?style=flat-square&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2603.13799)
[![DOI](https://img.shields.io/badge/DOI-10.1145%2F3774904.3792704-f5a623?style=flat-square)](https://doi.org/10.1145/3774904.3792704)
[![Python](https://img.shields.io/badge/Python-3.11-3776ab?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-%E2%89%A52.2-ee4c2c?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![LLM](https://img.shields.io/badge/LLM-GPT--4o-10a37f?style=flat-square)](https://platform.openai.com/docs/models)

[📄 Paper](https://doi.org/10.1145/3774904.3792704) &nbsp;·&nbsp;
[📑 arXiv](https://arxiv.org/abs/2603.13799) &nbsp;·&nbsp;
[🚀 Quick Start](#-quick-start) &nbsp;·&nbsp;
[📊 Datasets](#-datasets) &nbsp;·&nbsp;
[📝 Citation](#-citation)

</div>

<p align="center">
  <img src="assets/framework.png" alt="Overview of DyG-RoLLM" width="96%">
</p>
<p align="center"><em>Overview of DyG-RoLLM.</em></p>

---

## ✨ Highlights

DyG-RoLLM clusters every snapshot of a dynamic graph **and explains why** each node belongs to its community.

- 🧩 **Orthogonal role / community subspaces.** The temporal node representation is split into two
  orthogonal parts. Nodes with similar roles but different communities stay distinguishable.
- 🎭 **Five interpretable role prototypes** act as semantic anchors: *Leader*, *Contributor*,
  *Wanderer*, *Connector* and *Newcomer*.
- 🧠 **Hierarchical LLM reasoning.** An LLM reasons over node-, community- and evolution-level
  descriptions in five steps. Its consistency feedback refines the node representations during
  training.
- 💬 **Natural-language explanations** for every reasoned assignment, with a final confidence split
  into a structural and a semantic part.

## 🎭 Node roles

| role | description |
|:---|:---|
| 👑 **Leader** | high-centrality hub maintaining a stable core set of internal connections |
| 🤝 **Contributor** | moderate connectivity, consistently present, mostly intra-community links |
| 🧭 **Wanderer** | weakly connected boundary node, low clustering, high migration potential |
| 🌉 **Connector** | inter-community bridge, high betweenness / participation, low internal clustering |
| 🌱 **Newcomer** | recently joined node with volatile connections and fast-changing metrics |


## 🗂️ Repository layout

```
DyG-RoLLM
├── main.py                 # entry point: training, reasoning, evaluation
├── configs/                # default.yaml + ec3k.yaml + wikipedia.yaml
├── dygrollm/
│   ├── models/             # GAT-GRU encoder, orthogonal decomposition, clustering head, role prototypes
│   ├── losses.py           # modularity, temporal smoothing, prototype, agreement and consistency losses
│   ├── semantics/          # role compositions, evolution events, hierarchical text descriptions
│   ├── llm/                # prompts, OpenAI-compatible client, LLM reasoner
│   ├── data/               # loaders and input features
│   ├── trainer.py          # training schedule, reasoning rounds, fusion, cluster-level reasoning
│   ├── refine.py           # modularity-based structural refinement
│   └── metrics.py          # NMI and NF1
└── scripts/                # environment setup and dataset construction
```

## ⚙️ Installation

```bash
conda env create -f environment.yml
conda activate dygrollm
# PyTorch: pick the build that matches your CUDA driver (cu118 | cu121 | cu124 | cu126 | cu128 | cpu)
pip install torch --index-url https://download.pytorch.org/whl/cu126
```

## 🔑 LLM access

The reasoning stage calls an OpenAI-compatible endpoint through the Responses API. The paper uses
**GPT-4o** (`llm.model: gpt-4o`).

```bash
cp .env.example .env        # set OPENAI_API_KEY (and OPENAI_BASE_URL for another compatible endpoint)
```

> [!TIP]
> **Keeping the cost under control**
> - Only uncertain nodes are sent to the LLM (at most `llm.nodes_per_snapshot` per snapshot and
>   round), and several nodes share one request.
> - Every answer is cached locally (`llm.cache_path`), so rerunning the same requests is free.
> - `llm.budget_usd` is a hard cap per `main.py` call. Requests beyond it are skipped, and their
>   nodes keep the GNN assignment.
> - `llm.dry_run=true` estimates calls, tokens and cost without calling the API. The scores of a dry
>   run include no reasoning.

## 📊 Datasets

We do not redistribute any dataset or the synthetic-data generator. Please obtain them from their
original providers. Some providers require you to accept their terms of use or to contact the
authors. Please cite the original papers and follow each provider's license (for example, the
SocioPatterns data are released under CC BY-NC-SA).

| dataset | type | original source |
|:---|:---|:---|
| **BD / EC / DR / MS** | synthetic: Birth-Death, Expansion-Contraction, Disappear-Reappear, Merge-Split | Dynamic benchmark generator of Greene, Doyle and Cunningham, [*Tracking the evolution of communities in dynamic social networks*](http://mlg.ucd.ie/dynamic/), ASONAM 2010. The generator is distributed by its authors (contact them if the package is not available there). |
| **Wikipedia** | votes in Wikipedia administrator elections | [SNAP wiki-Elec](https://snap.stanford.edu/data/wiki-Elec.html), Leskovec, Huttenlocher and Kleinberg, ICWSM 2010 |
| **Dublin** | face-to-face contacts | [SocioPatterns "Infectious"](https://sociopatterns.org/datasets/infectious-exhibition-dynamic-contact-networks/), Isella et al., J. Theor. Biol. 2011; also on [Network Repository](https://networkrepository.com/) as `ia-contacts_dublin` |
| **arXiv** | co-authorship / citation (hep-ph) | [SNAP cit-HepPh](https://snap.stanford.edu/data/cit-HepPh.html), Leskovec, Kleinberg and Faloutsos, KDD 2005; also on [Network Repository](https://networkrepository.com/) as `ca-cit-HepPh` |
| **Stack-Overflow** | user interactions | [SNAP sx-stackoverflow](https://snap.stanford.edu/data/sx-stackoverflow.html), Paranjape, Benson and Leskovec, WSDM 2017 |
| **Flickr** | social links (growth) | [MPI-SWS Flickr growth](https://socialnetworks.mpi-sws.org/data-wosn2008.html), Mislove et al., WOSN 2008 |
| **Youtube** | social links (growth) | [MPI-SWS YouTube growth](https://socialnetworks.mpi-sws.org/data-wosn2008.html), Mislove et al., WOSN 2008 |


<details>
<summary><b>🧪 Synthetic data: the Greene generator and EC-3K</b></summary>

<br>

1. Obtain the generator package from its authors (see the table above).
2. Compile it with `make all`. This produces `bench_birthdeath`, `bench_expand`, `bench_hide`,
   `bench_mergesplit` and `bench_switch`.
3. Point `GEN` to that directory:

```bash
GEN=/path/to/generator bash scripts/build_datasets.sh ec3k
```

**EC-3K** (`configs/ec3k.yaml`) is built with the expansion / contraction generator: at every step
one community grows and one shrinks, moving 10% of their members. The exact call is (also written to
`data/generated/ec3k/PARAMS.txt`):

```bash
bench_expand -seed 21111983 -s 10 -N 3000 -k 14 -maxk 28 -muw 0.6 -p 0 -minc 25 -maxc 300 -expand 1 -contract 1 -r 0.1
```

| parameter | value | meaning |
|:---|:---|:---|
| `-N` | 3000 | number of nodes |
| `-s` | 10 | number of snapshots T |
| `-k` / `-maxk` | 14 / 28 | average / maximum degree |
| `-muw` | 0.6 | mixing parameter: 60% of the edges of a node leave its community |
| `-p` | 0 | probability that a node switches community at random in a step |
| `-minc` / `-maxc` | 25 / 300 | community size range |
| `-expand` / `-contract` / `-r` | 1 / 1 / 0.1 | communities expanding / contracting per step, share of members moved |
| `-seed` | 21111983 | generator seed (fixed) |

| snapshots | active nodes per snapshot | edges per snapshot | communities per snapshot | community sizes |
|:-:|:-:|:-:|:-:|:-:|
| 10 | 2,969–3,000 | 20,127–20,336 | 29 | 24–280 |

The output is `expand.t01 … t10.{edges,comm}` in `data/generated/ec3k/`. The ground truth is the
generator's community assignment. `configs/ec3k.yaml` sets `data.num_clusters: gt`, i.e. K = 29
(only the number of communities is used).

The other evolution events use the corresponding executable with the same core parameters. Run each
command in its own empty directory and use it with `data.name: snapshots` and `data.root: <that directory>`:

```bash
# Birth-Death (BD): communities are created / removed
bench_birthdeath -seed 21111983 -s 10 -N 3000 -k 14 -maxk 28 -muw 0.6 -p 0 -minc 25 -maxc 300 -birth 1 -death 1
# Disappear-Reappear (DR): a share of the communities is hidden for one step
bench_hide       -seed 21111983 -s 10 -N 3000 -k 14 -maxk 28 -muw 0.6 -p 0 -minc 25 -maxc 300 -hide 0.1
# Merge-Split (MS): communities merge / split
bench_mergesplit -seed 21111983 -s 10 -N 3000 -k 14 -maxk 28 -muw 0.6 -p 0 -minc 25 -maxc 300 -merge 1 -split 1
```

Use `-N` (number of nodes) and `-s` (number of snapshots) for larger graphs. The per-step event
counts (`-birth`, `-death`, `-merge`, `-split`, `-expand`, `-contract`, `-hide`) set how strongly the
communities change.

</details>

<details>
<summary><b>🌐 Wikipedia: SNAP wiki-Elec, 5 overlapping snapshots</b></summary>

<br>

```bash
bash scripts/build_datasets.sh wikipedia     # downloads wikiElec.ElecBs3.txt.gz from SNAP
# without internet access: download it by hand, then
python scripts/prepare_wikipedia.py --archive /path/to/wikiElec.ElecBs3.txt.gz
```

`scripts/prepare_wikipedia.py` builds the dataset in four steps:

1. **Parse.** The data are the votes in the Wikipedia administrator elections from 2003 to 2008.
   - Every vote becomes an edge voter → candidate at the time of the vote.
   - Every nomination becomes an edge nominator → candidate at the election time.
   - A vote without a valid timestamp takes the election time.
   - Result: 7,220 nodes and 116,677 timestamped edges in `data/real/wikipedia.txt` ("u v t",
     sorted by time).
2. **Snapshots.** The edges are sorted by time and split into **T = 5 overlapping sliding windows**.
   - Each window holds 40% of the temporal edges. The first window starts at the earliest edge, the
     last ends at the latest, and the others are evenly spaced in between.
   - Each snapshot has 3,499–4,442 active nodes and 43,830–44,408 edges.
   - Training and labels use the same split (`dygrollm/data/loaders.py: temporal_bins`,
     `data.temporal_window: 0.4`).
3. **Reference labels.** wiki-Elec has no ground-truth communities.
   - Louvain is run 10 times on every snapshot, and the partition with the highest modularity is kept.
   - Only the nodes of the largest connected component of a snapshot (about 54% of its nodes) are
     labelled and scored, for every method.
   - These components contain 6–16 reference communities per snapshot.
   - Output: `data/real/wp_T5_w4_g.txt` (edges) and `data/real/wp_T5_w4_g.snap.labels`
     ("node snapshot label").
4. **Number of clusters.** `data.num_clusters: auto` with `data.k_estimate_runs: 20`. K is the number
   of communities (with at least 3 nodes) of the best-modularity Louvain partition of the first
   snapshot over seeds 0–19. This gives K = 6, independent of the training seed.

Note: the reference labels are a modularity-based partition, not an external ground truth.

</details>

<details>
<summary><b>📁 Using your own data</b></summary>

<br>

- `data.name: snapshots` reads a directory of `<prefix>.tNN.edges` / `<prefix>.tNN.comm` files
  (the generator's format).
- `data.name: temporal` reads a `u v t` edge list and splits it into `data.temporal_num_snapshots`
  snapshots, optionally overlapping (`data.temporal_window`). Labels are given as "node label" or
  "node snapshot label" lines (`data.temporal_label_path`).

</details>

## 🚀 Quick start

```bash
# 1. environment and API key (see above)
conda activate dygrollm && cp .env.example .env

# 2. data
GEN=/path/to/generator bash scripts/build_datasets.sh ec3k
bash scripts/build_datasets.sh wikipedia

# 3. (optional) estimate the LLM cost without any API call
python main.py --config configs/ec3k.yaml --set train.num_runs=1 llm.dry_run=true

# 4. train, reason and evaluate
python main.py --config configs/ec3k.yaml                        # 5 seeds (train.num_runs)
python main.py --config configs/wikipedia.yaml --set train.num_runs=1 train.seed=0
```


## 📝 Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{li2026dygrollm,
  title     = {Node Role-Guided LLMs for Dynamic Graph Clustering},
  author    = {Li, Dongyuan and Zhang, Ying and Wu, Yaozu and Jiang, Renhe},
  booktitle = {Proceedings of the ACM Web Conference 2026 (WWW '26)},
  year      = {2026},
  doi       = {10.1145/3774904.3792704}
}
```

## 🙏 Acknowledgements

We thank the authors of the dynamic benchmark generator (Greene, Doyle and Cunningham) and the
providers of the real-world datasets (SNAP, SocioPatterns, Network Repository and MPI-SWS).

## 📄 License

The datasets and the synthetic-data generator are not part of this repository. They remain under
the terms of their original providers (see [Datasets](#-datasets)).
