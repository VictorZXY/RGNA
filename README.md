<h1 align="center">Learnable Rank-Gated Neighbourhood Aggregation for<br>Expressive and Flexible Graph Neural Networks</h1>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white" alt="Python 3.10">
  <img src="https://img.shields.io/badge/PyTorch-2.11-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch 2.11">
  <img src="https://img.shields.io/badge/PyG-2.7-3C2179?logo=pyg&logoColor=white" alt="PyG 2.7">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-GPL--3.0-blue" alt="GPL-3.0 License"></a>
</p>

<!-- Camera-ready: add the author list and the paper link here. -->

This is the official PyTorch implementation of **Rank-Gated Neighbourhood Aggregation (RGNA)**, a learnable aggregation for graph neural networks that goes beyond the 1-WL test at the linear cost of message passing.

## Overview

<p align="center">
  <img src="assets/rgna_method.png" width="90%" alt="One RGNA layer. Each edge carries the signed rank gap between its endpoints, the gate network turns the gap into one weight per channel, and the gated messages are summed over the neighbours.">
</p>

<p align="center">
  <img src="assets/brec_vs_complexity.png" width="90%" alt="Pairs distinguished on BREC against per-layer time complexity. RGNA distinguishes 321 of 400 pairs at linear cost.">
</p>

RGNA sorts the nodes of each graph into a canonical order once, during preprocessing. Every message is then weighted by a learnable gate that reads the gap between the canonical ranks of its sending and receiving nodes, and the gated messages are summed.

- **Expressive.** When the canonical order individualizes the nodes, RGNA is strictly more expressive than the 1-WL test, and even a single layer is not bounded by the 3-WL test.
- **Flexible.** The gate can amplify, attenuate or invert every channel of every message. Training starts from sum aggregation and learns where to depart from it. On ZINC, the gate alone lowers the test error by 19%.
- **Invariant and efficient.** RGNA is exactly permutation-invariant for every parameter setting, and each layer keeps the $O(|\mathcal{E}|)$ cost of message passing.

## Installation

```bash
git clone https://github.com/VictorZXY/RGNA.git
cd RGNA

conda create -n rgna python=3.10
conda activate rgna
pip install torch==2.11.0 torchvision==0.26.0 torch_geometric==2.7.0
pip install -r requirements.txt -f https://data.pyg.org/whl/torch-2.11.0+cu130.html
```

The last line fetches PyG extension wheels built for CUDA 13.0. For other platforms, replace the URL with the matching one from the [PyG installation guide](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html).

## Data

| Datasets | Source | Canonical order read by RGNA |
|---|---|---|
| MolHIV, MolPCBA, arXiv | OGB | node features |
| ZINC, MNIST, CIFAR10, Peptides-func, Peptides-struct, Questions | PyG | node features |
| PPA | OGB | [nauty](https://pallini.di.uniroma1.it/) canonical labelling |
| Code2 | OGB | depth-first order of the syntax tree |
| EXP, CEXP, BREC | manual download (below) | nauty canonical labelling |

All datasets except EXP, CEXP and BREC are downloaded to `data/` on first use. For these three, run the following commands from the repository root:

```bash
# EXP and CEXP
curl -L --create-dirs -o data/exp/raw/GRAPHSAT.pkl \
  https://raw.githubusercontent.com/ralphabb/GNN-RNI/main/Data/EXP/raw/GRAPHSAT.pkl
curl -L --create-dirs -o data/cexp/raw/GRAPHSAT.pkl \
  https://raw.githubusercontent.com/ralphabb/GNN-RNI/main/Data/CEXP/raw/GRAPHSAT.pkl

# BREC
mkdir -p data/brec/raw
curl -LO https://github.com/GraphPKU/BREC/raw/Release/BREC_data_all.zip
unzip BREC_data_all.zip brec_v3.npy -d data/brec/raw && rm BREC_data_all.zip
```

## Running RGNA

### Hyperparameter search

```bash
python hyperparam_search.py --dataset ZINC --device cuda:0
```

The search prints the best hyperparameters at the end. Pass them to `scripts/broadcast.py` to write them into the configs of all models on a graph-level dataset. Run either script with `--help` for its options.

### Configuration

Every experiment is defined by a YAML file in `configs/`. The following options override it on the command line:

| Option | Meaning |
|---|---|
| `--cuda` | GPU index; `-1` runs on the CPU. The configs contain preset indices, so set this on your machine. |
| `--mem_fraction` | Maximum share of the GPU memory the process may use, 0.30 by default. Raise it (up to `1.0`) if a run goes out of memory. |
| `--seed` | Random seed. |
| `--experiment_name` | Name of the log and checkpoint files. |

Logs are written to `out/logs/` and checkpoints to `out/checkpoints/`. A training log ends with a summary over all runs, where the `Best test` line gives the mean and standard deviation of the best test value over epochs.

### Expressiveness benchmarks

**BREC.** This runs the 10 default seeds of the benchmark (change them with `--seeds`) and prints the number of pairs distinguished under each seed. For a quick check, `--pair_limit 3` evaluates only three pairs from each graph family.

```bash
python -m scripts.pairwise_eval --config configs/<model>_brec.yaml --cuda 0
```

**EXP and CEXP.** This runs 10-fold cross-validation, with one run per fold:

```bash
python train.py --config configs/<model>_exp.yaml --cuda 0
python train.py --config configs/<model>_cexp.yaml --cuda 0
```

To train a single fold from several seeds and keep the one with the highest validation accuracy:

```bash
python -m scripts.train_fold --config configs/<model>_exp.yaml --cuda 0 --fold 1 --seeds 42 43 44
```

`<model>` is `rgna`, `gin` or `dgn`.

### Real-world graph prediction

```bash
python train.py --config configs/<model>_<dataset>.yaml --cuda 0
```

| `<dataset>` | Dataset | Metric | Default runs |
|---|---|---|---|
| `hiv` | MolHIV | ROC-AUC ↑ | 10 |
| `molpcba` | MolPCBA | AP ↑ | 3 |
| `zinc` | ZINC | MAE ↓ | 3 |
| `mnist` | MNIST | accuracy ↑ | 3 |
| `cifar10` | CIFAR10 | accuracy ↑ | 3 |
| `pepfunc` | Peptides-func | AP ↑ | 3 |
| `pepstruct` | Peptides-struct | MAE ↓ | 3 |
| `ppa` | PPA | accuracy ↑ | 3 |
| `code2` | Code2 | F1 ↑ | 3 |

The default number of runs is the value of `runs` under `train_args` in each YAML file. Edit it there to change the number of runs.

`<model>` is one of `rgna`, `gcn`, `gin`, `sage`, `vpa`, `pna`, `egc`, `dgn`, `gat`, `gatv2`, `deepergcn_softmax` and `deepergcn_powermean`. On datasets with edge features (`hiv`, `molpcba`, `zinc`, `pepfunc`, `pepstruct` and `ppa`), use `gine` instead of `gin`.

### Rank gate ablation

The ablation configs are named `configs/rgna_<dataset>_<variant>.yaml` and run with the same commands as above:

| `<dataset>` | `<variant>` |
|---|---|
| `brec`, `exp`, `cexp` | `ungated`, `mlpaggr`, `gruaggr`, `lstmaggr` |
| `zinc`, `questions`, `arxiv` | `gated`, `ungated` |

`ungated` removes the gate. `mlpaggr`, `gruaggr` and `lstmaggr` replace the gated sum by an MLP, GRU or LSTM aggregator that reads the neighbours in the same canonical order. `questions` and `arxiv` are node-level datasets.

## Using RGNA in Your Own Model

`RGNAConv` is a PyG `MessagePassing` layer that takes the rank of each node as an additional input. The example below separates a 6-cycle from two triangles, which 1-WL cannot distinguish, with a single randomly initialised layer:

```python
import torch
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected

from data_utils import canonicalize_graph
from models import RGNAConv

conv = RGNAConv(in_channels=1, out_channels=16, gate_init_std=0.1)


def embed(edge_index, num_nodes=6, gate=True):
    graph = Data(x=torch.ones(num_nodes, 1), edge_index=to_undirected(edge_index))
    graph = canonicalize_graph(graph)  # nauty canonical order
    rank = torch.arange(num_nodes).view(-1, 1) / num_nodes
    h = conv(graph.x, graph.edge_index, nrank=rank if gate else None)
    return h.sum(dim=0)  # sum readout


hexagon = torch.tensor([[0, 1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 0]])
triangles = torch.tensor([[0, 1, 2, 3, 4, 5], [1, 2, 0, 4, 5, 3]])

print(torch.allclose(embed(hexagon), embed(triangles)))                          # False: separated
print(torch.allclose(embed(hexagon, gate=False), embed(triangles, gate=False)))  # True: 1-WL cannot
print(torch.allclose(embed(hexagon), embed(torch.randperm(6)[hexagon])))         # True: invariant
```

To train the full `RGNA` model on your own PyG dataset, order its graphs with a function from `data_utils` and set the matching `rank_mode`. The model then computes the ranks itself.

| Your graphs | Ordering | `rank_mode` |
|---|---|---|
| have informative node features | `sort_graphs(dataset)` | `feature` |
| have no or few distinct node features | `canonicalize_graphs(dataset)` | `position` |
| as above, with edge features | `canonicalize_graphs_edge_colored(dataset)` | `position` |
| already come in a canonical order, such as syntax trees | none | `position` |

By default, the gate starts at exactly one, so that training begins from sum aggregation. A small positive `gate_init_std` starts it slightly off one, which helps when training is short; `configs/rgna_brec.yaml` uses `0.1`.

<!-- Camera-ready: add a Citation section with the BibTeX entry here. -->

## Acknowledgements

This repository is built on [PyTorch Geometric](https://github.com/pyg-team/pytorch_geometric). We thank the authors of [OGB](https://github.com/snap-stanford/ogb), [EXP and CEXP](https://github.com/ralphabb/GNN-RNI), and [BREC](https://github.com/GraphPKU/BREC) for making their datasets and evaluation code publicly available.

## License

<!-- Camera-ready: add the copyright line here. -->

This project is released under the [GNU General Public License v3.0](LICENSE). The EXP and CEXP loader and cross-validation split are adapted from [GNN-RNI](https://github.com/ralphabb/GNN-RNI) (GPL-3.0), the BREC evaluation is ported from [BREC](https://github.com/GraphPKU/BREC) (MIT), and the logger is adapted from [OGB](https://github.com/snap-stanford/ogb) (MIT).
