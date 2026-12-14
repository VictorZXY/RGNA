# Experiments & Tuning Playbook

The datasets, baselines, search spaces and protocols of this repository. The standing rules for
autonomous work are in `AGENTS.md` (§ Autonomous optimization).

§ Objective, § Experiment queue and § Results log ship as templates: replace each comment with your own
content. Every other section describes the protocol as the code and the configs implement it.

Do not invent targets or experiments that are not listed here. When a new dataset is implemented,
confirm its metric and evaluator against the OGB / PyG docs (§ References).

---

## Objective

<!-- What your experiments are meant to establish, and the criterion that decides it: for example, the
model and the dataset to improve, the metric, and the margin that counts as an improvement. -->

When you compare two means, use the standard error (`SEM = std / sqrt(runs)`) rather than the standard
deviation: the standard deviation measures the spread between runs, the standard error the uncertainty of
the mean. Apply the same selection rule (mean, best of N, and so on) to every model.

---

## Datasets

### 1. Graph-level prediction

Each dataset has twelve configs: RGNA and eleven baselines (§ Baselines).

| Dataset | `<suffix>` | Task | Metric | Dir | Evaluator | Canonical order | Edge features |
|---|---|---|---|---|---|---|---|
| `ogbg-molhiv` | `hiv` | binary classification | ROC-AUC | max | `OGBGraphPropPredEvaluator` | feature sort | yes |
| `ogbg-molpcba` | `molpcba` | multi-task binary (128) | AP | max | `OGBGraphPropPredEvaluator` | feature sort | yes |
| `ZINC` | `zinc` | graph regression | MAE | min | `ZINCEvaluator` | feature sort | yes |
| `MNISTSuperpixels` | `mnist` | 10-way classification | accuracy | max | `MNISTEvaluator` | feature sort | no |
| `CIFAR10` (superpixels) | `cifar10` | 10-way classification | accuracy | max | `MNISTEvaluator` | feature sort | no |
| `Peptides-func` | `pepfunc` | 10-task multi-label | AP | max | `APEvaluator` | feature sort | yes |
| `Peptides-struct` | `pepstruct` | 11-target regression | MAE | min | `MultiTargetMAEEvaluator` | feature sort | yes |
| `ogbg-code2` | `code2` | AST subtoken prediction | F1 | max | `Code2Evaluator` (OGB F1) | AST depth-first order | no |
| `ogbg-ppa` | `ppa` | 37-way classification | accuracy | max | `AccuracyEvaluator` | nauty labelling | yes |

- **`ZINC`**: the search uses `subset=True` (~10k graphs), final training the full set. The option
  `data_args: nauty_canonical: true` replaces the feature sort by the edge-coloured nauty labelling; it
  is off by default.
- **`MNISTSuperpixels`: the validation split is the test split.** The dataset ships no separate
  validation set, so `utils/resolver.py` assigns `val_dataset = test_dataset`. This is the same for every
  model, but MNIST has no held-out selection signal.
- **`CIFAR10`** (`GNNBenchmarkDataset`) runs on the MNIST pipeline, but it ships a real validation split,
  and its 8-NN graphs are **directed**. The edges are left directed, as in benchmarking-gnns, which rules
  out the Laplacian field of DGN (§ Baselines). Every model sees the three RGB channels and the adjacency;
  the superpixel coordinates `pos` reach only DGN, as its directional field.
- **`Peptides-func` and `Peptides-struct`** (`LRGBDataset`) hold the same graphs with different targets and
  share one resolver branch.
  - The features are OGB's atom and bond vocabulary, so the encoders are `AtomEncoder` / `BondEncoder`.
  - `APEvaluator` replicates OGB's `eval_ap`: per-task AP over the labelled rows, unweighted mean over the
    tasks that have both classes.
  - `MultiTargetMAEEvaluator` averages over all target entries. `ZINCEvaluator` divides by the number of
    graphs, so on 11 targets it would return 11 times the MAE. The metric name must stay `'mae'`, because
    `utils/logger.py` derives the direction from the name.
  - The targets of `-struct` arrive already standardized by LRGB over the whole dataset.
- **`ogbg-code2`**: the feature sort is skipped because the AST depth-first order is already canonical;
  RGNA reads it through `rank_mode: position`. The dataset has its own node encoder and sequence head
  (`models/code2.py`), a vocabulary built from the train split, and a guarded branch in `train.py` and
  `hyperparam_search.py`.
- **`ogbg-ppa`** has no node features and 7-dim continuous edge attributes.
  - The order is the **edge-coloured** nauty labelling (`canonicalize_graphs_edge_colored`): each edge
    becomes a subdivision vertex coloured by its attribute row. A vertex-only labelling would leave nodes
    that differ only in their edge attributes in an order that depends on the input numbering.
  - RGNA must use `rank_mode: position`, and the resolver rejects anything else: a feature rank over a
    constant feature ties every node, so the gate would be a silent no-op.
  - The first run computes the labelling, which takes long, and caches it in `processed/`. Build the cache
    from one process before launching several.
  - The processed store is tens of GB and every process loads it, so host memory limits how many runs fit
    on one machine. On a 48 GB card, raise `--mem_fraction` above its default for this dataset.

**Adding a graph-level dataset.** The rank gate helps only where the canonical rank carries information
that the message MLP does not already receive. The feature sort makes the **last** feature column its
primary key, so it suits low-dimensional, semantically meaningful node features. With a high-dimensional
continuous embedding, the order degenerates into the percentile of one coordinate. Where node features are
absent or nearly constant, use a nauty labelling with `rank_mode: position`.

### 2. Node-level prediction

Transductive and full-graph: the loss and the metrics are restricted by the split masks, the model
predicts one row per node (`readout=None`, set by the resolver), and the canonical rank is computed once on
the whole graph.

| Dataset | Task | Metric | Dir | Evaluator | Configs |
|---|---|---|---|---|---|
| `Questions` (`HeterophilousGraphDataset`) | binary node classification | ROC-AUC | max | `ROCAUCEvaluator` | gate ablation |
| `ogbn-arxiv` | 40-class node classification | accuracy | max | `OGBNodeEvaluator` | gate ablation |
| `Cora` (`Planetoid`) | 7-class node classification | accuracy | max | `AccuracyEvaluator` | RGNA, as a smoke test |

- **`Questions`** ships 10 official split masks, which map to `runs`: run `k` uses split `k`.
- **`ogbn-arxiv`** is symmetrized by `T.ToUndirected()` for every model. OGB's time split arrives as index
  tensors, which `_idx_to_masks` converts to boolean masks and checks to be a partition.
- **`Cora`** only checks that the node-level path runs. Its hyperparameters are not tuned.

Rules of the node path:

1. The canonical rank is computed on the full graph and carried as a node attribute. The graph is not
   permuted: the rank is permutation-equivariant, so the rank gaps do not depend on the node numbering.
2. Whether a dataset is sampled is decided per dataset and shared by every model.
3. `train.py` applies the split mask before the missing-label filter, which is not a split selector.

### 3. Synthetic expressiveness

| Dataset | Task | Metric | Entry point | Notes |
|---|---|---|---|---|
| `EXP` / `CEXP` | classify 1-WL-equivalent pairs | accuracy | `train.py`, `scripts/train_fold.py` | from GNN-RNI; 600 pairs each, binary node-type feature, edge-less; contiguous 10-fold CV, folds map to `runs` |
| `BREC` | distinguish the two graphs of a pair | pairs distinguished (of 400) | `scripts/pairwise_eval.py` | RPC protocol in `data_utils/brec.py`; featureless graphs; 10 seeds |

- **Canonical order.** The graphs are featureless or nearly so, so the order is a nauty canonical
  labelling, read by RGNA through `rank_mode: position`. Isomorphic graphs get the identical labelled form,
  so invariance is exact.
- **Models**: RGNA, GIN and DGN. The other baselines are bounded by 1-WL, like GIN.
- **DGN uses each benchmark's own node order** (`data_args: canonical: false`), because the canonical
  labelling is part of RGNA's method and not of DGN's. On EXP and CEXP the resolver rejects
  `canonical: false` for RGNA and for any config that reads node order.
- **No hyperparameter search.** The hyperparameters are protocol constants, shared by the three models:
  8 layers of width 64 with batch normalization, residual connections and attention readout. EXP and CEXP
  train for 500 epochs with Adam at a constant learning rate of 1e-3 and batch size 20. BREC uses the
  constants of its reference code (at most 20 epochs per pair, learning rate 1e-4, batch size 16, 16-dim
  embeddings, T² threshold 72.34).
- **`gate_init_std: 0.1` on BREC** is internal to RGNA, like `rank_mode`; no baseline has a gate.
- **BREC statistics.** Canonicalization maps the relabelled copies of a graph onto one labelled graph, so
  the within-class covariance of a deterministic model is close to zero and the plain Hotelling T² is
  numerically meaningless. `s_epsilon` (on by default) adds `εI` to it, an alternative the BREC authors left
  in their own code.
- **BREC output** goes to `out/logs/<name>_results.json`, per seed and per category, with the reliability
  failures.

---

## Baselines

| Model | Notes |
|---|---|
| `GCN`, `GIN`, `GINE`, `GraphSAGE`, `GAT`, `GATv2`, `PNA`, `EGC`, `DeeperGCN` | wrappers in `models/`. `DeeperGCN` has two configs per dataset, softmax and power-mean aggregation |
| `GNN-VPA` | `models/vpa.py`: a GIN/GINE backbone with PyG's `VariancePreservingAggregation`. Its configs are created by `scripts/broadcast.py` |
| `DGN` | `models/dgn.py`: a PNA-shaped layer with the directional aggregators `dirK-av` and `dirK-dx`, ported from the official DGL implementation |

- **GIN xor GINE per dataset.** Datasets with edge features use `GINE`, edge-less ones use `GIN`. Never
  fabricate `edge_attr` to reach the edge-aware variant. Each dataset ships only one of the two configs, and
  `scripts/broadcast.py` picks the matching template for `GNN-VPA` through its `HAS_EDGE` map.
- **DGN's aggregators** are `mean` plus directional ones. The minimum, maximum and standard deviation are left
  to `PNA`, so that the two baselines measure different things. The sets are `[mean, dir1-dx]` on `ZINC` and
  `ogbg-code2`, `[mean, dir1-dx, dir2-dx]` on `CIFAR10`, and `[mean, dir1-dx, dir1-av]` elsewhere.
- **DGN's directional field** is attached to the data as `eig_vec` only for DGN, after the canonical order
  (which permutes the nodes) and before the split slices.
  - The default is the low-frequency eigenvectors of the Laplacian, taken per connected component and
    cached as a sidecar file in `processed/`, keyed by a digest of the connectivity.
  - `CIFAR10` uses the superpixel coordinates, as the DGN paper does.
  - `ogbg-code2` uses the AST depth, whose gradient along an edge is the parent/child orientation.
- **The baselines have no node-level configs.** To add one, start from the RGNA config of the dataset and keep the
  shared knobs (§ Tuning methodology). DGN cannot run there: `add_eig_vec` builds a dense `N × N` Laplacian,
  which does not scale to a single large graph. This is a limit of this implementation, not of DGN.

---

## Tuning methodology

The comparison is fair through **shared hyperparameters**:

1. **Tune RGNA only**, with `hyperparam_search.py` on each dataset.
2. **Reuse the tuned config for every baseline on that dataset**, verbatim for the shared knobs:
   `num_layers`, `hidden_channels`, `dropout`, `lr`, `weight_decay`, `batch_size`, `readout`, `residual`,
   epochs, optimizer and scheduler. `scripts/broadcast.py` writes them. Settings that exist only inside one
   model keep that model's defaults.
3. **Never tune a baseline separately, and never modify one**, unless the task asks for it.

`readout` and `residual` are shared knobs: every model supports them, so changing them for RGNA means
changing them everywhere. `DeeperGCN` keeps its own `res+` residual.

When you read a search, look at the index of the best trial as well as its value. The first ten trials of
every search are random draws from the seeded sampler, so an optimum among them means that the model-guided
trials did not improve on a random point.

---

## Search spaces

The search space is the same on all graph-level datasets, and the same on both node-level datasets
(`hyperparam_search.py::objective`):

| Hyperparameter | Graph level | Node level |
|---|---|---|
| `hidden_channels` | {128, 256, 512, 1024} | {32, 64, 128, 256} |
| `num_layers` | [2, 8] | [2, 8] |
| `dropout` | [0.1, 0.7] | [0.1, 0.7] |
| `lr` (log) | [1e-5, 1e-2] | [1e-4, 5e-2] |
| `weight_decay` (log) | [1e-6, 1e-3] | [1e-6, 1e-3] |
| epochs per trial | at most 50 | the full budget (1000 on `Questions`, 2000 on `ogbn-arxiv`) |
| LR schedule | `ReduceLROnPlateau` | none |
| early stopping | `patience=20`, `min_delta=1e-3` | off |
| trial score | median of the last 5 validation values | best rolling median (window 5) |

The default is 100 trials with a seeded TPE sampler and a median pruner.

- **Why node level differs.** One epoch is one optimizer step there, so every quantity counted in epochs
  (cap, patience, schedule) means something else than at graph level.
- **`batch_size` is not searched**, because it entangles with `lr`. It is fixed per dataset and shared by
  every model:

  | Dataset | batch_size |
  |---|---|
  | `ogbg-molhiv`, `MNISTSuperpixels`, `CIFAR10` | 256 |
  | `ogbg-molpcba` | 512 |
  | `ZINC` | 128 in the search (subset), 512 in the final runs |
  | `Peptides-func`, `Peptides-struct` | 64 |
  | `ogbg-code2`, `ogbg-ppa` | 128 |

- **Infeasible trials are pruned before training.** On `ogbg-ppa` and the node-level datasets, a config whose
  predicted peak memory exceeds `mem_fraction` of the card is pruned, and the search prints the admissible
  set first. On `ogbn-arxiv`, a width below the 40 classes is pruned as well. Set
  `GRAPH_RANKING_BUDGET_GIB` in `hyperparam_search.py` to the memory budget of the card that runs the
  ranking.
- **Gradient clipping.** Every training loop clips gradients to `max_norm=1.0`. Some baselines still diverge
  at deep configs. A shared config under which a model diverges is not a valid basis for a comparison.

---

## Evaluation protocol

- **Search:** one run per trial, scored on validation (§ Search spaces).
- **Final runs:** `train.py` runs `train_args['runs']` independent runs and prints the mean and standard
  deviation over them. Every model on a dataset uses the same number of runs and epochs.

  | Dataset | runs | epochs |
  |---|---|---|
  | `ogbg-molhiv` | 10 | 150 |
  | other graph-level datasets | 3 | 150 |
  | `Questions` | 10 (one per official split) | 1000 |
  | `ogbn-arxiv` | 10 | 2000 |
  | `EXP` / `CEXP` | 10 (one per fold) | 500 |

- **The reported metric is `best_test`**: per run, the best test value over epochs, then mean ± std over
  runs (`utils/logger.py`). It is applied identically to every model. `scripts/val_selected.py` computes the
  test value at the best-validation epoch from the saved logs, without retraining. State which of the two a
  number is whenever you report it.
- **Node level trains at a constant learning rate.** An epoch-counted scheduler such as
  `ReduceLROnPlateau(patience=10)` would fire after ten optimizer steps. The `Questions` and
  `ogbn-arxiv` configs omit the `scheduler` key; they must not set it to null, which configargparse delivers
  as the string `'None'`.
- **EXP and CEXP.** Each run trains on its own fold. When a fold is trained from several seeds
  (`scripts/train_fold.py`), keep the seed with the highest validation accuracy, and apply the same rule to
  every model.
- **BREC.** The benchmark's convention is the best total over its 10 seeds. Report the mean and standard
  deviation next to it.
- **A checkpoint is not the reported model.** `train.py` saves once, after the last run, so the file holds the
  final epoch of the last run.

### Ranking on a dataset

1. Search RGNA's hyperparameters (§ Search spaces).
2. Write them into every config of the dataset with `scripts/broadcast.py`.
3. Run every config with `train.py`, or a list of them with `scripts/run_jobs.sh`.
4. Compare the `Best test` means by the criterion in § Objective, and record them in § Results log.

### Rank gate ablation

Every arm is RGNA with one component changed, at the hyperparameters of the full model.

| Arm | Config change | Datasets |
|---|---|---|
| gated | none | all below |
| ungated | `rank_mode: none`: the gate module is built but never engaged, so each layer is a plain sum | `zinc`, `questions`, `arxiv`, `exp`, `cexp`, `brec` |
| `mlpaggr`, `gruaggr`, `lstmaggr` | `rank_mode: none` and `aggr_mode`: a PyG sequence aggregator reads the messages in canonical order | `exp`, `cexp`, `brec` |
| `gruaggr_packed`, `lstmaggr_packed` | the same without zero padding | `exp`, `cexp`, `brec` |

- The gated and ungated arms have the same initial weights under the same seed, and the gate starts at one,
  so on every dataset except BREC they compute the same function at initialization.
- Pair the arms by seed (or by split on `Questions`) and report the paired difference. On `ZINC` the configs
  have `runs: 1`; launch one process per seed as
  `--seed <s> --experiment_name rgna_zinc_<arm>_s<s>`.
- `max_num_elements` must be at least the maximum in-degree of the dataset. `RGNAConv` raises if it is not.

---

## Compute & parallelism

<!-- Your machines: the number of GPUs, their memory, and who else uses them. -->

- Each run is one process on one GPU, set by the config's `cuda` field or by `--cuda` (`-1` = CPU). Run
  several configs at once by launching several processes.
- `scripts/broadcast.py --gpus 0,1,2,3` spreads the configs of a dataset over the given GPUs.
  `scripts/run_jobs.sh <gpu> <config> ...` runs a list of configs serially on one GPU.

### GPU policy

- Check `nvidia-smi` before launching, and prefer idle GPUs.
- Never cause an out-of-memory error for another process on a shared card.
- `--mem_fraction` is a hard cap on the process's own share of the card, not a reservation. The default is
  0.30 in `train.py` and in a graph-level search, and 0.85 in a node-level search. `MEM_FRACTION` sets it for
  `scripts/run_jobs.sh`.
- Do not cap a search that owns its card: a large config that exceeds the cap fails and drops out of the
  search, which biases it towards small models.

---

## Guardrails

Concrete limits for `AGENTS.md` § Autonomous optimization.

- **Compute budget:** <!-- trials per dataset, wall-clock ceiling per search, and GPU-hours. -->
- **Always off-limits:** the canonical order (`data_utils/preprocess.py`), the shared model interface
  (`forward(x, edge_index, edge_attr, batch)` and `reset_parameters()`), dataset splits and preprocessing,
  and the baseline models.
- **Stop and report** when any of these holds:
  1. the target in § Objective is reached;
  2. the best value of a search has not improved for 15–20 trials;
  3. the trial or wall-clock budget is used up;
  4. a run fails: out of memory, NaN or divergence.

---

## Experiment queue

<!-- Open runs only, one checkbox per item. When an item is finished, record it in § Results log and remove
it here. -->

- [ ]

---

## Results log

<!-- One row per finished run or group of runs. A row states what held on its date; the current figures are in
`.claude/project_state.md` § Results. -->

| Date | Dataset | Model | Config summary | Metric (val / test) | Comparison | Notes |
|---|---|---|---|---|---|---|
| | | | | | | |

<!-- Protocol changes and the protocols of finished experiments follow the table, with their dates. -->

---

## References

- OGB: https://ogb.stanford.edu
- PyTorch Geometric: https://pytorch-geometric.readthedocs.io/en/stable/
- EXP / CEXP (GNN-RNI): https://arxiv.org/pdf/2010.01179 · https://github.com/ralphabb/GNN-RNI
- BREC: https://arxiv.org/pdf/2304.07702 · https://github.com/GraphPKU/BREC
- GNN-VPA: https://arxiv.org/abs/2403.04747 · https://github.com/ml-jku/GNN-VPA
