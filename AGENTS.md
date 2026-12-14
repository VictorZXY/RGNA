# AGENTS.md

This file provides guidance to coding agents (Claude Code, Codex, Cursor, OpenCode, etc.) when working with code in this repository. It is the canonical agent-context doc; `CLAUDE.md` is a symlink to this file.

It has two purposes:

- Describe the project and the work it does.
- Define the constitution-level rules agents must follow when working here.

It holds only what applies to the whole project. Everything else has its own place:

| Document | Holds |
|---|---|
| `.claude/project_state.md` | the current state only: what exists, current results and findings, what is open |
| `.claude/experiments.md` | the playbook (objectives, datasets, baselines, search and evaluation protocol, compute rules, experiment queue) and, in § Results log, the dated record of runs, corrections and finished protocols |

---

## Read first

Before doing any task, read `.claude/project_state.md` for the current state and open items.

For model-optimization or experiment tasks, also read `.claude/experiments.md` — the tuning playbook and experiment queue.

---

## Project overview

- This repository contains research code for Rank-Gated Neighbourhood Aggregation (RGNA) on graph learning tasks.
- RGNA is the method studied here. It sorts graph inputs into a canonical order before model execution, then trains a learnable neighbourhood aggregation model implemented in code as `RGNA` and `RGNAConv`.
- The repository is centered on running experiments rather than packaging a reusable library. It compares RGNA against several baseline GNN families under the same general training pipeline.
- The project runs in a Conda environment; `README.md` § Installation describes the setup.
- Current results and findings are in `.claude/project_state.md`.

---

## Datasets

What each dataset is. Wiring, protocol and caveats are in `.claude/experiments.md` § Datasets.

- **Graph level** (nine): `ogbg-molhiv` and `ogbg-molpcba` (binary and 128-task classification), `ZINC` (regression), `MNISTSuperpixels` and `CIFAR10` (superpixel images, 10-class), `Peptides-func` and `Peptides-struct` (10-task classification and 11-target regression over the same graphs), `ogbg-code2` (method-name prediction over Python syntax trees), `ogbg-ppa` (37-class, no node features).
- **Node level** (transductive, full graph): `Questions` (binary), `ogbn-arxiv` (40-class), and `Cora` as a smoke test.
- **Expressiveness**: `EXP` / `CEXP` and `BREC`, built from 1-WL-indistinguishable graph pairs. Hyperparameters are protocol constants, and the models are RGNA, GIN and DGN.

The canonical order RGNA reads depends on the dataset: the feature sort where nodes have features, the AST depth-first order on `ogbg-code2`, and a nauty canonical labelling on `ogbg-ppa`, `EXP`, `CEXP` and `BREC`. `utils/resolver.py` raises on a configuration that would read an order the dataset does not provide.

---

## Model families

- RGNA model: `RGNA` in `models/rgna_net.py`, with `RGNAConv` in `models/rgna_conv.py`.
  - `RGNAConv` is a custom `MessagePassing` layer (`aggr=None`): each message is built from `[x_i, x_j, edge_attr]` through an MLP, modulated by a learned gate of the canonical-rank gap, summed per node, then run through a post-MLP. The gate is the identity at initialization unless `gate_init_std` is set.
  - `RGNA` wraps a node/edge encoder, a stack of `RGNAConv + BatchNorm + activation + dropout` layers (with optional per-layer residual connections, `residual`), a graph readout, and an MLP prediction head. It computes the per-node canonical rank that feeds the gate.
  - `rank_mode` sets where the rank comes from: `feature` (tie-aware rank over the feature-sorted nodes), `position` (node position, for datasets whose node order is canonical by construction), or `none` (no gate; ablations only).
  - `aggr_mode` (default `sum`) replaces the gated sum by a PyG sequence aggregator; it is used only by the gate ablation configs on the expressiveness benchmarks.
  - Readout modes: `add`, `max`, `mean`, `gru`, and `attention`. Every graph-level config and every expressiveness config uses `attention`, whose softmax normalization makes it permutation- and size-invariant, so the canonical rank reaches the output only through the gate. `gru` is the only readout that reads node order, and no config uses it.
- Baseline models in `models/`: `GCN`, `GIN`, `GINE`, `GraphSAGE`, `GAT`, `GATv2`, `PNA`, `EGC`, `DeeperGCN`, `GNN-VPA`, and `DGN`.
- All models share the same interface — `forward(x, edge_index, edge_attr, batch)` and `reset_parameters()` — so `utils/resolver.py` can build and swap any of them interchangeably. Two models take one extra optional keyword, which `train.py` passes only when the data carries it: `DGN` takes `eig_vec` (its precomputed directional field) and `RGNA` takes `nrank` (the canonical rank precomputed on the full graph at node level).
- `readout` (all modes above) and an optional per-layer `residual` flag are **shared** knobs supported by every model family, so they can be set identically for RGNA and all baselines. `residual` uses a learnable linear projection on the skip where a layer changes width (identity where it does not). `DeeperGCN` keeps its intrinsic `res+` residual and ignores the shared `residual` flag.

---

## Repo architecture

- `train.py`: main training entry point.
- `hyperparam_search.py`: Optuna search over RGNA's hyperparameters, for the nine graph-level datasets and for `Questions` and `ogbn-arxiv`. Search spaces and the node-level differences are in `.claude/experiments.md` § Search spaces.
- `models/`: RGNA model code (`rgna_conv.py`, `rgna_net.py`), the shared node-feature `Encoder` (`encoder.py`), and baseline GNN model wrappers.
- `data_utils/`: dataset-side code — `preprocess.py` (graph sorting/canonicalization, vertex-only and edge-coloured nauty, the node-level canonical rank, DGN eigenvector field, degree histogram), `transforms.py` (small transforms), `exp.py` (EXP/CEXP dataset), `brec.py` (BREC dataset + RPC evaluation core), `code2.py` (ogbg-code2 target-sequence utilities). Its `__init__.py` carries the torch>=2.6 `torch.load` compatibility shim.
- `utils/resolver.py`: loads datasets, applies preprocessing, and builds the requested model.
- `utils/evaluator.py` and `utils/logger.py`: evaluators and training logs.
- `utils/tee.py`: tees run output to a log file.
- `scripts/`: helpers and secondary entry points, run from the repo root — `broadcast.py` (write tuned shared knobs into all baseline configs), `run_jobs.sh` (run configs serially on one GPU), `pairwise_eval.py` (pairwise graph-distinguishing evaluation — the BREC RPC protocol; run as `python -m scripts.pairwise_eval`), `train_fold.py` (train a single CV fold, best-of-N seeds; run as `python -m scripts.train_fold`), `val_selected.py` (the validation-selected test next to `best_test`, computed offline from saved logger pickles or `.txt` logs; run as `python -m scripts.val_selected`).
- `configs/`: YAML experiment configs.
- `assets/`: the README's figures.
- `.claude/`: agent-facing project notes.
- `data/` (datasets) and `out/` (logs and checkpoints) are git-ignored.

Important architecture notes:

- Canonical sorting means each graph is put into a fixed, reproducible node order before model execution. The ordering rule is a design choice, not a tuned hyperparameter — the only requirement is that a consistent order is imposed.
- The current implementation (`data_utils/preprocess.py:sort_graph`) sorts nodes lexicographically by their feature columns, remaps and re-sorts `edge_index`/`edge_attr`, and records the permutation as `new2old` / `old2new`.
- The order is imposed once during dataset preparation from `utils/resolver.py`, on the data side rather than inside the model. Datasets without node features use a nauty labelling instead of the sort (`canonicalize_graphs`, or `canonicalize_graphs_edge_colored` where edges carry features).
- At node level the graph is not permuted: the rank is computed on the full graph and carried as a node attribute (`add_node_ranks`).

---

## Repo workflow

- Choose a YAML config from `configs/`.
- Run `train.py` with `--config <path>`.
- `utils/resolver.py` loads the dataset, applies preprocessing, and builds the requested model.
- Training repeats for `train_args['runs']` independent runs; each run resets parameters and trains for `epochs`.
- `utils/logger.py` tracks per-run best train/val/test metrics and prints a mean ± std summary at the end.
- If configured, a checkpoint (`<experiment_name>.pt`) and a pickled logger (`<experiment_name>_logger.pickle`) are written to `checkpoint_dir` / `log_dir`.

---

## Configuration

- Experiments are configured through YAML files in `configs/`.
- YAML float literals: PyYAML (YAML 1.1) parses `1e-1`, `1e1`, and `1.0e1` as **strings** — write
  floats with a dot mantissa and a signed exponent (`1.0e-3`) or as plain decimals (`0.1`).
  **That rule governs the file parse, and it is not sufficient on its own.** `train.py` reads
  `train_args` as a single mapping, so configargparse re-serializes what the file parsed and
  `type=yaml.safe_load` parses it a second time — and that pass sees `repr(value)`. A float whose
  repr has no dot fails there however it was written, because `1.0e-6` and `0.000001` are the same
  float with the same repr (`1e-06`). So **avoid exact powers of ten in `optimizer_kwargs`**; the
  failure surfaces only when training starts, as `Adam` receiving a string weight decay. Searched
  values are never round, and `scripts/broadcast.py::_fmt` restores the dot for hand-passed ones,
  but a hand-authored config can still reintroduce it.
- Top-level fields: `experiment_name`, `model`, `model_args`, `dataset`, `data_args`, `train_args`, `checkpoint_dir`, `log_dir`, plus `cuda` and `seed`.
- `train_args` holds the training-loop settings: `runs`, `epochs`, `eval_interval`, `loss_fn`, `optimizer` (+ `optimizer_kwargs`), `scheduler` (+ `scheduler_kwargs`), and `evaluator` (+ `evaluator_kwargs`).

---

## Naming conventions

- Prefer following the existing repository naming in code, configs, and discussions of concrete modules.

---

## Code style

- New code must match the style of the existing code as closely as possible — structure, naming, formatting, and idioms.
- Follow the patterns already used in the surrounding module rather than introducing new conventions.
- Keep diffs minimal: do not restructure existing code or add abstraction the task does not need.

---

## Documentation policy

- Use plain, factual language.
- Keep documents concise and structured.
- Do not invent features not present in the repository.
- Prefer explicit explanations over abstract descriptions.

---

## Task workflow

For each task:

1. Understand the task and relevant modules.
2. Provide a short plan.
3. Implement with minimal changes.
4. Keep consistency with existing style.
5. Validate if applicable.

---

## Handling ambiguity

If something is ambiguous:

1. Make the smallest reasonable assumption consistent with the current repo and docs.
2. Explicitly state the assumption.
3. If the assumption could affect architecture or interfaces, ask for confirmation before proceeding.

Prefer asking for clarification over making large or irreversible decisions.

---

## Task scoping

When project docs mention multiple current or future tasks, follow the task explicitly requested in the current user prompt.

Do not proactively continue to later roadmap items unless explicitly asked.

---

## Autonomous optimization

When asked to optimize RGNA, `.claude/experiments.md` is the source of truth for objectives, search spaces, the experiment queue, and results. Follow it, and:

- Stay within the compute budget and stop-and-report conditions defined there.
- Do not change off-limits parts (the canonical sort, model architecture contracts, dataset splits/preprocessing). Tune through configs and search spaces, not by editing model internals, unless explicitly asked.
- Log every run in the results log and keep the best-so-far in sync.
- Work the queue in order; do not add new directions beyond it without asking.
- Report results and stop when a target is reached, the budget is exhausted, or progress stalls per the stop conditions.

---

## Documentation updates

After completing a task, update `.claude/project_state.md` and any other affected docs so they stay consistent with the current implementation and task status.

Put each fact in the document that owns it (table at the top of this file):

- Outside § Results log, docs describe the current state only. Replace an outdated statement instead of adding "changed from X to Y on <date>".
- Superseded numbers, corrections and the protocols of finished experiments go to `.claude/experiments.md` § Results log, with their dates.
- `AGENTS.md` gets only rules and descriptions that apply to the whole project, not notes about one dataset or one experiment.

Keep documentation updates scoped:

- update only the docs affected by the completed task
- do not rewrite unrelated sections
- keep project docs concise and current

---

## Code explanation requirement

All non-trivial code changes must be accompanied by concise explanations.

Explain:

- what the code does
- why this design is used
- how it fits into the overall system in this repository
- how it interacts with other components in the repository, and with other repositories when that is actually relevant

Focus on system role and design rationale rather than line-by-line narration.

Avoid:

- pedantic walkthroughs
- restating obvious syntax
- overly long explanations without architectural insight

---

## Output format

When completing a task, include:

- assumptions
- changes made
- affected modules
- concise code explanation
- risks / follow-ups

Be concise and technical.
