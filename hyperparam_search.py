import argparse
import json
import logging
import os
import sys
from collections import Counter
from statistics import median

import optuna
import torch
from torch import nn

from train import _nrank_kwargs, _split_mask
from utils import evaluator_resolver, loss_resolver, model_and_data_resolver, tee_to_file
from utils.evaluator import Code2Evaluator
from utils.resolver import NODE_DATASETS

# Epochs a node-level search trial runs: the dataset's FULL final budget, i.e. no search cap.
# Full-graph transductive training runs ONE optimizer step per epoch where a graph-level epoch runs
# hundreds, so the graph-level cap of 50 would score a node trial after 50 steps, and any cap
# under-rates the configs whose best epoch lies past it. Per-dataset because the budgets differ
# (§ Evaluation protocol).
NODE_SEARCH_EPOCHS = {'Questions': 1000, 'ogbn-arxiv': 2000}

# Width of the rolling median a node trial is scored by (see the end of `train_RGNA`). Five matches
# the graph-level rule's window; a wider one blurs a peak the validation curve only holds briefly.
NODE_SCORE_WINDOW = 5

# Predicted full-graph peak RESERVED memory, which is what `mem_fraction` actually caps: affine in
# depth (the encoders and the features are a fixed cost) and linear in width. The cost is dominated
# by RGNAConv's per-EDGE activations rather than by its parameters, so the constants, in GiB at
# width 128 on ogbn-arxiv, are scaled to each dataset's own edge_index width.
NODE_MEM_GIB_FIXED = 3.42
NODE_MEM_GIB_PER_LAYER = 4.97
# Allocator overhead: `mem_fraction` caps RESERVED memory, which sits above allocated. The gap comes
# from allocator fragmentation and does not grow with the model, so it is carried as a conservative
# ADDITIVE headroom rather than as a multiplicative margin.
NODE_MEM_GIB_OVERHEAD = 2.7
NODE_EDGE_ENTRIES = {'Cora': 10_556, 'Questions': 307_080, 'ogbn-arxiv': 2_315_598}

# Depth is searched over [2, MAX_LAYERS] on every dataset, at both levels.
MAX_LAYERS = 8

# Node-level width choices, shared by every node dataset. At module scope, with MAX_LAYERS, because
# `objective` samples from them and `main` enumerates them to report which points are admissible, and
# the two must not drift apart.
NODE_WIDTHS = (32, 64, 128, 256)
# Prediction-head width per node dataset. Every model rejects `num_pred_heads > out_channels`, so
# ogbn-arxiv's 40 classes rule out h=32. The width stays in the shared space and `objective` prunes
# it: left to the model, its ValueError is not covered by `study.optimize(catch=(RuntimeError,))` and
# would abort the whole study. `Cora` is absent deliberately -- it is the node path's smoke test, not
# a searched dataset (§ Datasets).
NODE_PRED_HEADS = {'Questions': 1, 'ogbn-arxiv': 40}

# Per-dataset batch size (power of 2), sized to keep steps/epoch reasonable; not searched, because
# it entangles with lr through the linear-scaling rule (§ Search spaces). At module scope for the
# same reason NODE_WIDTHS is: `objective` samples against it and `main` enumerates the memory-
# admissible box with it, and the two must not drift apart. ZINC searches on the subset (~10k
# graphs), so a smaller batch than its full-data config. The node-level datasets train full-graph —
# one graph is one batch — so they have none, and `_get_training_config` leaves `batch_size` out of
# their `data_args`.
BATCH_SIZES = {'ogbg-molhiv': 256, 'ogbg-molpcba': 512, 'ZINC': 128, 'MNISTSuperpixels': 256,
               'CIFAR10': 256, 'Peptides-func': 64, 'Peptides-struct': 64, 'ogbg-ppa': 128,
               'ogbg-code2': 128, 'Questions': None, 'ogbn-arxiv': None}

# Graph-level width choices, shared by every graph dataset. On `ogbg-ppa` the memory prune below
# admits the two widest only at shallow depths.
GRAPH_WIDTHS = (128, 256, 512, 1024)

# Predicted peak RESERVED memory for a graph-level batch, the counterpart of the node model above:
# affine in depth, linear in width, linear in the number of edge entries the batch carries, plus the
# same kind of additive allocator headroom. Only datasets in GRAPH_EDGE_ENTRIES are pruned — the
# molecular and superpixel sets are small enough per batch, while a ppa batch is two orders of
# magnitude denser. The constants are rounded UP, keeping the prune conservative for the reason
# _node_peak_gib gives.
GRAPH_MEM_GIB_FIXED = 0.91
GRAPH_MEM_GIB_PER_LAYER = 1.54
GRAPH_MEM_GIB_OVERHEAD = 2.1
# Mean `edge_index` entries per graph, and the reference batch the constants above are normalized
# to (128 ppa graphs, i.e. ppa's own configured batch size).
GRAPH_EDGE_ENTRIES = {'ogbg-ppa': 4_532}
GRAPH_MEM_REF_ENTRIES = 580_096
# The constants above describe RGNA, but what the prune has to protect is the RANKING, which
# broadcasts the tuned config to every baseline. `PNA` is the heaviest of them, so the prediction is
# scaled to it: a config RGNA can run but PNA cannot would be selected, broadcast, and then fail at
# ranking time.
GRAPH_MEM_HEAVIEST_FACTOR = 1.14
# Memory budget of the card the RANKING runs on, which is not necessarily the card the search runs
# on: 0.85 of a 48 GB card. Without it, a search on a larger card could select a config that cannot
# be ranked. Set it to your own ranking card.
GRAPH_RANKING_BUDGET_GIB = 40.29


def _node_peak_gib(dataset: str, hidden_channels: int, num_layers: int) -> float:
    # The prune must err CONSERVATIVE. A pruned trial and a failed one are not equivalent to the
    # sampler: optuna's TPE scores a prune with no intermediate values as worst, so a prune actively
    # steers sampling away from that region, while a FAIL trial is filtered out upstream and teaches
    # it nothing. Being permissive therefore buys nothing and costs OOMs.
    return ((NODE_MEM_GIB_FIXED + NODE_MEM_GIB_PER_LAYER * num_layers)
            * (hidden_channels / 128)
            * NODE_EDGE_ENTRIES[dataset] / NODE_EDGE_ENTRIES['ogbn-arxiv']
            + NODE_MEM_GIB_OVERHEAD)


def _graph_peak_gib(dataset: str, hidden_channels: int, num_layers: int,
                    batch_size: int) -> float:
    # Same shape as _node_peak_gib and conservative for the same reason, but carried per BATCH
    # rather than per graph: a graph-level step materializes the activations of `batch_size` graphs'
    # worth of edges, so the size term is the batch's edge count and not the dataset's.
    return ((GRAPH_MEM_GIB_FIXED + GRAPH_MEM_GIB_PER_LAYER * num_layers)
            * (hidden_channels / 128)
            * (batch_size * GRAPH_EDGE_ENTRIES[dataset]) / GRAPH_MEM_REF_ENTRIES
            + GRAPH_MEM_GIB_OVERHEAD)


def _get_study_settings(dataset: str) -> dict:
    if dataset == 'ogbg-molhiv':
        # direction='maximize' because we want to maximize ROC-AUC
        return {
            'direction': 'maximize',
            'best_value_label': 'Best Validation ROC-AUC',
        }
    elif dataset == 'ogbg-molpcba':
        return {
            'direction': 'maximize',
            'best_value_label': 'Best Validation AP',
        }
    elif dataset == 'ZINC':
        return {
            'direction': 'minimize',
            'best_value_label': 'Best Validation MAE',
        }
    elif dataset == 'MNISTSuperpixels':
        return {
            'direction': 'maximize',
            'best_value_label': 'Best Validation Accuracy',
        }
    elif dataset == 'CIFAR10':
        return {
            'direction': 'maximize',
            'best_value_label': 'Best Validation Accuracy',
        }
    elif dataset == 'Peptides-func':
        return {
            'direction': 'maximize',
            'best_value_label': 'Best Validation AP',
        }
    elif dataset == 'Peptides-struct':
        return {
            'direction': 'minimize',
            'best_value_label': 'Best Validation MAE',
        }
    elif dataset == 'ogbg-ppa':
        return {
            'direction': 'maximize',
            'best_value_label': 'Best Validation Accuracy',
        }
    elif dataset == 'ogbg-code2':
        return {
            'direction': 'maximize',
            'best_value_label': 'Best Validation F1',
        }
    elif dataset == 'Questions':
        return {
            'direction': 'maximize',
            'best_value_label': 'Best Validation ROC-AUC',
        }
    elif dataset == 'ogbn-arxiv':
        return {
            'direction': 'maximize',
            'best_value_label': 'Best Validation Accuracy',
        }

    raise ValueError(f"Unsupported dataset '{dataset}'")


def _get_training_config(
        dataset: str,
        batch_size: int,
        hidden_channels: int,
        num_layers: int,
        dropout: float,
):
    model_args = {
        'hidden_channels': hidden_channels,
        'out_channels': hidden_channels,
        'num_layers': num_layers,
        'dropout': dropout,
        'readout': 'attention',
        'residual': True,
    }

    # Node-level datasets predict one row per node: the resolver sets `readout=None` itself and its
    # level guard REJECTS a config that carries a graph readout, so the key is dropped rather than
    # overridden (the guard judges what the config asked for, not the post-update value).
    if dataset in NODE_DATASETS:
        del model_args['readout']

    if dataset == 'ogbg-molhiv':
        return {
            'model_args': model_args,
            'data_args': {
                'root': 'data/',
                'batch_size': batch_size,
            },
            'loss_query': 'BCEWithLogitsLoss',
            'evaluator_query': 'OGBGraphPropPredEvaluator',
            'evaluator_kwargs': {
                'name': 'ogbg-molhiv',
            },
            'scheduler_mode': 'max',
        }
    elif dataset == 'ogbg-molpcba':
        return {
            'model_args': model_args,
            'data_args': {
                'root': 'data/',
                'batch_size': batch_size,
            },
            'loss_query': 'BCEWithLogitsLoss',
            'evaluator_query': 'OGBGraphPropPredEvaluator',
            'evaluator_kwargs': {
                'name': 'ogbg-molpcba',
            },
            'scheduler_mode': 'max',
        }
    elif dataset == 'ZINC':
        return {
            'model_args': model_args,
            'data_args': {
                'root': 'data/zinc/',
                'batch_size': batch_size,
                'subset': True,
            },
            'loss_query': 'L1Loss',
            'evaluator_query': 'ZINCEvaluator',
            'evaluator_kwargs': {},
            'scheduler_mode': 'min',
        }
    elif dataset == 'MNISTSuperpixels':
        return {
            'model_args': model_args,
            'data_args': {
                'root': 'data/mnist/',
                'batch_size': batch_size,
            },
            'loss_query': 'CrossEntropyLoss',
            'evaluator_query': 'MNISTEvaluator',
            'evaluator_kwargs': {},
            'scheduler_mode': 'max',
        }
    elif dataset == 'CIFAR10':
        return {
            'model_args': model_args,
            'data_args': {
                'root': 'data/',
                'batch_size': batch_size,
            },
            'loss_query': 'CrossEntropyLoss',
            'evaluator_query': 'MNISTEvaluator',
            'evaluator_kwargs': {},
            'scheduler_mode': 'max',
        }
    elif dataset == 'Peptides-func':
        # `root: 'data/'` bare: LRGBDataset lowercases `name` and creates its own subdirectory under
        # the root, so naming one here would nest a second copy instead of finding the existing one.
        return {
            'model_args': model_args,
            'data_args': {
                'root': 'data/',
                'batch_size': batch_size,
            },
            'loss_query': 'BCEWithLogitsLoss',
            'evaluator_query': 'APEvaluator',
            'evaluator_kwargs': {},
            'scheduler_mode': 'max',
        }
    elif dataset == 'Peptides-struct':
        # Same graphs as -func, so the same loader and root; only the targets and therefore the
        # loss, the metric and its direction differ.
        return {
            'model_args': model_args,
            'data_args': {
                'root': 'data/',
                'batch_size': batch_size,
            },
            'loss_query': 'L1Loss',
            'evaluator_query': 'MultiTargetMAEEvaluator',
            'evaluator_kwargs': {},
            'scheduler_mode': 'min',
        }
    elif dataset == 'ogbg-ppa':
        # `root: 'data/'` bare: PygGraphPropPredDataset creates its own `ogbg_ppa` subdirectory
        # under the root, so naming one here would nest a second copy instead of finding the
        # existing one — and re-downloading 31.5 GB.
        #
        # `rank_mode` is set rather than left to the caller because the resolver REJECTS anything
        # but 'position' on this dataset (a feature-mode rank over a constant node feature ties
        # every node, so the gate would silently be a no-op), and without it every trial would raise
        # a ValueError that `catch=(RuntimeError,)` does not catch, aborting the whole study.
        #
        # `AccuracyEvaluator`, not `OGBGraphPropPredEvaluator`: OGB's ppa evaluator wants [N, 1]
        # class INDICES on both sides, while this loop hands the evaluator the raw [N, 37] logits,
        # and its shape check raises RuntimeError — which the study's `catch` swallows as a failed
        # trial, so the search would quietly fail everything. AccuracyEvaluator already takes the
        # argmax and flattens y, computing exactly what OGB's `_eval_acc` does at num_tasks=1 with
        # no missing labels.
        model_args['rank_mode'] = 'position'
        return {
            'model_args': model_args,
            'data_args': {
                'root': 'data/',
                'batch_size': batch_size,
            },
            'loss_query': 'CrossEntropyLoss',
            'evaluator_query': 'AccuracyEvaluator',
            'evaluator_kwargs': {},
            'scheduler_mode': 'max',
        }
    elif dataset == 'ogbg-code2':
        # Edge-less sequence task: loss/evaluator are handled by the code2 fork in train_RGNA
        # (per-position CE + the OGB F1 evaluator built from the model's idx2vocab), so
        # `loss_query` is None here.
        return {
            'model_args': model_args,
            'data_args': {
                'root': 'data/',
                'batch_size': batch_size,
            },
            'loss_query': None,
            'evaluator_query': 'Code2Evaluator',
            'evaluator_kwargs': {
                'name': 'ogbg-code2',
            },
            'scheduler_mode': 'max',
        }
    elif dataset == 'Questions':
        # Full-graph transductive: one graph is one batch, so `data_args` carries no `batch_size`.
        # `scheduler_mode` only names the metric direction here — the node path runs no scheduler
        # (see train_RGNA). Questions ships 10 official splits; the resolver returns split 0 as the
        # plain loaders and rides the rest on the train_loader as `cv_folds`, so the search scores
        # split 0, which is the single run § Evaluation protocol specifies for a trial.
        return {
            'model_args': model_args,
            'data_args': {
                'root': 'data/questions/',
            },
            'loss_query': 'BCEWithLogitsLoss',
            'evaluator_query': 'ROCAUCEvaluator',
            'evaluator_kwargs': {},
            'scheduler_mode': 'max',
        }
    elif dataset == 'ogbn-arxiv':
        return {
            'model_args': model_args,
            'data_args': {
                'root': 'data/',
            },
            'loss_query': 'CrossEntropyLoss',
            'evaluator_query': 'OGBNodeEvaluator',
            'evaluator_kwargs': {
                'name': 'ogbn-arxiv',
            },
            'scheduler_mode': 'max',
        }

    raise ValueError(f"Unsupported dataset '{dataset}'")


def train_RGNA(
        trial,
        dataset: str,
        hidden_channels: int = 128,
        num_layers: int = 4,
        dropout: float = 0.3,
        batch_size: int = 256,
        lr: float = 1e-3,
        weight_decay: float = 1e-5,
        epochs: int = 50,
        patience: int = 20,
        min_delta: float = 1e-3,
        device='cuda:0',
        mem_fraction: float = 0.30,
):
    # ogbg-code2 uses a sequence head (per-position CE loss + F1 eval); the code2 fork mirrors this
    # function, and everything below is left unchanged for all single-target datasets.
    if dataset == 'ogbg-code2':
        return _train_RGNA_code2(
            trial, dataset, hidden_channels, num_layers, dropout, batch_size, lr,
            weight_decay, epochs, patience, min_delta, device, mem_fraction,
        )

    # ---- Load device ----
    device = torch.device(device if torch.cuda.is_available() else 'cpu')

    # Cap this process's share of the (shared) GPU and release cache left by the previous
    # trial, so a large sampled model can never OOM a co-located job on the same card. The
    # cap is deterministic: configs that don't fit the budget raise OOM and are skipped by
    # the study's `catch=(RuntimeError,)` rather than eating another tenant's memory.
    if device.type == 'cuda':
        torch.cuda.set_per_process_memory_fraction(mem_fraction, device.index)
        torch.cuda.empty_cache()

    # ---- Load data ----
    config = _get_training_config(
        dataset=dataset,
        batch_size=batch_size,
        hidden_channels=hidden_channels,
        num_layers=num_layers,
        dropout=dropout,
    )

    # ---- Instantiate model ----
    model, train_loader, val_loader, _ = model_and_data_resolver(
        'RGNA',
        dataset,
        model_args=config['model_args'],
        data_args=config['data_args'],
    )
    loss_fn = loss_resolver(config['loss_query'])
    evaluator = evaluator_resolver(config['evaluator_query'], **config['evaluator_kwargs'])

    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    # No LR schedule at node level, mirroring train.py's `_lr_scheduler`: one epoch is one optimizer
    # step there, so `ReduceLROnPlateau`'s default patience of 10 is ten steps and collapses the LR
    # before training starts. The final runs hold the LR constant (§ Evaluation protocol), so the
    # search has to score configs in that regime.
    node_level = dataset in NODE_DATASETS
    scheduler = None if node_level else torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode=config['scheduler_mode'])

    all_results = []
    mode = config['scheduler_mode']
    best_metric = None
    epochs_no_improve = 0

    for epoch in range(epochs):
        # ---- Training ----
        model.train()

        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            out = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch,
                        **_nrank_kwargs(batch))

            # As in train.py: the split mask comes BEFORE the `is_labelled` filter, which is
            # molpcba's missing-label (NaN) guard and not a split selector — leaving the split to it
            # would train a node trial on the whole graph, validation and test labels included. A
            # graph-level loader carries no split tag and gets a full slice.
            mask = _split_mask(batch, train_loader)
            out, y = out[mask], batch.y[mask]

            if isinstance(loss_fn, nn.CrossEntropyLoss):
                is_labelled = (y == y).view(-1)
                loss = loss_fn(out[is_labelled], y[is_labelled].long())
            else:
                is_labelled = (y == y)
                loss = loss_fn(out[is_labelled], y[is_labelled].float())

            # A diverged trial is pruned rather than allowed to reach the evaluator. Gradient
            # clipping only rescales FINITE gradients, so a high sampled lr can still produce
            # non-finite activations — and `roc_auc_score` raises ValueError on NaN scores, which
            # `study.optimize(catch=(RuntimeError,))` does NOT catch, so one diverged trial would
            # abort the whole search. Pruning is also the right signal: a prune is scored worst and
            # steers TPE away from that region, while a failed trial teaches the sampler nothing.
            if not torch.isfinite(loss):
                print(f"Trial {trial.number}: pruned at epoch {epoch} — loss diverged to "
                      f"{loss.item()}")
                raise optuna.TrialPruned()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        # ---- Validation ----
        model.eval()
        y_true = []
        y_pred = []
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                out = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch,
                            **_nrank_kwargs(batch))
                mask = _split_mask(batch, val_loader)
                y_true.append(batch.y[mask])
                y_pred.append(out[mask])

        result = evaluator.eval({
            'y_true': torch.cat(y_true, dim=0),
            'y_pred': torch.cat(y_pred, dim=0),
        })[evaluator.eval_metric]
        all_results.append(result)
        if scheduler is not None:
            scheduler.step(result)

        # ---- Pruning ----
        trial.report(result, step=epoch)
        if trial.should_prune():
            raise optuna.TrialPruned()

        # ---- Early stopping: stop once the validation metric has saturated ----
        # An improvement counts only if it clears `min_delta` over the best so far, so
        # sub-`min_delta` wiggles near saturation don't keep resetting the patience counter.
        #
        # Off at node level, where `patience` would count optimizer steps: 20 of them are a small
        # fraction of the budget, and no scheduler runs whose LR drop the counter would have to
        # outlast. Full-graph protocols run their fixed step budget without early stopping, and a
        # node trial's score (its best rolling median, below) can only improve by running on. The
        # epoch cap and the pruner bound the cost instead.
        if best_metric is None or (result > best_metric + min_delta if mode == 'max'
                                   else result < best_metric - min_delta):
            best_metric = result
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
        if not node_level and epochs_no_improve >= patience:
            break

    # A node trial is scored by the best ROLLING MEDIAN over the run, not by the median of its last
    # five epochs. With one optimizer step per epoch and a constant LR, the validation curve can
    # peak early and then decay, so the last epochs do not describe the config. Keeping the median
    # and moving WHERE it is taken still resists a single-epoch spike, and measures the best
    # sustained level the config reached, which is what `utils/logger.py` reports
    # (§ Evaluation protocol).
    if node_level:
        # A run shorter than the window collapses to a single window, so the score is just the median
        # of the whole run and the max/min is inert -- only reachable via `--epochs <= 5`, mirroring
        # the graph-level `epochs < 5` branch below. An empty run has no median at all, and
        # `StatisticsError` subclasses ValueError rather than RuntimeError, so it would escape the
        # study's `catch` and abort the search instead of failing one trial.
        if not all_results:
            raise optuna.TrialPruned()
        window = min(NODE_SCORE_WINDOW, len(all_results))
        rolling = [median(all_results[i:i + window]) for i in range(len(all_results) - window + 1)]
        return max(rolling) if mode == 'max' else min(rolling)

    if epochs < 5:
        return median(all_results)

    return median(all_results[-5:])


def _train_RGNA_code2(
        trial,
        dataset: str,
        hidden_channels: int,
        num_layers: int,
        dropout: float,
        batch_size: int,
        lr: float,
        weight_decay: float,
        epochs: int,
        patience: int,
        min_delta: float,
        device,
        mem_fraction: float,
):
    # ---- Load device ----
    device = torch.device(device if torch.cuda.is_available() else 'cpu')

    if device.type == 'cuda':
        torch.cuda.set_per_process_memory_fraction(mem_fraction, device.index)
        torch.cuda.empty_cache()

    # ---- Load data ----
    config = _get_training_config(
        dataset=dataset,
        batch_size=batch_size,
        hidden_channels=hidden_channels,
        num_layers=num_layers,
        dropout=dropout,
    )

    # ---- Instantiate model ----
    model, train_loader, val_loader, _ = model_and_data_resolver(
        'RGNA',
        dataset,
        model_args=config['model_args'],
        data_args=config['data_args'],
    )
    # code2: per-position CE loss and the OGB F1 evaluator built from the model's vocabulary.
    criterion = nn.CrossEntropyLoss()
    evaluator = Code2Evaluator(name='ogbg-code2', idx2vocab=model.idx2vocab)

    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode=config['scheduler_mode'])

    all_results = []
    mode = config['scheduler_mode']
    best_metric = None
    epochs_no_improve = 0

    for epoch in range(epochs):
        # ---- Training ----
        model.train()

        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            pred_list = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
            loss = sum(criterion(pred_list[i].float(), batch.y_arr[:, i])
                       for i in range(len(pred_list))) / len(pred_list)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        # ---- Validation ----
        model.eval()
        seq_ref = []
        seq_pred = []
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                pred_list = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
                mat = torch.stack([p.argmax(dim=1) for p in pred_list], dim=1)
                seq_pred.extend(evaluator.decode(mat))
                seq_ref.extend([batch.y[i] for i in range(len(batch.y))])

        result = evaluator.eval(seq_ref, seq_pred)[evaluator.eval_metric]
        all_results.append(result)
        scheduler.step(result)

        # ---- Pruning ----
        trial.report(result, step=epoch)
        if trial.should_prune():
            raise optuna.TrialPruned()

        # ---- Early stopping: stop once the validation metric has saturated ----
        if best_metric is None or (result > best_metric + min_delta if mode == 'max'
                                   else result < best_metric - min_delta):
            best_metric = result
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
        if epochs_no_improve >= patience:
            break

    if epochs < 5:
        return median(all_results)

    return median(all_results[-5:])


def objective(trial, dataset: str, epochs: int = 50, patience: int = 20,
              min_delta: float = 1e-3, device: str = 'cuda:0',
              mem_fraction: float = 0.30,
              fix_hidden_channels=None, fix_num_layers=None, max_num_layers=None) -> float:
    # --- Search spaces for the hyperparameters ---
    # Architecture can be pinned via `fix_*` to search only the training knobs (dropout/lr/wd).
    # This is faster: it drops the expensive large-model trials and shrinks the search space,
    # while keeping the pinned width/depth as a shared value for the fairness protocol.
    #
    # Depth is [2, 8] everywhere. Width is {128, 256, 512, 1024} at graph level and {32, 64, 128,
    # 256} at node level, where 256 is the widest that fits ogbn-arxiv full-graph.
    node_level = dataset in NODE_DATASETS
    hidden_channels = fix_hidden_channels if fix_hidden_channels is not None \
        else trial.suggest_categorical('hidden_channels',
                                       list(NODE_WIDTHS if node_level else GRAPH_WIDTHS))
    # `max_num_layers` narrows the depth range for one run without touching the shared bound. Use it
    # with a pinned width whose deeper configs the memory prune rejects (h=512 on ogbg-ppa, for
    # example): the rejections are free, since the prune fires before any model is built, but they
    # use up the trial count.
    depth_cap = max_num_layers if max_num_layers is not None else MAX_LAYERS
    num_layers = fix_num_layers if fix_num_layers is not None \
        else trial.suggest_int('num_layers', 2, depth_cap)
    dropout = trial.suggest_float('dropout', 0.1, 0.7)
    batch_size = BATCH_SIZES[dataset]
    # Node level widens the lr range in both directions. Published full-graph arxiv configs sit at
    # 1e-2 (OGB's own node example, tunedGNN), which is the graph-level range's exact ENDPOINT,
    # where a log-uniform prior puts little mass. A lr that diverges is pruned in the training loop,
    # so the extra headroom cannot cost more than a pruned trial. `weight_decay` is left alone:
    # every large-node-graph reference uses exactly 0, which this range cannot express, but over a
    # fixed step budget 1e-6 is numerically indistinguishable from it.
    lr = trial.suggest_float('lr', 1e-4 if node_level else 1e-5, 5e-2 if node_level else 1e-2,
                             log=True)
    weight_decay = trial.suggest_float('weight_decay', 1e-6, 1e-3, log=True)

    # --- Head feasibility ---
    # See NODE_PRED_HEADS: a width below the head cannot be built, so it is pruned before training.
    if node_level and hidden_channels < NODE_PRED_HEADS[dataset]:
        print(f"Trial {trial.number}: pruned as infeasible — hidden_channels={hidden_channels} is "
              f"below the {NODE_PRED_HEADS[dataset]} prediction heads of {dataset}")
        raise optuna.TrialPruned()

    # --- Memory feasibility ---
    # Full-graph node training materializes every edge's activations, so the wide/deep corner of the
    # box can exceed the card. Predicting the peak and pruning HERE is what keeps an infeasible
    # config visible: left to OOM it would be swallowed by `study.optimize(catch=(RuntimeError,))`
    # as a failed trial, and the sampler would keep proposing from a region it never scored.
    # Gated on the REQUESTED device being a GPU, not on one merely being present: `torch.device('cpu')`
    # has index None, which `get_device_properties` resolves to GPU 0, so a CPU run would otherwise be
    # pruned against a card it is not using.
    #
    # `ogbg-ppa` joins this at GRAPH level, for the same reason in a different unit: its graphs are
    # two orders of magnitude denser than the molecular ones, so the wide/deep corner of a
    # 128-graph batch exceeds the card just as a full-graph node config does.
    if node_level:
        peak = _node_peak_gib(dataset, hidden_channels, num_layers)
    elif dataset in GRAPH_EDGE_ENTRIES:
        # Scaled to the heaviest baseline, because a config is only useful if the whole ranking can
        # run it, not just the model being searched.
        peak = _graph_peak_gib(dataset, hidden_channels, num_layers,
                               batch_size) * GRAPH_MEM_HEAVIEST_FACTOR
    else:
        peak = None
    if peak is not None and torch.device(device).type == 'cuda':
        budget = mem_fraction * torch.cuda.get_device_properties(
            torch.device(device).index).total_memory / 1024 ** 3
        # A graph-level search may own a bigger card than the ranking will. Take the tighter of the
        # two, or the search selects configs that cannot be ranked.
        if not node_level and dataset in GRAPH_EDGE_ENTRIES:
            budget = min(budget, GRAPH_RANKING_BUDGET_GIB)
        if peak > budget:
            print(f"Trial {trial.number}: pruned as infeasible — predicted peak {peak:.2f} GiB "
                  f"(heaviest baseline) exceeds the {budget:.2f} GiB budget "
                  f"(hidden_channels={hidden_channels}, num_layers={num_layers})")
            raise optuna.TrialPruned()

    # --- Train model with these hyperparameters ---
    result = train_RGNA(
        trial=trial,
        dataset=dataset,
        hidden_channels=hidden_channels,
        num_layers=num_layers,
        dropout=dropout,
        batch_size=batch_size,
        lr=lr,
        weight_decay=weight_decay,
        epochs=epochs,
        patience=patience,
        min_delta=min_delta,
        device=device,
        mem_fraction=mem_fraction,
    )

    return result


def main(args):
    log_path = os.path.join(args.log_dir, f'search_{args.dataset}.txt') if args.log_dir is not None else None
    with tee_to_file(log_path):
        # Optuna's default handler binds the `sys.stderr` OBJECT at import time, so `tee_to_file`
        # rebinding the name afterwards never reaches it, and the tee'd log would hold only this
        # function's own prints. Re-pointing the handler at the current stderr makes the kept `.txt`
        # self-contained.
        optuna.logging.disable_default_handler()
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(optuna.logging.create_default_formatter())
        optuna.logging.get_logger('optuna').addHandler(handler)

        settings = _get_study_settings(args.dataset)

        # Epoch cap, resolved per level unless the CLI names one: a node-level epoch is a single
        # optimizer step, so the graph-level cap of 50 is not the same amount of training there. At
        # node level a trial runs the dataset's full budget (see NODE_SEARCH_EPOCHS).
        node_level = args.dataset in NODE_DATASETS
        epochs = args.epochs if args.epochs is not None \
            else (NODE_SEARCH_EPOCHS[args.dataset] if node_level else 50)

        # `mem_fraction` also resolves per level. The default of 0.30 exists so a graph-level search
        # can share a card; at node level it is a hard constraint on which ARCHITECTURES the search
        # can see at all, because the feasibility prune below measures every (width, depth) against
        # it, and at a small fraction the admissible box can shrink until the search silently stops
        # searching width and depth. A node search therefore takes the card (0.85); pass
        # --mem_fraction explicitly to override when co-locating, and read the admissible-set report
        # printed below before doing so.
        mem_fraction = args.mem_fraction if args.mem_fraction is not None \
            else (0.85 if node_level else 0.30)

        # Create a study object. `n_warmup_steps` is counted in epochs and so inherits the same unit
        # mismatch as the cap: 10 epochs is a fifth of the graph-level cap but a thirtieth of the
        # node one, where the pruner would rank trials before any had trained. Held at the same
        # fraction of the cap on both levels (graph-level with the default cap is unchanged at 10).
        study = optuna.create_study(
            direction=settings['direction'],
            sampler=optuna.samplers.TPESampler(seed=args.seed),
            pruner=optuna.pruners.MedianPruner(
                n_warmup_steps=round(0.2 * epochs) if node_level else 10,  # No pruning while warming up
                interval_steps=1),  # Check for pruning every epoch
        )

        # Optimize the objective function for N trials. `catch=(RuntimeError,)` keeps the
        # study alive when an individual trial fails (e.g. a CUDA OOM from a large sampled
        # model while sharing the GPU) — that trial is marked failed and the search continues
        # instead of aborting the whole run.
        # Report the architecture box the memory prune actually admits, BEFORE spending anything. The
        # prune is what keeps an infeasible config visible rather than silently OOMed, but an over-
        # tight budget turns it into the opposite failure: a box narrowed to a point looks like a
        # normal search while no longer searching width or depth. An empty box is fatal outright.
        # Gated on the REQUESTED device, matching the prune in `objective`: on a CPU run there is no
        # budget to enumerate against, and `torch.device('cpu').index` is None, which
        # `get_device_properties` would resolve to GPU 0 — reporting a constraint that is not
        # applied, or raising on a machine with no GPU at all.
        # At graph level the same report covers whichever datasets `objective` prunes, i.e. those
        # with a GRAPH_EDGE_ENTRIES entry; there the box also depends on the dataset's fixed batch
        # size, which is why BATCH_SIZES sits at module scope beside the width and depth bounds.
        if (node_level or args.dataset in GRAPH_EDGE_ENTRIES) and \
                torch.device(args.device).type == 'cuda':
            depths = range(2, MAX_LAYERS + 1)
            budget = mem_fraction * torch.cuda.get_device_properties(
                torch.device(args.device).index).total_memory / 1024 ** 3
            if not node_level:
                budget = min(budget, GRAPH_RANKING_BUDGET_GIB)
            widths = NODE_WIDTHS if node_level else GRAPH_WIDTHS
            box = [(h, l) for h in widths for l in depths
                   if (_node_peak_gib(args.dataset, h, l) if node_level
                       else _graph_peak_gib(args.dataset, h, l, BATCH_SIZES[args.dataset])
                       * GRAPH_MEM_HEAVIEST_FACTOR) <= budget
                   and (not node_level or h >= NODE_PRED_HEADS[args.dataset])]
            print(f"Admissible (hidden_channels, num_layers) within {budget:.2f} GiB "
                  f"(mem_fraction {mem_fraction}): {len(box)} of "
                  f"{len(widths) * len(depths)} — {box}")
            if not box:
                raise ValueError(
                    f"No (hidden_channels, num_layers) point fits {mem_fraction} of "
                    f"{args.device}; raise --mem_fraction or use a freer card")

        # Warm start: seed the study with a known-good point so the sampler begins from it instead
        # of rediscovering it. The enqueued configuration is evaluated as trial 0 and enters the TPE
        # observation set immediately, which is what lets a re-run use far fewer trials than the
        # search that produced it.
        if args.enqueue:
            params = json.loads(args.enqueue)
            print(f"Enqueued starting point: {params}")
            study.enqueue_trial(params)

        # Transplant a previous round's COMPLETED trials as observations, without re-running them.
        # `--enqueue` cannot do this job: it schedules one point to be evaluated, so it costs a full
        # trial and contributes a single observation. The distinction matters when the follow-up
        # budget is small — TPE samples its first `n_startup_trials` (10) at random, so a 10-trial
        # round with no history would be 10 random draws and the sampler would never engage at all.
        # Seeded, it models from trial one.
        #
        # The seeded trials' distributions are declared as the CURRENT ones rather than the ones they
        # were drawn under. That is what lets a widened box reuse a narrower box's history: every
        # seeded value is still a member of the widened choice set, so the observation is valid, and
        # optuna would otherwise reject the study for inconsistent distributions on the same name.
        if args.seed_from:
            with open(args.seed_from) as f:
                seeds = json.load(f)
            widths = list(NODE_WIDTHS if node_level else GRAPH_WIDTHS)
            distributions = {
                'hidden_channels': optuna.distributions.CategoricalDistribution(widths),
                'num_layers': optuna.distributions.IntDistribution(2, MAX_LAYERS),
                'dropout': optuna.distributions.FloatDistribution(0.1, 0.7),
                'lr': optuna.distributions.FloatDistribution(
                    1e-4 if node_level else 1e-5, 5e-2 if node_level else 1e-2, log=True),
                'weight_decay': optuna.distributions.FloatDistribution(1e-6, 1e-3, log=True),
            }
            for seed in seeds:
                study.add_trial(optuna.trial.create_trial(
                    params=seed['params'],
                    distributions={k: distributions[k] for k in seed['params']},
                    value=seed['value']))
            print(f"Seeded {len(seeds)} completed trial(s) from {args.seed_from}; the sampler models "
                  f"from them instead of spending this round's budget on random startup draws")

        study.optimize(
            lambda trial: objective(trial, dataset=args.dataset, device=args.device,
                                    epochs=epochs, patience=args.patience,
                                    min_delta=args.min_delta, mem_fraction=mem_fraction,
                                    fix_hidden_channels=args.fix_hidden_channels,
                                    fix_num_layers=args.fix_num_layers,
                                    max_num_layers=args.max_num_layers),
            n_trials=args.n_trials,
            catch=(RuntimeError,),
        )

        # `study.best_trial` raises if NOTHING completed, and it is outside study.optimize so
        # `catch=(RuntimeError,)` does not apply — an all-pruned or all-failed study would abort here
        # and discard every result the run did produce. Report the breakdown instead.
        completed = study.get_trials(states=(optuna.trial.TrialState.COMPLETE,), deepcopy=False)
        if not completed:
            states = Counter(t.state.name for t in study.trials)
            print(f"No trial completed. States: {dict(states)}. Nothing to report — a search that "
                  f"prunes or fails everything usually means the memory budget or the search space "
                  f"is wrong, not the model.")
            return study

        best_trial = study.best_trial
        print(f"Number of finished trials: {len(study.trials)}")
        print("Best trial:")
        print(f"  Value ({settings['best_value_label']}): {best_trial.value}")
        print("  Params: ")
        for key, value in best_trial.params.items():
            print(f"    {key}: {value}")

    return study


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset',
                        choices=['ZINC', 'ogbg-molhiv', 'ogbg-molpcba', 'MNISTSuperpixels', 'CIFAR10',
                                 'Peptides-func', 'Peptides-struct', 'ogbg-ppa', 'ogbg-code2',
                                 'Questions', 'ogbn-arxiv'],
                        required=True)
    parser.add_argument('--device', default='cuda:0')
    # Cap on this process's share of the (shared) GPU. Lower it on cards with an extra
    # co-tenant so a large sampled model can't OOM another user's job (see § GPU policy).
    # Left unset it resolves per level in main(): 0.85 for node datasets (a node search's admissible
    # architecture box is defined by this value), 0.30 for graph-level.
    parser.add_argument('--mem_fraction', type=float, default=None)
    # JSON dict of hyperparameters to evaluate as trial 0, e.g. a previous search's best config.
    parser.add_argument('--enqueue', type=str, default=None)
    parser.add_argument('--seed_from', type=str, default=None,
                        help='JSON list of {params, value} from a previous round, added as\n'
                             'completed observations so a short follow-up round has a model\n'
                             'to sample from instead of spending its budget on random draws')
    # Left unset the cap resolves per level in main(): 50 graph-level epochs, or NODE_SEARCH_EPOCHS
    # on the node-level datasets, where one epoch is one optimizer step.
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--patience', type=int, default=20)
    parser.add_argument('--min_delta', type=float, default=1e-3)
    parser.add_argument('--n_trials', type=int, default=100)
    # Pin architecture to search only the training knobs (dropout/lr/wd); leave unset to search
    # width/depth as well. Faster search when set (drops large-model trials, lower-dim space).
    parser.add_argument('--fix_hidden_channels', type=int, default=None)
    parser.add_argument('--fix_num_layers', type=int, default=None)
    parser.add_argument('--max_num_layers', type=int, default=None,
                        help='upper bound on num_layers for this run only; use when a pinned\n'
                             'width makes the deeper part of the range memory-infeasible')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--log_dir', type=str, default='out/logs/')

    main(parser.parse_args())
