import os

import ogb.graphproppred
import pandas as pd
import torch
import torch_geometric.transforms as T
from ogb.graphproppred import PygGraphPropPredDataset
from ogb.graphproppred.mol_encoder import AtomEncoder, BondEncoder
from ogb.nodeproppred import PygNodePropPredDataset
from torch import nn
from torch_geometric.datasets import (GNNBenchmarkDataset, HeterophilousGraphDataset, LRGBDataset,
                                      MNISTSuperpixels, Planetoid, ZINC)
from torch_geometric.loader import DataLoader

import models
from data_utils import (add_eig_vecs, canonicalize_graphs, canonicalize_graphs_edge_colored, degree_histogram,
                        node_rank, sort_graphs)
from data_utils.code2 import encode_y_to_arr, get_vocab_mapping
from data_utils.exp import PlanarSATPairsDataset
from data_utils.transforms import (AddDepthField, AddDepthToX, AddPosField, RemoveEdgeAttr,
                                   ToUndirectedNoAttr, UnsqueezeTargetDim)
from utils.evaluator import (AccuracyEvaluator, APEvaluator, Code2Evaluator, MicroF1Evaluator,
                             MNISTEvaluator, MultiTargetMAEEvaluator, OGBNodeEvaluator,
                             ROCAUCEvaluator, ZINCEvaluator)

# Datasets predicted per node rather than per graph. They take a different route through the
# resolver — no canonical sort, no graph readout, one graph per "batch" — and the readout guard
# below keys off this tuple to check that a config has not crossed the two levels.
NODE_DATASETS = ('Cora', 'Questions', 'ogbn-arxiv')

# Every model's readout chain is an `if`/`elif` with no `else`, so an unrecognized value does not
# raise: it silently skips pooling and the model returns one row per node. That is exactly the
# node-level behaviour, which makes the failure mode invisible at graph level until a metric comes
# out wrong. The recognized set is listed once here and checked before any model is built.
READOUT_CHOICES = (None, 'add', 'max', 'mean', 'gru', 'attention')


class FullGraphLoader:
    # Transductive node-level "loader": the whole graph is a single batch, so this is a one-element
    # iterable rather than a DataLoader. It carries `split` — the name of the boolean node mask that
    # selects this loader's nodes — which train.py reads to restrict the loss and the metrics to
    # that split. Wrapping the graph this way keeps the training loop a plain `for batch in loader`
    # shared with the graph-level path, and keeps `len(loader)` correct for its per-epoch loss mean.
    def __init__(self, data, split):
        self.data = data
        self.split = split

    def __iter__(self):
        yield self.data

    def __len__(self):
        return 1


def _idx_to_masks(data, split_idx):
    # OGB node datasets ship their splits as index tensors, while everything downstream of here
    # reads boolean [N] node masks: FullGraphLoader names one and train.py's _split_mask indexes
    # with it, and a sampled loader would rely on PyG's size-based collate, which follows a
    # node-sized mask into a subgraph but would carry a list of global indices over unchanged.
    # Converting once at load time keeps both paths as they are for every OGB node dataset.
    #
    # The partition is verified rather than trusted: overlapping or incomplete splits give a run
    # that looks healthy while scoring evaluation nodes it trained on, the same failure the
    # mask-before-NaN-filter ordering in train.py exists to prevent.
    for split, name in (('train', 'train_mask'), ('valid', 'val_mask'), ('test', 'test_mask')):
        mask = torch.zeros(data.num_nodes, dtype=torch.bool)
        mask[split_idx[split]] = True
        data[name] = mask

    covered = data.train_mask.long() + data.val_mask.long() + data.test_mask.long()
    if not bool((covered == 1).all()):
        raise ValueError(f"Splits must partition the {data.num_nodes} nodes; got "
                         f"{int((covered > 1).sum())} node(s) in more than one split and "
                         f"{int((covered == 0).sum())} in none")

    return data


def _planar_cv_folds(dataset, batch_size, num_folds=10):
    # 10-fold CV loaders for EXP/CEXP, transcribed from the GNN-RNI reference (GNNHyb.py). The
    # dataset is left UNSHUFFLED so each 1-WL-indistinguishable (2i, 2i+1) pair stays intact, and
    # every fold is a contiguous block. For fold i: the test set is the i-th block of
    # len(dataset)//num_folds graphs; the remaining graphs form the training pool; the validation
    # set is the i-th block of len(pool)//num_folds graphs carved from that pool; the rest is the
    # training set. The reference used uint8 masks, which PyG 2.7 no longer accepts as an index, so
    # the masks are torch.bool and are inverted with ~ — the resulting partition is identical.
    folds = []
    n = len(dataset) // num_folds
    for i in range(num_folds):
        test_mask = torch.zeros(len(dataset), dtype=torch.bool)
        test_mask[i * n:(i + 1) * n] = True
        test_dataset = dataset[test_mask]
        train_dataset = dataset[~test_mask]

        m = len(train_dataset) // num_folds
        val_mask = torch.zeros(len(train_dataset), dtype=torch.bool)
        val_mask[i * m:(i + 1) * m] = True
        val_dataset = train_dataset[val_mask]
        train_dataset = train_dataset[~val_mask]

        folds.append((
            DataLoader(train_dataset, batch_size=batch_size, shuffle=True),
            DataLoader(val_dataset, batch_size=batch_size, shuffle=False),
            DataLoader(test_dataset, batch_size=batch_size, shuffle=False),
        ))
    return folds


def model_and_data_resolver(model_query, dataset_query, **kwargs):
    model_kwargs = kwargs.get('model_args', {})
    dataset_kwargs = kwargs.get('data_args', {})
    batch_size = dataset_kwargs.pop('batch_size', 1)

    model_choices = ['RGNA', 'DeeperGCN', 'DGN', 'EGC', 'GraphSAGE', 'GAT', 'GATv2', 'GCN', 'GIN', 'GINE', 'PNA', 'GNN-VPA']
    dataset_choices = ['MNISTSuperpixels', 'CIFAR10', 'ZINC', 'Peptides-func', 'Peptides-struct',
                       'ogbg-molhiv', 'ogbg-molpcba', 'ogbg-ppa', 'ogbg-code2', 'EXP',
                       'CEXP'] + list(NODE_DATASETS)

    # Load the dataset
    if dataset_query == 'MNISTSuperpixels':
        transform = T.Compose([
            T.Cartesian(cat=False),
            RemoveEdgeAttr()
        ])
        train_dataset = MNISTSuperpixels(train=True, pre_transform=transform, **dataset_kwargs)
        val_dataset = test_dataset = MNISTSuperpixels(train=False, pre_transform=transform, **dataset_kwargs)

        train_dataset = sort_graphs(train_dataset, sort_y=False)
        val_dataset = test_dataset = sort_graphs(test_dataset, sort_y=False)

        # Only DGN reads the Laplacian eigenvector field, so it is attached only for DGN and its
        # presence is what routes it into the model. It is computed AFTER the canonical sort, which
        # permutes the nodes without realigning any extra per-node attribute, and (for the OGB
        # datasets below) BEFORE the splits, since an index view cannot be re-collated.
        if model_query == 'DGN':
            num_eig_vec = model_kwargs.get('num_eig_vec', 1)
            train_dataset = add_eig_vecs(train_dataset, k=num_eig_vec, cache_name='train')
            val_dataset = test_dataset = add_eig_vecs(test_dataset, k=num_eig_vec, cache_name='test')
    elif dataset_query == 'CIFAR10':
        # The superpixel sibling of MNISTSuperpixels: the same pre_transform (the Cartesian
        # relative-position edge attribute is built and then dropped, leaving an edge-less graph
        # whose geometry survives only through the connectivity) over a different upstream build.
        # Two differences matter. It ships a REAL validation set, so it takes ZINC's shape of three
        # separate datasets rather than MNIST's `val_dataset = test_dataset` aliasing. And its
        # edge_index is a DIRECTED 8-NN graph where MNIST's is symmetric, which is what rules out
        # the eigenvector field below.
        transform = T.Compose([
            T.Cartesian(cat=False),
            RemoveEdgeAttr()
        ])
        train_dataset = GNNBenchmarkDataset(name='CIFAR10', split='train', pre_transform=transform, **dataset_kwargs)
        val_dataset = GNNBenchmarkDataset(name='CIFAR10', split='val', pre_transform=transform, **dataset_kwargs)
        test_dataset = GNNBenchmarkDataset(name='CIFAR10', split='test', pre_transform=transform, **dataset_kwargs)

        train_dataset = sort_graphs(train_dataset, sort_y=False)
        val_dataset = sort_graphs(val_dataset, sort_y=False)
        test_dataset = sort_graphs(test_dataset, sort_y=False)

        # DGN's directional field here is the superpixel image coordinates, not the Laplacian
        # eigenvectors the other image/molecular datasets use — the substitution the DGN paper makes
        # on this dataset, and the same one `ogbg-code2` makes with AST depth. `add_eig_vec` would
        # not merely be degenerate on the directed connectivity above, it would be silently wrong:
        # `torch.linalg.eigh` reads one triangle and so decomposes a matrix that is not the
        # Laplacian it was given (see AddPosField). Attached lazily, gated on DGN exactly as the
        # eigenvector path is, so its presence on the batch stays the routing switch; `pos` already
        # rides on the data, so there is nothing to precompute or cache.
        if model_query == 'DGN':
            train_dataset.transform = AddPosField()
            val_dataset.transform = AddPosField()
            test_dataset.transform = AddPosField()
    elif dataset_query == 'ZINC':
        transform = UnsqueezeTargetDim()
        subset = dataset_kwargs.pop('subset', False)
        # `nauty_canonical` replaces the feature lexsort, whose atom-type ties leave the node order
        # arbitrary, with the edge-coloured nauty labelling: a tie-free order identical across
        # isomorphic molecules, bond types included, so models that read node or neighbour order are
        # exactly permutation-invariant. The labelling is cached per split in processed_dir.
        nauty_canonical = dataset_kwargs.pop('nauty_canonical', False)
        train_dataset = ZINC(subset=subset, split='train', pre_transform=transform, **dataset_kwargs)
        val_dataset = ZINC(subset=subset, split='val', pre_transform=transform, **dataset_kwargs)
        test_dataset = ZINC(subset=subset, split='test', pre_transform=transform, **dataset_kwargs)

        if nauty_canonical:
            train_dataset = canonicalize_graphs_edge_colored(train_dataset, cache_name='train')
            val_dataset = canonicalize_graphs_edge_colored(val_dataset, cache_name='val')
            test_dataset = canonicalize_graphs_edge_colored(test_dataset, cache_name='test')
        else:
            train_dataset = sort_graphs(train_dataset, sort_y=False)
            val_dataset = sort_graphs(val_dataset, sort_y=False)
            test_dataset = sort_graphs(test_dataset, sort_y=False)

        if model_query == 'DGN':
            # The cache name carries the order, as BREC's does, so the two never overwrite each other.
            num_eig_vec = model_kwargs.get('num_eig_vec', 1)
            suffix = '_nauty' if nauty_canonical else ''
            train_dataset = add_eig_vecs(train_dataset, k=num_eig_vec, cache_name='train' + suffix)
            val_dataset = add_eig_vecs(val_dataset, k=num_eig_vec, cache_name='val' + suffix)
            test_dataset = add_eig_vecs(test_dataset, k=num_eig_vec, cache_name='test' + suffix)
    elif dataset_query in ['Peptides-func', 'Peptides-struct']:
        # The two LRGB peptide tasks are the SAME graphs with different targets — 10 binary labels
        # for -func, 11 regression targets for -struct — so one branch covers both and `name`
        # selects the task. Molecular graphs with atom features and bond edge_attr, so this is the
        # ZINC branch's shape (three real splits, feature lexsort, per-split eigenvector cache) with
        # two differences. There is no `UnsqueezeTargetDim`: `y` already carries a task dimension and
        # collates to [num_graphs, num_tasks]. And there is no normalizing pre_transform:
        # -struct's targets are standardized to zero mean and unit variance by LRGB's own
        # `process()` before the table these caches are built from — which is the scale the
        # benchmark's published MAE is on — so normalizing here would apply it twice.
        train_dataset = LRGBDataset(name=dataset_query, split='train', **dataset_kwargs)
        val_dataset = LRGBDataset(name=dataset_query, split='val', **dataset_kwargs)
        test_dataset = LRGBDataset(name=dataset_query, split='test', **dataset_kwargs)

        train_dataset = sort_graphs(train_dataset, sort_y=False)
        val_dataset = sort_graphs(val_dataset, sort_y=False)
        test_dataset = sort_graphs(test_dataset, sort_y=False)

        if model_query == 'DGN':
            num_eig_vec = model_kwargs.get('num_eig_vec', 1)
            train_dataset = add_eig_vecs(train_dataset, k=num_eig_vec, cache_name='train')
            val_dataset = add_eig_vecs(val_dataset, k=num_eig_vec, cache_name='val')
            test_dataset = add_eig_vecs(test_dataset, k=num_eig_vec, cache_name='test')
    elif dataset_query in ['ogbg-molhiv', 'ogbg-molpcba']:
        dataset = PygGraphPropPredDataset(name=dataset_query, **dataset_kwargs)
        split_idx = dataset.get_idx_split()

        dataset = sort_graphs(dataset, sort_y=False)
        if model_query == 'DGN':
            dataset = add_eig_vecs(dataset, k=model_kwargs.get('num_eig_vec', 1), cache_name='all')

        train_dataset = dataset[split_idx['train']]
        val_dataset = dataset[split_idx['valid']]
        test_dataset = dataset[split_idx['test']]
    elif dataset_query == 'ogbg-ppa':
        # 37-way species classification over protein-association graphs. The molecular OGB branch
        # above is the shape, with one substitution: the nodes carry NO features, so the feature
        # lexsort cannot impose a permutation-invariant order and the device is a nauty canonical
        # labelling instead, which RGNA reads via rank_mode='position'. It is the EDGE-COLOURED
        # labelling (canonicalize_graphs_edge_colored), not the vertex-only one EXP/CEXP use,
        # because the edges carry 7-dim association-score rows: on most of these graphs the bare
        # connectivity has interchangeable nodes (structural twins) whose edges carry different
        # rows, so a vertex-only labelling would make the canonical edge_attr, and with it the rank
        # gate's output, depend on the input numbering. The labelling is cached in processed_dir, so
        # only the first run on the dataset pays for it.
        #
        # The rank-mode guard runs BEFORE the dataset is constructed, because constructing it is a
        # long, memory-heavy load that a config which cannot run should not pay for.
        if model_query == 'RGNA' and model_kwargs.get('rank_mode') != 'position':
            raise ValueError(f"Argument `rank_mode` must be 'position' for RGNA on ogbg-ppa, whose "
                             f"canonical node order is the nauty labelling, not a feature sort; got "
                             f"'{model_kwargs.get('rank_mode')}'. Every node here carries the same "
                             f"constant feature row, so a feature-mode rank ties them all, every "
                             f"gate input delta is exactly 0, and the rank gate silently never "
                             f"engages — a no-op rather than an error")
        dataset = PygGraphPropPredDataset(name=dataset_query, **dataset_kwargs)
        split_idx = dataset.get_idx_split()

        # `y` collates to [num_graphs, 1] here. The CrossEntropyLoss path in train.py flattens its
        # labelled-row filter to `(y == y).view(-1)` and passes `y[is_labelled].long()` as class
        # indices, so the target would reach the loss with a trailing dimension it does not accept.
        # Flattened on the store rather than through a transform because `slices['y']` is
        # `arange(num_graphs + 1)` either way, so a flat `y` still separates to one label per graph;
        # done before anything calls `get`, whose per-graph cache would keep serving the old view.
        dataset._data.y = dataset._data.y.view(-1)

        dataset = canonicalize_graphs_edge_colored(dataset, cache_name='all')

        # A constant node feature, since every model here starts from a node encoder and there is
        # nothing to encode — the convention data_utils/brec.py already uses on featureless graphs.
        # Applied lazily per access (a `transform`, not a `pre_transform`) for the reason the
        # ogbg-code2 branch below gives: a pre_transform would make OGB rewrite a 31.5 GB processed
        # store, and `dataset.get(i)` — which the canonicalization above reads — must keep seeing the
        # raw graph, whose `x is None` is what puts every node in a single colour cell.
        dataset.transform = T.Constant()

        # As on the molecular branches, the directional field is attached AFTER the canonical order
        # (which permutes the nodes) and BEFORE the split slicing (an index view cannot be
        # re-collated). It reads edge_index only, so the lazy constant feature above is invisible to
        # it — `add_eig_vecs` goes through `get`, which does not apply a transform. The cache name
        # carries the order, as ZINC's does, so fields cached for different orders never overwrite
        # each other.
        if model_query == 'DGN':
            dataset = add_eig_vecs(dataset, k=model_kwargs.get('num_eig_vec', 1), cache_name='all_edge')

        train_dataset = dataset[split_idx['train']]
        val_dataset = dataset[split_idx['valid']]
        test_dataset = dataset[split_idx['test']]
    elif dataset_query == 'ogbg-code2':
        # Edge-less AST task: source-code method-name prediction. The raw `y` is a variable-length
        # list of subtoken strings, so it is turned into a fixed-length index array by a target
        # vocabulary built from the TRAIN split only (below).
        dataset = PygGraphPropPredDataset(name=dataset_query, **dataset_kwargs)
        split_idx = dataset.get_idx_split()

        # Build the vocabulary from the raw training targets BEFORE any transform is attached, so
        # `dataset[i].y` still yields the raw token lists.
        seq_list = [dataset[i].y for i in split_idx['train']]
        vocab2idx, idx2vocab = get_vocab_mapping(seq_list, 5000)

        # AST type/attribute vocab sizes are read from the dataset's mapping tables at runtime
        # rather than hardcoded, so they track the exact dataset build.
        num_nodetypes = len(pd.read_csv(os.path.join(dataset.root, 'mapping', 'typeidx2type.csv.gz'))['type'])
        num_nodeattributes = len(pd.read_csv(os.path.join(dataset.root, 'mapping', 'attridx2attr.csv.gz'))['attr'])

        # Applied lazily per access (a `transform`, not a `pre_transform`) so the on-disk cache is
        # never rewritten: fold node depth into x, symmetrize connectivity without edge features,
        # and attach the encoded target array `y_arr` (the raw `y` token list is kept for the F1
        # evaluator).
        transforms = [
            AddDepthToX(),
            ToUndirectedNoAttr(),
            lambda d: encode_y_to_arr(d, vocab2idx, 5),
        ]
        # Only DGN reads a directional field; here it is the AST depth, which the lazy chain can
        # carry because it costs a view and a cast (the eigenvector field the other datasets use
        # would need a sparse solve per graph). Depth is one-dimensional, so unlike `add_eig_vecs`
        # it cannot honour `num_eig_vec > 1` and the mismatch is rejected here rather than
        # surfacing as an empty-slice broadcast in the first forward.
        if model_query == 'DGN':
            if model_kwargs.get('num_eig_vec', 1) != 1:
                raise ValueError("Argument `num_eig_vec` must be 1 for DGN on ogbg-code2, whose "
                                 "directional field is the one-dimensional AST depth")
            transforms.append(AddDepthField())
        dataset.transform = T.Compose(transforms)

        # No sort_graphs: the AST DFS node order is already canonical, and sorting would desync
        # node_depth and the list-valued target from the nodes.
        train_dataset = dataset[split_idx['train']]
        val_dataset = dataset[split_idx['valid']]
        test_dataset = dataset[split_idx['test']]
    elif dataset_query in ['EXP', 'CEXP']:
        # Edge-less expressiveness datasets. The node features (a binary node-type column) cannot
        # impose an order, so the permutation-invariance device is a nauty canonical labelling
        # (canonicalize_graphs) instead of the feature lexsort; RGNA reads that order via
        # rank_mode='position'. As with the OGB branches, the DGN directional field is attached
        # AFTER the canonical order (which permutes the nodes) and BEFORE any index slicing (an
        # index view cannot be re-collated).
        #
        # `canonical: false` skips the labelling and keeps the dataset's own raw node order, as
        # BRECDataset's flag does. The DGN configs use it: the canonical order is part of RGNA's
        # method and not of DGN's. RGNA is rejected outright on the raw build: its rank ('feature'
        # and 'position' alike) and its sequence aggregators read physical node order. A baseline is
        # rejected when it reads node order through the 'gru' readout, which is
        # permutation-invariant only on the canonical order. The flag must be a real bool: read by
        # truthiness, a quoted 'false', or the string 'None' that configargparse delivers for a YAML
        # null, would silently canonicalize.
        canonical = dataset_kwargs.pop('canonical', True)
        if not isinstance(canonical, bool):
            raise ValueError(f"Argument `canonical` must be a bool; got {canonical!r}")
        reads_order = model_query == 'RGNA' or model_kwargs.get('readout') == 'gru'
        if reads_order and not canonical:
            raise ValueError(f"Argument `canonical` must be true for {model_query} on {dataset_query} "
                             f"with this config. The raw build is rejected for RGNA outright, since "
                             f"the canonical order is part of its method (its 'feature'/'position' "
                             f"rank and its sequence aggregators read physical node order), and for "
                             f"a baseline that reads node order through the 'gru' readout, which is "
                             f"permutation-invariant only on the nauty canonical order")
        dataset = PlanarSATPairsDataset(**dataset_kwargs)
        if canonical:
            dataset = canonicalize_graphs(dataset)
        if model_query == 'DGN':
            # The cache name carries the order, as ZINC's and BREC's do, so the two never overwrite
            # each other.
            cache_name = 'all' if canonical else 'all_no_canonical'
            dataset = add_eig_vecs(dataset, k=model_kwargs.get('num_eig_vec', 1), cache_name=cache_name)

        # The paper's 10-fold CV: one (train, val, test) loader triple per fold. Fold 0 is exposed
        # as the normal return values and the full list rides on the returned train_loader, from
        # which train.py selects cv_folds[run] per run (folds map one-to-one to runs).
        cv_folds = _planar_cv_folds(dataset, batch_size)
        train_dataset = cv_folds[0][0].dataset
    elif dataset_query in NODE_DATASETS:
        # Transductive node classification: one graph, boolean node masks, no splitting of the
        # data itself. Deliberately NO sort_graphs — the tie-aware rank is permutation-equivariant,
        # so the model sees the same rank gaps whether or not the nodes are physically relabelled
        # (see data_utils.node_rank), and skipping the permutation keeps the masks and `y` aligned
        # with the nodes without an extra realignment pass.
        if dataset_query == 'ogbn-arxiv':
            dataset = PygNodePropPredDataset(name=dataset_query, **dataset_kwargs)
            # arxiv ships DIRECTED citation edges, while every model in this suite aggregates over
            # an undirected neighbourhood — left directed, a paper would see the papers it cites or
            # the papers citing it but never both, and every node with no outgoing citation would
            # aggregate over nothing. Symmetrizing is therefore a preprocessing choice shared by ALL
            # models, like the canonical sort at graph level, not a per-model knob. It is applied to
            # the in-memory graph rather than as a pre_transform so the OGB cache on disk stays the
            # unmodified upstream copy every config reads.
            data = T.ToUndirected()(dataset[0])
            data = _idx_to_masks(data, dataset.get_idx_split())
            # `y` arrives as [N, 1] int64. The CrossEntropyLoss path in train.py flattens its
            # labelled-row filter to `(y == y).view(-1)` and passes `y[is_labelled].long()` as class
            # indices, so the target has to be [N]: a [N, 1] one would be filtered along the wrong
            # axis and reach the loss with a trailing dimension it does not accept.
            data.y = data.y.view(-1)
        elif dataset_query == 'Questions':
            dataset = HeterophilousGraphDataset(name=dataset_query, **dataset_kwargs)
            data = dataset[0]
            # Binary task scored on a single logit (BCEWithLogitsLoss + ROC-AUC), so the integer
            # class vector becomes the float [N, 1] target that loss path expects; Cora's long
            # class indices stay as-is for CrossEntropyLoss.
            data.y = data.y.view(-1, 1).float()
        else:
            dataset = Planetoid(name=dataset_query, **dataset_kwargs)
            data = dataset[0]

        # Only RGNA reads the canonical rank, so as with DGN's eigenvector field it is attached only
        # for RGNA and its presence on the batch is what routes it into the forward. Attached before
        # the per-split copies built below, which all share it.
        if model_query == 'RGNA':
            data.nrank = node_rank(data)

        # degree_histogram (PNA/DGN) iterates its argument, and iterating a bare `Data` yields
        # (key, value) pairs, so the single graph is wrapped in a one-element list.
        train_dataset = [data]
    else:
        raise ValueError(f"Could not resolve dataset '{dataset_query}' among choices {dataset_choices}")

    # Split the dataset into train/val/test dataloaders. EXP/CEXP instead reuse the 10-fold CV
    # loaders built above, returning fold 0 and carrying the full fold list on the train_loader.
    if dataset_query in ['EXP', 'CEXP']:
        train_loader, val_loader, test_loader = cv_folds[0]
        train_loader.cv_folds = cv_folds
    elif dataset_query in NODE_DATASETS:
        # All loaders yield the same full graph and differ only in the split mask they tag, which
        # is what transductive means here: every node is seen, only the scored ones change.
        # Questions ships its 10 official splits as [N, 10] mask matrices, mapped to runs the way
        # the EXP/CEXP folds are: one loader triple per split column, fold 0 returned as the plain
        # loaders and the full list riding on the train_loader. Every fold yields the SAME `Data`
        # object and differs only in which mask attribute its loader tags, so the 48.9k x 301
        # feature matrix is held once on the host AND once on the device. Per-fold shallow copies
        # would share the host tensors but not the device ones: `Data.to()` mutates the store it is
        # called on and returns self, so ten copies would each allocate their own device tensors and
        # `cv_folds` would keep all ten alive. The per-fold columns are materialized as separate 1-D
        # attributes (a few hundred KB each) because `batch[loader.split]` addresses a mask by name.
        if data.train_mask.dim() == 2:
            cv_folds = []
            for i in range(data.train_mask.size(1)):
                names = []
                for split in ('train_mask', 'val_mask', 'test_mask'):
                    names.append(f'{split}_{i}')
                    data[names[-1]] = data[split][:, i]
                cv_folds.append(tuple(FullGraphLoader(data, name) for name in names))
            train_loader, val_loader, test_loader = cv_folds[0]
            train_loader.cv_folds = cv_folds
        else:
            train_loader = FullGraphLoader(data, 'train_mask')
            val_loader = FullGraphLoader(data, 'val_mask')
            test_loader = FullGraphLoader(data, 'test_mask')
    else:
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # What the CONFIG asked for, captured before the node branch below overwrites it. The guard
    # further down has to judge this value, not the post-update one: the node branch sets
    # `readout=None` unconditionally, so checking afterwards would pass any node config, including
    # one that wrongly carries a graph readout.
    config_readout = model_kwargs.get('readout', None)

    # Update model kwargs. The node/edge encoders map to the model width, so every conv is
    # hidden -> hidden (uniform width across all models) and residual skips are identity.
    embedding_dim = model_kwargs['hidden_channels']
    if dataset_query == 'MNISTSuperpixels':
        model_kwargs.update({
            'in_channels': embedding_dim,
            'node_encoder': nn.Linear(1, embedding_dim),
            'num_pred_heads': train_dataset.num_classes
        })
    elif dataset_query == 'CIFAR10':
        # Edge-less after `RemoveEdgeAttr`, as MNIST is. The node features are the three RGB
        # channels against MNIST's single intensity one, read off the dataset rather than hardcoded
        # so the encoder tracks the data rather than a transcribed constant.
        model_kwargs.update({
            'in_channels': embedding_dim,
            'node_encoder': nn.Linear(train_dataset.num_features, embedding_dim),
            'num_pred_heads': train_dataset.num_classes
        })
    elif dataset_query == 'ZINC':
        model_kwargs.update({
            'in_channels': embedding_dim,
            'edge_dim': embedding_dim,
            'node_encoder': models.Encoder(28, embedding_dim=embedding_dim, num_features=1),
            'edge_encoder': nn.Embedding(4, embedding_dim=embedding_dim),
            'num_pred_heads': 1
        })
    elif dataset_query in ['Peptides-func', 'Peptides-struct']:
        # The node/edge features are OGB's molecular feature vocabulary (every column stays inside
        # `get_atom_feature_dims()` / `get_bond_feature_dims()`), so the OGB encoders apply verbatim
        # as on molhiv/molpcba. The head width is read from `num_classes` rather than molhiv's
        # `num_tasks`, which `LRGBDataset` does not define: it is the target dimension either way —
        # 10 labels for -func, 11 regression targets for -struct.
        model_kwargs.update({
            'in_channels': embedding_dim,
            'edge_dim': embedding_dim,
            'node_encoder': AtomEncoder(emb_dim=embedding_dim),
            'edge_encoder': BondEncoder(emb_dim=embedding_dim),
            'num_pred_heads': train_dataset.num_classes
        })
    elif dataset_query in ['ogbg-molhiv', 'ogbg-molpcba']:
        model_kwargs.update({
            'in_channels': embedding_dim,
            'edge_dim': embedding_dim,
            'node_encoder': AtomEncoder(emb_dim=embedding_dim),
            'edge_encoder': BondEncoder(emb_dim=embedding_dim),
            'num_pred_heads': dataset.num_tasks
        })
    elif dataset_query == 'ogbg-ppa':
        # Neither encoder is an OGB molecular one. The node feature is the single constant column
        # the transform attaches, and `edge_attr` is a 7-dim CONTINUOUS vector, not OGB's 3-field
        # categorical bond vocabulary — `BondEncoder` would index an embedding table with float
        # co-occurrence scores. Two plain linear maps, which is what OGB's own ppa reference uses.
        # The head is `num_classes` (37 species): `num_tasks` is 1 here and would build a
        # single-logit head under a 37-class CrossEntropy loss.
        model_kwargs.update({
            'in_channels': embedding_dim,
            'edge_dim': embedding_dim,
            'node_encoder': nn.Linear(1, embedding_dim),
            'edge_encoder': nn.Linear(7, embedding_dim),
            'num_pred_heads': dataset.num_classes
        })
    elif dataset_query == 'ogbg-code2':
        # Edge-less: no edge_dim / edge_encoder. `num_pred_heads=None` makes the backbone return
        # the pooled graph embedding, which the Code2Head wrapper turns into the sequence head.
        model_kwargs.update({
            'in_channels': embedding_dim,
            'node_encoder': models.ASTNodeEncoder(embedding_dim, num_nodetypes, num_nodeattributes, max_depth=20),
            'num_pred_heads': None
        })
    elif dataset_query in ['EXP', 'CEXP']:
        # Edge-less: no edge_dim / edge_encoder. The single node-type column takes values {0, 1}, so
        # the encoder has two embeddings over one feature; the head has two classes (binary label).
        model_kwargs.update({
            'in_channels': embedding_dim,
            'node_encoder': models.Encoder(2, embedding_dim=embedding_dim, num_features=1),
            'num_pred_heads': 2
        })
    elif dataset_query in NODE_DATASETS:
        # Edge-less: no edge_dim / edge_encoder. `readout` is set here rather than left to the YAML
        # because configargparse stringifies the nested `model_args` mapping, so a `readout: null`
        # in a config arrives at the model as the STRING 'None' — which matches no branch of the
        # readout chain and would therefore look correct while being an accident. Setting it here
        # makes per-node output the resolver's decision, checked by the guard below.
        # Questions is binary and scored by ROC-AUC on a single logit (BCEWithLogitsLoss), so its
        # head is one output wide — `dataset.num_classes` (2) would build a two-logit CE head that
        # neither the loss nor the evaluator expects.
        model_kwargs.update({
            'in_channels': embedding_dim,
            'node_encoder': nn.Linear(dataset.num_features, embedding_dim),
            'num_pred_heads': 1 if dataset_query == 'Questions' else dataset.num_classes,
            'readout': None
        })

    # The one place the level contract is enforced, for every model and dataset. The readout chain
    # in each model has no `else`, so neither an unrecognized value nor a level mismatch raises on
    # its own: a graph-level config that loses its readout silently starts predicting per node, and
    # a node-level config that keeps one silently pools the whole graph into a single row. Both are
    # caught here, before any model is built. The two mismatches get separate messages because they
    # are opposite mistakes — one config says too little, the other too much.
    if config_readout not in READOUT_CHOICES:
        raise ValueError(f"Could not resolve readout '{config_readout}' among choices "
                         f"{READOUT_CHOICES}")
    if dataset_query in NODE_DATASETS and config_readout is not None:
        raise ValueError(f"Node-level dataset '{dataset_query}' predicts one row per node, so its "
                         f"config must not set a graph `readout`; got '{config_readout}'")
    if dataset_query not in NODE_DATASETS and config_readout is None:
        raise ValueError(f"Graph-level dataset '{dataset_query}' needs a graph `readout` to pool "
                         f"nodes into one row per graph; none was set (choices "
                         f"{READOUT_CHOICES[1:]})")

    # Load the model
    if model_query == 'RGNA':
        model = models.RGNA(**model_kwargs)
    elif model_query == 'DeeperGCN':
        model = models.DeeperGCN(**model_kwargs)
    elif model_query == 'EGC':
        model = models.EGC(**model_kwargs)
    elif model_query == 'GraphSAGE' or model_query == 'SAGE':
        model = models.GraphSAGE(**model_kwargs)
    elif model_query == 'GAT':
        model = models.GAT(**model_kwargs)
    elif model_query == 'GATv2':
        model = models.GATv2(**model_kwargs)
    elif model_query == 'GCN':
        model = models.GCN(**model_kwargs)
    elif model_query == 'GIN':
        model = models.GIN(**model_kwargs)
    elif model_query == 'GINE':
        model = models.GINE(**model_kwargs)
    elif model_query == 'PNA':
        model = models.PNA(deg=degree_histogram(train_dataset), **model_kwargs)
    elif model_query == 'DGN':
        model = models.DGN(deg=degree_histogram(train_dataset), **model_kwargs)
    elif model_query in ('GNN-VPA', 'VPA'):
        model = models.VPA(**model_kwargs)
    else:
        raise ValueError(f"Could not resolve dataset '{model_query}' among choices {model_choices}")

    # ogbg-code2: wrap any backbone with the per-position sequence head. The wrapper also carries
    # `idx2vocab`, which the training loop uses to detect the code2 task and decode predictions.
    if dataset_query == 'ogbg-code2':
        model = models.Code2Head(model, emb_dim=embedding_dim, max_seq_len=5,
                                  num_vocab=len(vocab2idx), idx2vocab=idx2vocab)

    return model, train_loader, val_loader, test_loader


def loss_resolver(query, **kwargs):
    if hasattr(nn, query):
        cls = getattr(nn, query)
        if callable(cls):
            return cls(**kwargs)
        else:
            raise ValueError(f"Could not resolve loss '{query}'")
    else:
        raise ValueError(f"Could not resolve loss '{query}'")


def evaluator_resolver(query, **kwargs):
    choices = {
        'OGBNodeEvaluator': OGBNodeEvaluator,
        'OGBGraphPropPredEvaluator': ogb.graphproppred.Evaluator,
        'ZINCEvaluator': ZINCEvaluator,
        'MultiTargetMAEEvaluator': MultiTargetMAEEvaluator,
        'MNISTEvaluator': MNISTEvaluator,
        'APEvaluator': APEvaluator,
        'AccuracyEvaluator': AccuracyEvaluator,
        'ROCAUCEvaluator': ROCAUCEvaluator,
        'MicroF1Evaluator': MicroF1Evaluator,
        'Code2Evaluator': Code2Evaluator,
    }

    if query not in choices:
        raise ValueError(f"Could not resolve evaluator '{query}' among choices {choices.keys()}")

    return choices[query](**kwargs)
