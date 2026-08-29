# TFTS: spatio-temporal and graph support — design and code change plan

Status: proposal / RFC
Target: `LongxingTan/Time-series-prediction` (tfts), master @ 73 commits
Author's goal: one API covering plain time series, spatio-temporal grids, and graph/entity-set
series, where adding a new structure or model is additive and local.

Reference workloads driving the design:
- `jerrywn121/TianChi_AIEarth` — SAConvLSTM, Conv-TT-LSTM, STTransformer on lat-lon ocean grids
- `kaggle.com/code/cpmpml/graph-transfomer` — edge-feature-biased attention over an entity set
- METR-LA / PEMS-BAY — the STGNN literature's default baselines (validation target)

---

# Part I — Design

## 1. Starting point

The current architecture is already the right shape. Four layers are cleanly separated:

```
data/ + features/     dataframe -> windows -> schema-typed features
contracts/            TimeSeriesBatch, BackboneCapabilities, TaskConfig, ModelOutput
models/               ~25 backbones, self-registering via @register_model
tasks/                TimeSeriesTaskModel = backbone + head + loss + typed output
```

Three existing mechanisms carry most of the weight:

| Mechanism | File | Why it matters |
|---|---|---|
| `TimeSeriesBatch` | `contracts/batch.py` | One named-tensor input for every task. One place to extend. |
| `BackboneCapabilities` / `ModelInputSpec` | `contracts/capabilities.py` | Declarative dispatch. A model declares what it eats; bad combos are refused at construction instead of crashing on shapes. |
| `BackboneAdapter.prepare_inputs` | `models/adapters.py` | Already checks `getattr(backbone, "adapt_batch", None)` — a per-model escape hatch. Spatial models plug in with **zero** adapter changes. |

Three findings that shape the proposal:

**(a) There is exactly one hard blocker.** `TimeSeriesBatch.__post_init__`:

```python
if self.past_values.shape.rank != 3:
    raise ValueError("past_values must have shape [batch, time, target]")
```

Rank 3 is baked into the contract. Grids are rank 5, node sets rank 4. Everything downstream is
rank-agnostic or nearly so.

**(b) `GraphConv` and `GraphAttention` already exist** in `layers/graph_layer.py`, are exported from
`tfts.layers`, and are tested — but nothing consumes them. No batch field for adjacency, no
capability flag, no model, no data path. The gap is not "write GNN layers"; it is "connect structure
to the contract".

**(c) `group_cols` already is a node set.** `TimeSeriesSchema.group_cols` + `WindowIndexer._groups`
already model a panel of N series. Missing: (i) *co-sampled* windows — one batch element holding all
N series at the same timestamps, and (ii) a topology object over those N.

## 2. Core idea

Do not add a parallel "spatio-temporal" model family. Add **one axis and one operator abstraction**.

```
plain series   [B, T, C]
node set       [B, T, N, C]       + topology over N
grid           [B, T, H, W, C]    + geometry over (H, W)
```

A grid is a graph with fixed implicit local neighborhood; a graph is a grid with irregular topology.
Both are: *a time axis, plus a set axis, plus a rule for exchanging information across the set axis.*

So the modeling primitive is not "an ST model", it is:

```
SpatioTemporalBlock = temporal_mixer  x  spatial_mixer  x  interleaving order
```

Nearly every published architecture is a point in that product space:

| Architecture | temporal mixer | spatial mixer | order |
|---|---|---|---|
| STGCN | gated 1D conv | Chebyshev GCN | T-S-T |
| Graph WaveNet | dilated causal conv | diffusion conv + adaptive adjacency | T-S per layer |
| STTransformer / TimeSformer | time attention | space attention | T then S ("divided") |
| ConvLSTM / SAConvLSTM | conv recurrence | 2D conv kernel (implicit) | fused |
| Graph Transformer (NFL) | none / per-frame | edge-biased attention | S only |
| **Every current tfts model** | any | **identity** | T only |

That last row is why this is additive rather than a rewrite: every existing backbone is already a
valid ST model with a null spatial mixer.

## 3. Design decisions, with rationale

### D1 — Compose structure, don't widen the batch

One new field on `TimeSeriesBatch`, holding a frozen structure object. Not ten optional fields
(`adjacency`, `edge_index`, `node_mask`, `grid_shape`, …), because `from_inputs` validation and
`as_dict()` degrade fast and every future structure type widens the contract again.

```python
class SpatialLayout(str, Enum):
    NONE  = "none"    # [B, T, C]        today's behaviour, the default
    NODES = "nodes"   # [B, T, N, C]
    GRID  = "grid"    # [B, T, H, W, C]
```

`GraphStructure` carries adjacency / edge_index / edge_features / node_features / node_coordinates /
node_mask / node_ids. `GridStructure` carries height / width / coordinates / valid_mask /
periodic_axes.

Two details that are easy to get wrong:

- **Mask polarity.** `batch.py` documents one convention: `True`/`1` means observed or valid. Reuse
  it verbatim for `node_mask` and `valid_mask`. Do not introduce an inverted "padding" mask.
- **`periodic_axes`.** Global lat-lon grids wrap in longitude. A conv that zero-pads the dateline is
  quietly wrong for ENSO. Cheap to declare, expensive to discover later.

### D2 — Layout-driven rank check, rank 3 stays the default

```python
_EXPECTED_RANK = {NONE: 3, NODES: 4, GRID: 5}
```

`structure is None` -> rank 3 required -> byte-for-byte today's behaviour.

### D3 — Extend `ModelInputSpec`; gate at construction, not in a matmul

New flags: `accepted_layouts`, `requires_structure`, `supports_dynamic_graph`,
`supports_edge_features`, `supports_variable_set_size`. All defaults preserve current semantics, so
every existing `@register_model` call site is untouched.

This is what makes the system *feel* easy rather than merely be possible. Today a mismatch surfaces
as a broadcast error deep inside Keras. With this:

```
ValueError: 'stgcn' requires a GraphStructure but the batch provided none.
            Build one with tfts.structure.from_knn(coords, k=8).
```

### D4 — `spatial_strategy` makes all 25 existing models work on graph data immediately

```python
AutoModelForForecasting.from_config(config, spatial_strategy="per_node")
#   "raise"     default. clear error.
#   "per_node"  FoldSpatialToBatch: [B,T,N,C] -> [B*N,T,C]. channel-independent, no cross-node info.
#   "flatten"   [B,T,N*C]. classic multivariate. breaks if N varies.
```

`per_node` is not a consolation prize — channel-independent PatchTST/DLinear are strong traffic
baselines. Most of the payoff lands in Phase 0, before a single new model exists.

### D5 — Output *geometry* is a task-config knob, not a new `TaskType`

Task type is *what question*; layout is *what shape*. Multiplying them takes `_TASK_MODEL_SPECS`
from 4 entries to 12 for nothing. Instead `ForecastTaskConfig` gains
`output_geometry ∈ {same_as_input, reduced, subset, set_level}` plus `spatial_reduction` and
`region_mask`, which yields exactly one genuinely reusable new head:

```python
class SpatialPoolingHead(BaseHead):
    """Reduce the set axis to a scalar series under an optional region mask."""
```

For ENSO the target *is* a masked spatial average, so the head is the physics. The same head serves
network-total traffic volume, chain-level retail demand, and grid load. `spatial_reduction="sum"`
also gives hierarchical/coherent forecasting nearly free (aggregate = sum over child nodes) — worth
noting as future work, not building now.

### D6 — Topology construction lives outside `layers/`

Building a graph is data preparation, not modeling, and must be unit-testable without TensorFlow
graph mode. `tfts/structure/` holds builders (knn, radius, correlation, grid, hierarchy) and
transforms (self-loops, symmetric/random-walk normalization, Laplacian, Chebyshev basis, dual random
walk). `AdaptiveAdjacency` (`A = softmax(relu(E1 @ E2ᵀ))`) is a *trainable layer* and stays in
`layers/`. Blurring that line is how these packages rot.

### D7 — The graph transformer biases attention logits; it does not multiply by adjacency

```python
scores  = q @ tf.transpose(k) / sqrt(d)        # [B, H, N, N]
scores += self.edge_proj(edge_features)        # [B, N, N, F] -> [B, H, N, N]
scores += (1.0 - node_mask) * -1e9
attn    = tf.nn.softmax(scores, axis=-1)
```

This subsumes hard adjacency (one-hot connected/not) and continuous geometry (relative distance,
bearing, velocity delta) in one layer. For player tracking, entity sets, and irregular sensor
networks it is strictly more expressive than `GraphConv`.

## 4. How the reference workloads land

**Current tfts (unchanged).** `structure=None`, rank 3, `SpatialLayout.NONE`. Every existing test
passes untouched.

**TianChi ENSO.** Grid of SST/T300/Ua/Va over 12 months -> Nino3.4 index for 24 months.

```python
values, grid = tfts.data.from_xarray(ds, value_vars=["sst", "t300", "ua", "va"])
# values: [B, 12, 24, 72, 4]   grid: GridStructure(valid_mask=ocean, periodic_axes=("width",))

model = AutoModelForForecasting.from_config(
    AutoConfig.for_model("st_transformer"),
    prediction_length=24,
    output_geometry="reduced",
    spatial_reduction="masked_mean",
    region_mask="nino34",
)
```

**Kaggle graph transformer (NFL).** Nodes are players, edges are pairwise geometry, node count
varies.

```python
structure = GraphStructure(
    num_nodes=max_players,
    edge_features=pairwise,   # [B, N, N, F] continuous, not binary adjacency
    node_mask=present,        # [B, N] padded to max_players
)
model = AutoModelForForecasting.from_config(
    AutoConfig.for_model("graph_transformer"),
    prediction_length=1, output_geometry="same_as_input",
)
```

Needs `supports_edge_features=True`, `supports_variable_set_size=True`, and pad+mask rather than
`RaggedTensor` (Keras `build`, `tf.function` retracing, and TF Serving signatures all handle padded
dense far better).

**METR-LA (validation).** 207 sensors, road-network adjacency.

```python
structure = tfts.structure.from_knn(sensor_coords, k=8)
structure = tfts.structure.symmetric_normalize(structure)
# then "stgcn", "graph_wavenet", or any existing backbone with spatial_strategy="per_node"
```

## 5. Compatibility rules (state these in every PR description)

The repo's own `.ai/review-rules.md` flags backward-incompatible changes hard, so:

1. `structure` is the only new `TimeSeriesBatch` field; defaults to `None`.
2. Rank 3 remains the only accepted rank when `structure is None`.
3. `ModelInputSpec` gains fields whose defaults match today's behaviour.
4. **No numerical change to any existing model's output** — no checkpoint invalidation.
5. `TimeSeriesBatch.from_inputs` still rejects positional tuples. Structure arrives named.
6. New models register with `tier="experimental"`.
7. Tests are unittest-style and discoverable; no pytest fixtures or markers.

---

# Part II — Code change plan

## 6. Ground rules

- `make style` (Black, isort, Flake8, pre-commit) and `make test` before every PR; `make docs` when
  docs change.
- Per `.ai/AGENTS.md`: open or claim an issue first, and run the duplicate-work checks
  (`gh issue view`, `gh pr list --state open --search ...`) before drafting a PR.
- One reviewable concern per PR. Every PR below is independently mergeable and independently useful.
- **Naming collision to avoid:** `tests/test_contracts.py` is a flat module. Do **not** create a
  `tests/test_contracts/` package — under `unittest discover` the two collide. New test packages get
  fresh names (`tests/test_structure/`) and an `__init__.py`, matching `tests/test_data/`,
  `tests/test_features/`, etc.
- **No registry edit is needed for new models.** `registry._load_builtin_models` walks
  `pkgutil.iter_modules(tfts.models.__path__)` and skips only `_NON_MODEL_MODULES =
  {"auto_config", "auto_model", "base", "registry"}`. Dropping `tfts/models/stgcn.py` with a
  `@register_model` decorator is sufficient. New *non-model* helper modules under `tfts/models/`
  must be added to `_NON_MODEL_MODULES` or they will be imported as models — `adapters.py`,
  `registry.py` aside, note that `adapters` is currently **not** in that set, so keep new helpers out
  of `tfts/models/` entirely and put them in `tfts/layers/` or `tfts/structure/`.

## 7. Touch map

| Path | PR | Action |
|---|---|---|
| `tfts/contracts/structure.py` | 1 | **new** |
| `tfts/contracts/batch.py` | 1 | modify (1 field, rank check, 4 properties) |
| `tfts/contracts/__init__.py` | 1 | modify (exports) |
| `tfts/__init__.py` | 1, 3 | modify (exports) |
| `tfts/contracts/capabilities.py` | 2 | modify (`InputLayout` + 5 `ModelInputSpec` fields) |
| `tfts/layers/fold_layer.py` | 2 | **new** |
| `tfts/models/registry.py` | 2 | modify (`as_dict`, `check_batch_support`) |
| `tfts/models/auto_model.py` | 2 | modify (`spatial_strategy`) |
| `tfts/models/adapters.py` | 2 | modify (pass structure to `adapt_batch`) |
| `tfts/tasks/base.py` | 2 | modify (`normalize_batch` validates structure) |
| `tfts/structure/{__init__,builders,transforms,registry}.py` | 3 | **new** |
| `tfts/layers/graph_layer.py` | 4 | modify (add 4 layers) |
| `tfts/layers/st_block.py` | 4 | **new** |
| `tfts/layers/mixer_registry.py` | 4 | **new** |
| `tfts/models/stgcn.py` | 5 | **new** |
| `tfts/contracts/task.py` | 6 | modify (geometry knobs) |
| `tfts/tasks/auto_task.py` | 6 | modify (`SpatialPoolingHead`) |
| `tfts/tasks/task_models.py` | 6 | modify (wire head) |
| `tfts/data/windowing.py` | 7 | modify (`co_sample`) |
| `tfts/data/panel.py` | 7 | **new** |
| `tfts/features/norm.py` | 7 | modify (`scope`, N-d support) |
| `tfts/layers/spatial_layer.py` | 8 | **new** |
| `tfts/data/xarray_io.py` | 8 | **new** |
| `tfts/models/{convlstm,sa_convlstm,st_transformer}.py` | 8 | **new** |
| `tfts/models/graph_transformer.py` | 9 | **new** |
| `benchmark/datasets.py`, `benchmark/registry.py` | 10 | modify |
| `tfts/trainer.py`, `tfts/training/*`, `tfts/generation/*`, `tfts/losses/*` | — | **untouched** |

That last row is the design's own acceptance test: the trainer, the generation engine, and the loss
library should need no changes at all.

---

## PR 1 — Structure contracts

**Concern:** give the codebase a vocabulary for spatial structure. No behaviour change.

### 1.1 New: `tfts/contracts/structure.py`

```python
"""Spatial structure attached to a time-series batch."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, fields
from enum import Enum
from typing import Any, Dict, Mapping, Optional, Tuple

import tensorflow as tf


class SpatialLayout(str, Enum):
    NONE = "none"     # [B, T, C]
    NODES = "nodes"   # [B, T, N, C]
    GRID = "grid"     # [B, T, H, W, C]

    @classmethod
    def normalize(cls, value):
        if isinstance(value, cls):
            return value
        return cls(str(value).lower())


EXPECTED_RANK: Mapping[SpatialLayout, int] = {
    SpatialLayout.NONE: 3,
    SpatialLayout.NODES: 4,
    SpatialLayout.GRID: 5,
}


@dataclass(frozen=True)
class SpatialStructure(ABC):
    """Immutable description of the set axis in ``past_values``.

    Masks follow the one TFTS convention: ``True``/``1`` means valid or observed.
    """

    @property
    @abstractmethod
    def layout(self) -> SpatialLayout: ...

    @property
    @abstractmethod
    def spatial_shape(self) -> Tuple[int, ...]: ...

    @property
    def set_size(self) -> int:
        size = 1
        for dim in self.spatial_shape:
            size *= dim
        return size

    @abstractmethod
    def validate(self, values: tf.Tensor) -> None:
        """Raise if ``values`` does not match this structure."""

    # --- wire format: tf.data wants flat tensor dicts, not nested dataclasses ---
    def to_flat_dict(self, prefix: str = "structure.") -> Dict[str, Any]:
        return {
            prefix + f.name: getattr(self, f.name)
            for f in fields(self)
            if getattr(self, f.name) is not None
        }

    @classmethod
    def from_flat_dict(cls, values: Mapping[str, Any], prefix: str = "structure."):
        kwargs = {k[len(prefix):]: v for k, v in values.items() if k.startswith(prefix)}
        return cls(**kwargs)


@dataclass(frozen=True)
class GraphStructure(SpatialStructure):
    num_nodes: int = 0
    adjacency: Optional[tf.Tensor] = None        # [N,N] | [B,N,N] | [B,T,N,N]
    edge_index: Optional[tf.Tensor] = None       # [2,E] | [B,2,E]
    edge_weight: Optional[tf.Tensor] = None      # [E]   | [B,E]
    edge_features: Optional[tf.Tensor] = None    # [B,N,N,F] dense | [B,E,F] sparse
    node_features: Optional[tf.Tensor] = None    # [B,N,F] static covariates
    node_coordinates: Optional[tf.Tensor] = None # [B,N,D]
    node_mask: Optional[tf.Tensor] = None        # [B,N] True = real node
    node_ids: Tuple[str, ...] = ()               # lineage back to group_cols values

    @property
    def layout(self):
        return SpatialLayout.NODES

    @property
    def spatial_shape(self):
        return (int(self.num_nodes),)

    @property
    def is_shared(self):     # one topology for the whole batch
        return self.adjacency is not None and self.adjacency.shape.rank == 2

    @property
    def is_dynamic(self):    # adjacency carries a time axis
        return self.adjacency is not None and self.adjacency.shape.rank == 4

    def validate(self, values):
        if values.shape.rank != EXPECTED_RANK[self.layout]:
            raise ValueError("nodes layout expects rank-4 past_values [batch, time, node, feature]")
        node_dim = values.shape[2]
        if node_dim is not None and self.num_nodes and node_dim != self.num_nodes:
            raise ValueError(
                f"past_values has {node_dim} nodes but the structure declares {self.num_nodes}"
            )
        if self.adjacency is not None and self.adjacency.shape.rank not in (2, 3, 4):
            raise ValueError("adjacency must be [N,N], [batch,N,N], or [batch,time,N,N]")
        if self.edge_features is not None and self.edge_features.shape.rank not in (3, 4):
            raise ValueError("edge_features must be [batch,E,F] or [batch,N,N,F]")


@dataclass(frozen=True)
class GridStructure(SpatialStructure):
    height: int = 0
    width: int = 0
    coordinates: Optional[tf.Tensor] = None   # [H,W,2] lat/lon
    valid_mask: Optional[tf.Tensor] = None    # [H,W] True = valid cell (ocean-only for ENSO)
    periodic_axes: Tuple[str, ...] = ()       # ("width",) -> circular pad the dateline

    @property
    def layout(self):
        return SpatialLayout.GRID

    @property
    def spatial_shape(self):
        return (int(self.height), int(self.width))

    def validate(self, values):
        if values.shape.rank != EXPECTED_RANK[self.layout]:
            raise ValueError("grid layout expects rank-5 past_values [batch, time, h, w, feature]")
        for axis, expected, name in ((2, self.height, "height"), (3, self.width, "width")):
            actual = values.shape[axis]
            if actual is not None and expected and actual != expected:
                raise ValueError(f"past_values {name}={actual} but structure declares {expected}")
        for axis in self.periodic_axes:
            if axis not in {"height", "width"}:
                raise ValueError("periodic_axes entries must be 'height' or 'width'")
```

### 1.2 Modify: `tfts/contracts/batch.py`

Three edits.

**(a)** add the field, keeping it last so positional construction is unaffected:

```python
    metadata: Optional[Mapping[str, Any]] = None
    structure: Optional["SpatialStructure"] = None    # NEW
```

**(b)** replace the hard rank check in `__post_init__`:

```python
-        if self.past_values.shape.rank != 3:
-            raise ValueError("past_values must have shape [batch, time, target]")
+        layout = self.layout
+        expected = EXPECTED_RANK[layout]
+        if self.past_values.shape.rank != expected:
+            raise ValueError(
+                "%s layout expects rank-%d past_values, got rank %d"
+                % (layout.value, expected, self.past_values.shape.rank)
+            )
+        if self.structure is not None:
+            self.structure.validate(self.past_values)
```

Note `structure` must be excluded from the `tf.convert_to_tensor` loop over optional fields — it is
a dataclass, not a tensor.

**(c)** add derived properties so heads and losses stop hardcoding axis positions:

```python
    @property
    def layout(self) -> SpatialLayout:
        return self.structure.layout if self.structure is not None else SpatialLayout.NONE

    @property
    def spatial_shape(self) -> Tuple[int, ...]:
        return self.structure.spatial_shape if self.structure is not None else ()

    @property
    def spatial_axes(self) -> Tuple[int, ...]:
        return tuple(range(2, 2 + len(self.spatial_shape)))

    def flatten_spatial(self) -> "TimeSeriesBatch":
        """[B,T,*S,C] -> [B,T,prod(S),C]; identity for the NONE layout."""
```

**`validate_for` tweak.** Its temporal checks assert `past_time_features` is rank 3. Covariates like
"day of week" are shared across the set axis, so accept rank 3 *or* rank `3 + len(spatial_shape)`
and broadcast the former. Document the rule in the docstring — this ambiguity is the most likely
source of user bug reports.

### 1.3 Modify: `tfts/contracts/__init__.py` and `tfts/__init__.py`

Add `GraphStructure`, `GridStructure`, `SpatialLayout`, `SpatialStructure` to both import blocks and
both `__all__` lists (keeping alphabetical order — isort and the existing style enforce it).

### 1.4 Tests: `tests/test_structure/__init__.py`, `tests/test_structure/test_batch_structure.py`

- rank-3 batch with `structure=None` behaves exactly as before (regression guard)
- rank-4 + `GraphStructure(num_nodes=N)` constructs; `num_nodes` mismatch raises
- rank-5 + `GridStructure(h, w)` constructs; height/width mismatch raises
- rank-3 + `GraphStructure` raises; rank-4 + `structure=None` raises
- `to_flat_dict` / `from_flat_dict` round-trips
- `spatial_axes` is `()`, `(2,)`, `(2, 3)` for the three layouts
- mask polarity: `node_mask` / `valid_mask` documented as True = valid, asserted in a docstring test

**Done when:** `make test` passes unchanged, plus the new module. No file outside `contracts/` and
the two `__init__.py` files is modified.

---

## PR 2 — Capability gating and spatial folding

**Concern:** make every existing backbone usable on spatial batches, and make mismatches fail with a
sentence instead of a stack trace.

### 2.1 Modify: `tfts/contracts/capabilities.py`

```python
 class InputLayout(str, Enum):
     SEQUENCE = "sequence"
     TABULAR = "tabular"
+    GRID = "grid"
+    GRAPH = "graph"


 @dataclass(frozen=True)
 class ModelInputSpec:
     layout: InputLayout = InputLayout.SEQUENCE
     accepted_roles: FrozenSet[str] = frozenset({"observed_past"})
     ...
+    accepted_layouts: FrozenSet[SpatialLayout] = frozenset({SpatialLayout.NONE})
+    requires_structure: bool = False
+    supports_dynamic_graph: bool = False
+    supports_edge_features: bool = False
+    supports_variable_set_size: bool = False
```

`__post_init__` gains normalization mirroring the existing pattern
(`object.__setattr__(self, "accepted_layouts", frozenset(SpatialLayout.normalize(v) for v in ...))`)
plus two consistency checks:

- `requires_structure=True` with `accepted_layouts == {NONE}` is a contradiction -> raise
- `supports_dynamic_graph` or `supports_edge_features` without `NODES` in `accepted_layouts` -> raise

### 2.2 Modify: `tfts/models/registry.py`

Extend `ModelMetadata.as_dict()`'s `input_spec` block with the five new fields (sorted lists for the
frozensets, to keep the dict JSON-stable), and add one public helper:

```python
def check_batch_support(model_name: str, batch) -> None:
    """Raise a directive error if a batch's structure is unusable by a backbone."""
    spec = get_model_capabilities(model_name).input_spec
    if batch.layout not in spec.accepted_layouts:
        raise ValueError(
            f"{model_name!r} accepts layouts {sorted(l.value for l in spec.accepted_layouts)} "
            f"but the batch is {batch.layout.value}. Pass spatial_strategy='per_node' to run "
            f"{model_name!r} independently per node, or choose a spatial model: "
            f"{list_models(tag='spatiotemporal')}"
        )
    if spec.requires_structure and batch.structure is None:
        raise ValueError(
            f"{model_name!r} requires a spatial structure but the batch provided none. "
            f"Build one with tfts.structure.from_knn(coords, k=8)."
        )
    structure = batch.structure
    if structure is not None and getattr(structure, "is_dynamic", False) and not spec.supports_dynamic_graph:
        raise ValueError(f"{model_name!r} does not support a time-varying adjacency")
    if (
        structure is not None
        and getattr(structure, "edge_features", None) is not None
        and not spec.supports_edge_features
    ):
        raise ValueError(f"{model_name!r} ignores edge_features; use 'graph_transformer' instead")
```

Also extend `list_supported_tasks` only if a spatial backbone's port set differs — it derives tasks
from `output_ports`, which is layout-independent, so **no change expected**. Verify with a test
rather than assuming.

### 2.3 New: `tfts/layers/fold_layer.py`

Pure reshape, no weights, no config beyond the layout. This is the file that makes `per_node` work.

```python
"""Reshapes between the set axis and the batch/feature axes. No trainable state."""

import tensorflow as tf


class FoldSpatialToBatch(tf.keras.layers.Layer):
    """[B, T, *S, C] -> [B * prod(S), T, C]. Lets any temporal backbone run per set element."""

    def call(self, inputs):
        rank = inputs.shape.rank
        if rank == 3:
            return inputs
        shape = tf.shape(inputs)
        # [B, T, S1..Sk, C] -> [B, S1..Sk, T, C]
        perm = [0] + list(range(2, rank - 1)) + [1, rank - 1]
        moved = tf.transpose(inputs, perm)
        return tf.reshape(moved, [-1, shape[1], shape[rank - 1]])


class UnfoldBatchToSpatial(tf.keras.layers.Layer):
    """Inverse of FoldSpatialToBatch. Time length may differ (context -> horizon)."""

    def __init__(self, spatial_shape, **kwargs):
        super().__init__(**kwargs)
        self.spatial_shape = tuple(int(dim) for dim in spatial_shape)

    def call(self, inputs, batch_size=None):
        if not self.spatial_shape:
            return inputs
        shape = tf.shape(inputs)
        batch_size = batch_size if batch_size is not None else shape[0] // int(
            tf.reduce_prod(self.spatial_shape)
        )
        target = tf.concat([[batch_size], list(self.spatial_shape), [shape[1], shape[2]]], axis=0)
        restored = tf.reshape(inputs, target)
        k = len(self.spatial_shape)
        # [B, S1..Sk, T, C] -> [B, T, S1..Sk, C]
        perm = [0, k + 1] + list(range(1, k + 1)) + [k + 2]
        return tf.transpose(restored, perm)


class FoldSpatialToFeature(tf.keras.layers.Layer):
    """[B, T, *S, C] -> [B, T, prod(S) * C]. Classic multivariate; fixed set size only."""


class FoldTimeToBatch(tf.keras.layers.Layer):
    """[B, T, *S, C] -> [B * T, *S, C]. For per-timestep spatial mixing. Plain reshape."""
```

`get_config` on `UnfoldBatchToSpatial` must serialize `spatial_shape` — it is the only stateful bit
and `save_pretrained` will need it.

### 2.4 Modify: `tfts/models/adapters.py`

`prepare_inputs` currently drops everything but `past_values` / `encoder_feature` /
`decoder_feature`. Two edits:

```python
     def prepare_inputs(self, batch):
         adapt_batch = getattr(self.backbone, "adapt_batch", None)
         if adapt_batch is not None:
             return adapt_batch(batch)          # unchanged: spatial models take the whole batch
+        if batch.structure is not None:
+            raise ValueError(
+                "%s has no adapt_batch hook and cannot consume a %s structure"
+                % (self.model_type, batch.layout.value)
+            )
```

and in `forward`, thread the strategy wrapper (see 2.5) before the flat path. Keeping the raise here
means a spatial batch can never silently lose its structure.

### 2.5 Modify: `tfts/models/auto_model.py`

`build_task_model` and every `from_config` gain `spatial_strategy: str = "raise"`, passed through to
the task model, which wraps the adapter:

```python
def build_task_model(config, task_config, model_kwargs=None, spatial_strategy="raise"):
    ...
    return model_class(backbone, task_config, capabilities,
                       spatial_strategy=spatial_strategy, **(model_kwargs or {}))
```

`TimeSeriesTaskModel.__init__` stores it and, when the batch layout is not accepted and the strategy
is `per_node` / `flatten`, inserts `FoldSpatialToBatch` before the adapter and
`UnfoldBatchToSpatial` after the head. Log the fallback once via `logger.warning` — silent reshaping
of user data is the failure mode to avoid.

Serialization: `spatial_strategy` must land in `TimeSeriesTaskModel.get_config()` alongside
`backbone_config` and `task_config`, or `from_config` restores a different model than was saved.

### 2.6 Modify: `tfts/tasks/base.py`

```python
     def normalize_batch(self, inputs):
         batch = TimeSeriesBatch.from_inputs(inputs)
         batch.validate_for(self.task_name)
+        check_batch_support(self.backbone_config.model_type, batch)   # unless a fold is active
         return batch
```

### 2.7 Tests

- `tests/test_layers/test_fold_layer.py` — fold→unfold is identity for NONE/NODES/GRID; dynamic
  batch size (`None` leading dim) works under `tf.function`; `get_config` round-trips
- `tests/test_models/test_spatial_strategy.py` — an existing flat model (`dlinear`) + a rank-4 batch:
  `raise` errors with a message naming `spatial_strategy`; `per_node` produces `[B, H, N, 1]`;
  `flatten` produces `[B, H, 1]`; per-node output for node *i* equals the model run on node *i*
  alone (this is the correctness test that matters)
- extend `tests/test_models/test_auto_model.py` and `tests/test_contracts.py` for the new capability
  fields and `check_batch_support` messages

**Done when:** every one of the ~25 registered models trains on a synthetic 8-node graph batch under
`spatial_strategy="per_node"`. Write that as a parametrized loop over `list_models()` — it is the
single highest-value test in this plan.

---

## PR 3 — `tfts/structure/`: topology builders

**Concern:** turn coordinates, correlations, or an explicit matrix into a `GraphStructure`. Pure
NumPy, no TensorFlow graph mode, fast tests.

### 3.1 New files

```
tfts/structure/__init__.py     re-exports; registry wiring
tfts/structure/builders.py
tfts/structure/transforms.py
tfts/structure/registry.py     @register_structure_builder("knn", ...)
```

`builders.py`:

| Function | Signature | Notes |
|---|---|---|
| `from_adjacency` | `(matrix, node_ids=None)` | explicit `[N,N]`; validates square, non-negative |
| `from_knn` | `(coords, k, sigma=None, symmetric=True)` | Gaussian kernel `exp(-d²/σ²)`; σ defaults to the std of retained distances (the METR-LA convention) |
| `from_radius` | `(coords, radius, sigma=None)` | thresholded distance |
| `from_correlation` | `(values, threshold=0.3, method="pearson")` | data-driven; no coordinates needed |
| `from_grid` | `(height, width, connectivity=4, periodic_axes=())` | grid -> graph |
| `from_hierarchy` | `(parent_map)` | store -> region -> chain |

`transforms.py`: `add_self_loops`, `symmetric_normalize` (`D^-1/2 A D^-1/2`),
`random_walk_normalize` (`D^-1 A`), `laplacian(normalized=True)`, `chebyshev_basis(A, k)`,
`dual_random_walk` (Graph WaveNet's forward/backward pair). Each takes and returns a
`GraphStructure` via `dataclasses.replace`, so they compose.

Geodesic distance matters for `from_knn` on lat-lon coordinates — offer `metric="euclidean" |
"haversine"` and default to haversine when coordinates look like degrees. Getting this wrong silently
distorts topology near the poles.

### 3.2 Tests: `tests/test_structure/test_builders.py`, `test_transforms.py`

- `from_knn(coords, k)` gives exactly `k` non-zero off-diagonal entries per row before symmetrization
- `symmetric_normalize` produces row sums ≤ 1 and a symmetric matrix; eigenvalues in `[0, 2]` for the
  normalized Laplacian
- `chebyshev_basis(A, 1)` equals the scaled Laplacian (analytic identity)
- `from_grid(4, 4, connectivity=4)` has degree 2 at corners, 3 at edges, 4 inside
- `from_grid(..., periodic_axes=("width",))` gives every node degree 4
- `from_hierarchy` is acyclic

**Done when:** the whole module tests in under a second with no TF session.

---

## PR 4 — `SpatioTemporalBlock` and the mixer registries

**Concern:** the composable primitive. Still no new models.

### 4.1 Modify: `tfts/layers/graph_layer.py`

Add alongside the existing `GraphConv` / `GraphAttention`, matching their constructor style
(`activations.get`, `initializers.get`, full `get_config`):

- `ChebConv(units, k)` — Chebyshev polynomial GCN (STGCN's spatial mixer)
- `DiffusionConv(units, k, bidirectional=True)` — DCRNN / Graph WaveNet diffusion
- `AdaptiveAdjacency(num_nodes, embed_dim)` — trainable `softmax(relu(E1 @ E2ᵀ))`, no input topology
- `GraphTransformerLayer(units, num_heads, edge_dim=None)` — attention logits biased by projected
  edge features, node-mask aware (see D7)

All four take `(features, structure)` rather than `(features, adjacency)`, so they can read
`edge_features` / `node_mask` when present. Keep `GraphConv` and `GraphAttention`'s existing
`(features, adjacency)` tuple signature intact — public API, already tested.

### 4.2 New: `tfts/layers/mixer_registry.py`

```python
@register_temporal_mixer("dilated_conv", accepts_causal=True)
@register_spatial_mixer("gcn", accepted_layouts={SpatialLayout.NODES}, needs_structure=True)
```

Same shape as `models/registry.py`: a module-level `OrderedDict`, a decorator, `list_*` and `get_*`
accessors, and duplicate-name rejection that tolerates module reloads. Put it in `layers/`, **not**
`models/`, so `registry._load_builtin_models` does not try to import it as a model.

### 4.3 New: `tfts/layers/st_block.py`

```python
class SpatioTemporalBlock(tf.keras.layers.Layer):
    """One interleaved temporal/spatial mixing step over [B, T, *S, C]."""

    def __init__(self, temporal_mixer, spatial_mixer, order="TS",
                 residual=True, norm="layer", dropout=0.0, **kwargs):
        ...

    def call(self, inputs, structure=None, training=None):
        x = inputs
        for stage in self.order:                    # "TS" | "ST" | "TST" | "parallel"
            residual = x
            if stage == "T":
                folded = self.fold_spatial(x)                     # [B*prod(S), T, C]
                folded = self.temporal_mixer(folded, training=training)
                x = self.unfold_spatial(folded, batch_size=tf.shape(inputs)[0])
            else:
                folded = self.fold_time(x)                        # [B*T, *S, C]
                folded = self.spatial_mixer(folded, structure, training=training)
                x = self.unfold_time(folded, batch_size=tf.shape(inputs)[0])
            if self.residual:
                x = self.norm(x + residual)
        return x
```

`structure=None` must be a supported path — the block then degenerates to the temporal mixer alone,
which is what makes it usable inside existing flat models too.

### 4.4 Tests: `tests/test_layers/test_st_block.py`

- shape preservation for all four orders, both layouts
- `structure=None` path equals the bare temporal mixer applied directly
- residual + norm are actually applied (weight count assertion)
- `get_config` / `from_config` round-trip with registry-named mixers
- **the golden test:** `from_grid(4, 4, connectivity=4)` + `GraphConv` has the same receptive field
  after `k` hops as a `(2k+1)`-wide 2D conv. This is the regression test for the unified abstraction
  and is worth writing even though nothing in production needs it.

---

## PR 5 — First graph model: STGCN

**Concern:** prove the extension point. One new file, one decorator, no edits elsewhere.

### 5.1 New: `tfts/models/stgcn.py`

```python
class STGCNConfig(CommonConfig):
    model_type = "stgcn"

    def __init__(self, num_nodes=None, cheb_k=3, temporal_kernel=3,
                 num_blocks=2, hidden_size=64, dropout=0.1, **kwargs):
        ...

    def __post_init__(self):                        # picked up by BaseConfig.validate()
        if self.cheb_k < 1:
            raise ValueError("cheb_k must be >= 1")


@register_model(
    "stgcn",
    config=STGCNConfig,
    paper="https://arxiv.org/abs/1709.04875",
    tags=("graph", "spatiotemporal", "convolutional"),
    tier="experimental",
    capabilities=BackboneCapabilities(
        output_ports=frozenset({OutputPort.TEMPORAL_SEQUENCE, OutputPort.NATIVE_FORECAST}),
        forecast_modes=frozenset({ForecastMode.DIRECT}),
        input_spec=ModelInputSpec(
            layout=InputLayout.GRAPH,
            accepted_layouts=frozenset({SpatialLayout.NODES}),
            requires_structure=True,
        ),
    ),
)
class STGCN(BaseModel):
    def __init__(self, predict_sequence_length=1, config=None):
        config = config or STGCNConfig()
        super().__init__(predict_sequence_length=predict_sequence_length, config=config)
        self.blocks = [
            SpatioTemporalBlock(GatedTemporalConv(config.hidden_size, config.temporal_kernel),
                                ChebConv(config.hidden_size, config.cheb_k),
                                order="TST")
            for _ in range(config.num_blocks)
        ]
        self.projection = tf.keras.layers.Dense(1)

    def adapt_batch(self, batch):
        """The existing BackboneAdapter hook — no adapter changes needed."""
        return {"values": batch.past_values, "structure": batch.structure}

    def call(self, inputs, training=None, return_dict=False):
        values, structure = inputs["values"], inputs["structure"]
        x = values
        for block in self.blocks:
            x = block(x, structure=structure, training=training)
        ...
```

### 5.2 Tests: `tests/test_models/test_stgcn.py`

Mirror the existing `tests/test_models/test_*.py` shape, plus:

- construction with no structure raises the `check_batch_support` message
- `save_pretrained` / `from_pretrained` round-trip: **this is the risky one.** `BaseModel.build`
  already special-cases nested/dict `input_shape` for a TF 2.13 bug, and `adapt_batch` returns a dict
  containing a *dataclass*, not a tensor. Expect to add a `structure` -> flat-dict conversion at the
  adapter boundary, or to have `BaseModel.build` skip non-tensor entries when recording
  `config.input_shape`. **Budget real time here** — it is where this integration actually bites.
- static-graph binding: `model.bind_structure(structure)` attaches topology as a non-trainable
  constant serialized in the config, so a traffic model saves complete. Document the coupling: a
  bound model is tied to one sensor network and will not transfer.

---

## PR 6 — Output geometry and `SpatialPoolingHead`

### 6.1 Modify: `tfts/contracts/task.py`

```python
 @dataclass(frozen=True)
 class ForecastTaskConfig(TaskConfig):
     ...
+    output_geometry: str = "same_as_input"   # | "reduced" | "subset" | "set_level"
+    spatial_reduction: Optional[str] = None  # "mean" | "masked_mean" | "attention" | "sum"
+    region_mask: Optional[str] = None        # named mask resolved on the structure
```

`__post_init__` validates the enums and the cross-field rule: `output_geometry="reduced"` requires
`spatial_reduction`, and `region_mask` requires `spatial_reduction="masked_mean"`.

`ClassificationTaskConfig` gains `level: str = "series"` (`| "node" | "set"`).

**Serialization compatibility:** `TimeSeriesTaskModel.save_pretrained` writes
`asdict(task_config)` under `schema_version: 1`, and `task_config_from_dict` re-inflates via
`task_config_class(**values)`. New fields with defaults mean **old artifacts still load** and new
ones stay at schema 1. Add a test asserting a schema-1 JSON without the new keys still loads.

### 6.2 Modify: `tfts/tasks/auto_task.py`

```python
class SpatialPoolingHead(BaseHead):
    """Reduce the set axis of [B, H, *S, C] to [B, H, C] under an optional mask."""

    def __init__(self, reduction="mean", **kwargs):
        super().__init__(**kwargs)
        self.reduction = reduction

    def call(self, values, mask=None, **kwargs):
        axes = list(range(2, values.shape.rank - 1))
        if self.reduction == "sum":
            return tf.reduce_sum(values, axis=axes)
        if mask is None:
            return tf.reduce_mean(values, axis=axes)
        weights = tf.cast(mask, values.dtype)
        while weights.shape.rank < values.shape.rank:
            weights = tf.expand_dims(weights, 0) if weights.shape.rank < len(axes) + 1 \
                      else tf.expand_dims(weights, -1)
        return tf.math.divide_no_nan(
            tf.reduce_sum(values * weights, axis=axes),
            tf.reduce_sum(weights, axis=axes),
        )
```

The broadcasting loop deserves an explicit helper with its own test — `[H,W]`, `[B,N]`, and
`[B,T,N]` masks all have to line up against `[B,H,*S,C]`, and this is exactly where a silent
wrong-axis reduction would hide. Write the test with asymmetric H≠W so a transposition fails loudly.

Also add `NodeClassificationHead` (per-node logits, no pooling) for `level="node"`.

### 6.3 Modify: `tfts/tasks/task_models.py`

In `ForecastingModel.__init__`, after head selection, append the geometry head when
`output_geometry != "same_as_input"`. In `forward`, apply it to `output.predictions` before
constructing `ForecastOutput` — all three head branches (point, quantile, distribution) route through
the same call, so put it in one place rather than three.

Loss and metrics need no change: once geometry is applied, `predictions` is `[B, H, C]` and matches
`future_values` as before.

### 6.4 Tests: `tests/test_tasks/test_spatial_heads.py`

- `reduced` + `mean` on a `[2, 4, 6, 1]` batch gives `[2, 4, 1]`
- `masked_mean` with a mask selecting 2 of 6 nodes equals the mean of those 2 (analytic check)
- asymmetric grid `[2, 4, 3, 5, 1]` reduces correctly — catches transposed axes
- schema-1 task JSON without the new keys still loads
- `level="node"` classification gives `[B, N, num_labels]`

---

## PR 7 — Co-sampled panels and N-d normalization

### 7.1 Modify: `tfts/data/windowing.py`

`WindowSpec` gains `co_sample: bool = False`. When set, `WindowIndexer.build` emits one `Window` per
timestamp *across all groups* rather than per group, and `Window` gains an optional
`group_keys: Tuple[Tuple[Any, ...], ...]` recording node order. Node order must be deterministic and
recorded — it becomes `GraphStructure.node_ids` and must match the adjacency row order. A mismatch
here produces a model that trains fine and predicts nonsense, so validate it explicitly.

`co_sample=True` requires an aligned time index across groups. `_is_regular` already exists; extend
it to a cross-group alignment check that names the offending group and timestamp in the error.

### 7.2 New: `tfts/data/panel.py`

`PanelMaterializer` producing `[B, T, N, C]` plus a `GraphStructure`, alongside the existing
`SequenceMaterializer` / `TabularMaterializer` in `data/materializers.py`.

### 7.3 Modify: `tfts/features/norm.py`

`normalize()` currently accepts only 1-D/2-D arrays and a single `axis`. Spatial data needs:

```python
scope = "global" | "per_channel" | "per_node" | "per_cell"
```

with N-d support and stats shaped to broadcast. Per-cell climatology removal (raw SST -> anomaly) is
the standard preprocessing for ENSO-type problems, and per-node z-scoring is standard for traffic.
This is not cosmetic — it dominates architecture choice for accuracy, and it is the change most
likely to be skipped and then blamed on the model.

Keep the existing signature working: `scope` defaults to a value reproducing today's `axis`
behaviour, and `denormalize` must round-trip for every scope (property test over random shapes).

---

## PR 8 — Grid path: ConvLSTM, SAConvLSTM, STTransformer

New: `tfts/layers/spatial_layer.py` (`ConvLSTM2DCell` wrapper, `SelfAttentionMemory`,
`SpatialAttention`, `GeoPositionalEmbedding`, `PeriodicPad2D`), `tfts/data/xarray_io.py`
(`from_xarray`, lazy import), and three models. `pyproject.toml` gains an optional extra:

```toml
[project.optional-dependencies]
spatial = ["xarray>=0.17", "netcdf4>=1.5"]
```

`STTransformer` is divided space-time attention — i.e. `SpatioTemporalBlock(TimeAttention,
SpaceAttention, order="TS")` — so it should be a thin config over PR 4's block, not a new
architecture file. If it can't be, that's a signal the block abstraction is wrong; treat it as a
design check.

Example: `examples/run_enso.py`, validated against the existing
`LongxingTan/Data-competitions/tianchi-enso-prediction` results.

---

## PR 9 — Graph transformer and variable set size

`tfts/models/graph_transformer.py` with `supports_edge_features=True` and
`supports_variable_set_size=True`. The masking correctness test is the important one: padded nodes
must contribute exactly zero to any other node's output. Assert it numerically by padding a batch
with garbage values and checking outputs are bit-identical to the unpadded batch.

---

## PR 10 — Benchmarks

Register METR-LA, PEMS-BAY (graph) and an ENSO/CMIP subset (grid) in `benchmark/registry.py` via the
existing `DatasetRegistry.register_lazy` so the download is not triggered at import. Publish MAE /
RMSE / MAPE at horizons 3/6/12 against published STGCN and Graph WaveNet numbers. Without this the
graph support is unfalsifiable.

---

## 8. Open decisions, stated rather than deferred

**Dense vs sparse adjacency.** `[B,N,N]` is O(N²) — fine at N≈200–1000 (traffic, players,
ENSO-as-graph), fails at N≈100k. Implement dense first; give `GraphStructure` `.as_dense()` /
`.as_sparse()` so a `gather`/`segment_sum` path can slot in at Phase 4 without touching the
contract. Design for it now, don't build it now.

**Where a static graph lives.** Recommendation: `model.bind_structure()` for static topology
(serialized into config, model is self-contained), batch-carried for dynamic. Both go through
`GraphStructure` so layers never branch. The cost is that a bound model won't transfer to another
network — document it.

**Ragged vs padded.** Padded dense + `node_mask`. `RaggedTensor` interacts badly with Keras `build`,
`tf.function` retracing, and TF Serving signatures.

**5D and `BaseModel.build`.** The existing nested-`TensorShape` workaround plus a dataclass inside
`adapt_batch`'s return value is the highest-risk integration point in the plan. See PR 5.2.

**No PyG/DGL for TensorFlow.** Message passing gets written by hand. Build the ~6 operators the
reference workloads need (GCN, Cheb, diffusion, GAT, graph transformer, adaptive adjacency) and stop.
Do not grow a general GNN framework inside a forecasting library.

**Naming.** Don't rename the package. The README claim becomes: *time series, spatio-temporal grids,
and graphs — one API, one trainer, one registry.* Spatial support is a layout dimension of a time
series library, not a second library wearing the same name.

## 9. Sequencing summary

| Phase | PRs | Delivers |
|---|---|---|
| 0 | 1, 2 | Structure vocabulary + capability gating + all 25 existing models running per-node on graph data. Highest value per line. |
| 1 | 3, 4, 5, 7 | Real graph support: builders, composable block, STGCN, co-sampled panels. |
| 2 | 6, 8 | Grid support, spatial pooling, ENSO reproduction. |
| 3 | 9 | Edge-feature attention, entity sets, variable node counts. |
| 4 | 10 + follow-ups | Benchmarks, sparse scaling, adaptive adjacency, hierarchical coherence. |

