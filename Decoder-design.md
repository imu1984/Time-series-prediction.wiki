# TFTS: decoder abstraction — design and code change plan

Status: proposal / RFC
Target: `LongxingTan/Time-series-prediction` (tfts), master @ 73 commits
Companion doc: `tfts-spatiotemporal-design-and-plan.md` (independent; interaction noted in §12)

Premise from the request: time-series transformers mirror NLP, so the library should support
encoder-only (BERT-like), decoder-only (GPT-like), and encoder-decoder architectures, with a decode
path abstracted well enough that adding a family member is local.

---

# Part I — Findings

## 1. The three families currently collapse into one

`GPT.call` and `Bert.call` are the same forward pass. Side by side:

```python
# tfts/models/gpt.py                          # tfts/models/bert.py
memory = self.encoder(encoder_feature,        memory = self.encoder(encoder_feature,
                      mask=None)                                    mask=None)
encoder_output = memory[:, -1]                if pooling_method == "mean":  GlobalAveragePooling1D
                                              elif pooling_method == "last": memory[:, -1]
for layer in self.dense_layers: ...           for layer in self.dense_layers: ...
outputs = self.projection(encoder_output)     outputs = self.projection(encoder_output)
outputs = Reshape((outputs.shape[1], 1))(...) outputs = self.reshape(outputs)
```

`self.projection` is `Dense(predict_sequence_length)` in both. So tfts's decoder-only model is its
encoder-only model with `pooling_method` pinned to `"last"`:

- both build an `Encoder` stack, not a decoder
- both pass `mask=None`, so attention is bidirectional in both
- both accept a `teacher` argument and never read it
- both emit the whole horizon from one `Dense` on a single pooled vector

There is no decode path to raise the abstraction level of yet. There is a `Dense` projection to
replace with one.

## 2. Decode was never modelled in the contracts

`BackboneCapabilities` (contracts/capabilities.py) has `output_ports`, `forecast_modes`,
`supports_future_covariates`, `supports_missing_mask`, `supports_variable_length`, `input_spec`.
Nothing distinguishes "can emit H steps in one pass" from "must be stepped H times", and nothing
records whether a model conditions on compressed encoder memory, a raw prefix, or a recurrent state.

`ForecastMode` has four members (`DIRECT`, `RECURSIVE`, `AUTOREGRESSIVE`, `DIFFUSION`) and is
declared by **two of roughly 25 models**:

| Model | Declares |
|---|---|
| `deep_ar.py:94` | `frozenset({ForecastMode.AUTOREGRESSIVE})` |
| `tft.py:187` | `frozenset({ForecastMode.DIRECT})` |
| everything else | nothing, so the dataclass default `frozenset({ForecastMode.DIRECT})` |

`resolve_rollout_strategy(model, "auto")` selects autoregressive only when
`ForecastMode.AUTOREGRESSIVE in model.capabilities.forecast_modes`. GPT therefore can never be
auto-routed to incremental decoding, regardless of implementation.

## 3. The cache and causal-mask plumbing is declared and dead

`Attention.call` (layers/attention_layer.py:45) signature:

```python
def call(self, q, k, v, mask=None, past_key_value=None, training=None,
         return_attention_scores=False, use_causal_mask=False, **kwargs):
```

Neither `past_key_value` nor `use_causal_mask` appears anywhere in the body. The body projects q/k/v,
splits heads by concatenating on the batch axis, computes scores, applies `mask` multiplicatively,
softmaxes, and returns.

`use_cache` is a documented config field on four configs (`gpt.py:38`, `bert.py:41`,
`transformer.py:41`, `autoformer.py:44`), stored on `self`, and read by nothing in the package. A
documented flag that does nothing is worse than an absent one, because a user setting
`use_cache=True` believes they bought incremental decoding.

`GenerationEngine.run` also accepts a `teacher=None` argument that its body never references. The
hook for training-time feeding exists in signature only.

## 4. Informer's causal mask is inverted, and the masking is multiplicative

Three files compose into a look-ahead defect.

`CausalMask.call` (layers/mask_layer.py) returns strictly-upper-triangular ones:

```python
mask_a = tf.linalg.band_part(tf.ones(mask_shape), 0, -1)   # upper triangular incl. diagonal
mask_b = tf.linalg.band_part(tf.ones(mask_shape), 0, 0)    # diagonal
return tf.cast(mask_a - mask_b, tf.float32)                # 1 at j > i, i.e. marks the FUTURE
```

`Attention.call` treats a `1` as *keep*, and applies it by multiplication **before** softmax:

```python
score = score * tf.cast(mask, score.dtype)
score = tf.nn.softmax(score, axis=-1)
```

Informer wires them together (`informer.py:74, 111, 113` -> `Decoder.call:301` ->
`DecoderLayer.call:348`, `x = self.attn1(x, x, x, mask=x_mask)`).

Reproducing that exact arithmetic in NumPy for `L=4`, the query at t=1 ends up with attention weight
**1.0 on future positions and 0.0 on past and self**. Two defects compose:

1. **Polarity is inverted.** The mask marks positions to hide, and `Attention` reads it as positions
   to keep.
2. **Multiplicative masking does not mask.** Zeroing a logit before softmax leaves `exp(0) = 1` of
   unnormalized weight. Masking must be additive with a large negative constant.

This is not a refactor blocker, it is a correctness bug in a released model, and it should be fixed
first and separately (see PR D1, including the checkpoint-compatibility tension in §11).

## 5. Two parallel decode loops exist, and the canonical one is unused

Training-time decoding lives inside each model's `call`:

```python
# seq2seq.py:277, wavenet.py:262, and the same shape in transformer.py:296-307
if teacher is not None and p > scheduled_sampling:
    this_input = teachers[i]
```

`Seq2seq.DecoderV1`, `Transformer.Decoder`, and `Wavenet`'s decoder each hand-roll a step loop,
teacher splitting (`tf.squeeze(teacher, 2)` then `tf.split`), and scheduled sampling.

Inference-time decoding lives in `tfts/generation/`, which is the better design: `GenerationEngine`
separates sampler, feedback, and processors, and `RolloutStrategy` has Direct/Recursive/
Autoregressive implementations. Only `AutoregressiveRollout` uses the engine, and only DeepAR
satisfies it.

Meanwhile `tfts/training/scheduled_sampling.py` provides `teacher_forcing_decay` and
`scheduled_sampling_decode`, and **nothing in `tfts/models/` calls either**. There are three
implementations of one idea, and the designated one is dead code.

The `scheduled_sampling` field is also semantically inconsistent:

| Config | Default | Documented meaning |
|---|---|---|
| `seq2seq.py:31` | `0` | comment: "0: teacher forcing" |
| `rnn.py:25` | `0.0` | "Scheduled sampling ratio" |
| `wavenet.py:31` | `1.0` | "0 means teacher forcing, 1 means use last prediction" |
| `transformer.py:37` | `1` | "Controls the use of teacher forcing vs. last prediction" |

Same name, opposite defaults, meaning documented in only one place.

## 6. `AutoregressiveRollout` is DeepAR generalized poorly

```python
for hook in ("initialize_generation_state", "decode_step", "output_distribution"):
    if not hasattr(backbone, hook):
        raise ValueError("%s lacks autoregressive hook %s" % (model.config.model_type, hook))
```

Three problems. The protocol is duck-typed and discoverable only by reading `rollout.py`. The failure
arrives at `generate()` time, not registration time. And the signature is DeepAR-shaped:
`decode_step(previous, static, model_state, training=False)`, with `static` defaulting to
`tf.zeros([batch_size, 1], tf.int32)` and feedback defined as `lambda _, result, **kw: result.value`.
A GPT-style decoder needs a KV cache and the position index; an encoder-decoder needs cross-attention
memory. Neither fits `(previous, static, state)`.

## 7. `strategy="diffusion"` is accepted and unimplemented

`ForecastGenerationConfig.__post_init__` validates `strategy` against
`{"auto", "direct", "recursive", "autoregressive", "diffusion"}`. `resolve_rollout_strategy`'s
mapping is `{"direct", "recursive", "autoregressive"}`. Passing `strategy="diffusion"` passes config
validation and then raises `Generation strategy 'diffusion' is not implemented`.

## 8. What is already right, and should be preserved

Worth stating so the redesign does not throw it away:

- `GenerationEngine`'s three-way separation of sampler, feedback, and processors is the correct
  factoring. It just needs to be the *only* loop.
- `ForecastGenerationConfig` is frozen, serializable, and validates unknown fields.
- `ForecastProcessorList` with `ValueClipProcessor` / `DifferenceClipProcessor` /
  `RemoveInvalidValuesProcessor` is a genuinely useful abstraction absent from most TS libraries.
- `StepOutput(prediction, state, distribution, parameters)` and `SamplingResult(value, state)` are
  already the right granularity. `state: Any` only needs tightening, not replacing.
- `ForecastGenerationOutput` documents its shapes and normalized-space semantics.

---

# Part II — Design

## 9. Decisions

### D-1 — Declare orthogonal decode properties; derive the family

Do **not** add `is_encoder_decoder: bool`. A single family flag is the field that accumulates
special-casing at every branch point, and the rollout does not actually need to know the family. It
needs to know four independent things:

```python
class ContextMode(str, Enum):
    COMPRESSED_MEMORY = "compressed_memory"   # cross-attends a fixed encoder output
    FULL_PREFIX       = "full_prefix"          # self-attends the growing sequence
    RECURRENT_STATE   = "recurrent_state"      # carries a fixed-size hidden state

@dataclass(frozen=True)
class BackboneCapabilities:
    ...                                        # existing fields unchanged
    parallel_horizon: bool = True              # can emit all H steps in one forward pass
    incremental: bool = False                  # can be stepped one position at a time
    context_mode: Optional[ContextMode] = None # required when incremental=True
```

Family becomes derived metadata, useful for docs and `list_models(family=...)`, and load-bearing
nowhere:

```python
@property
def architecture_family(self) -> str:
    if self.context_mode == ContextMode.COMPRESSED_MEMORY:
        return "encoder-decoder"
    if self.incremental and self.context_mode in (ContextMode.FULL_PREFIX, ContextMode.RECURRENT_STATE):
        return "decoder-only"
    return "encoder-only"
```

How the three archetypes land, plus the two existing outliers:

| Model | `parallel_horizon` | `incremental` | `context_mode` | `forecast_modes` |
|---|---|---|---|---|
| BERT (encoder-only) | `True` | `False` | `None` | `{DIRECT}` |
| GPT (decoder-only) | `True` (training) | `True` | `FULL_PREFIX` | `{DIRECT, AUTOREGRESSIVE}` |
| Transformer (enc-dec) | `False` | `True` | `COMPRESSED_MEMORY` | `{AUTOREGRESSIVE}` |
| Seq2seq (enc-dec, RNN) | `False` | `True` | `COMPRESSED_MEMORY` | `{AUTOREGRESSIVE}` |
| DeepAR | `False` | `True` | `RECURRENT_STATE` | `{AUTOREGRESSIVE}` |
| DLinear, PatchTST, … | `True` | `False` | `None` | `{DIRECT}` |

`parallel_horizon=True` with `incremental=True` is the GPT row and is the interesting one: teacher-
forced training runs in one parallel pass with a causal mask, inference steps incrementally. That
combination is exactly what the current code cannot express.

### D-2 — `DecodeState` is the unifying object

This is the core of the proposal. One dataclass whose *populated fields* differ per family, so one
rollout serves all three:

```python
@dataclass
class KVCache:
    key: tf.Tensor      # [B, T_cached, H*d]
    value: tf.Tensor

@dataclass
class DecodeState:
    memory: Optional[tf.Tensor] = None             # encoder output, COMPRESSED_MEMORY
    memory_mask: Optional[tf.Tensor] = None
    cache: Optional[Tuple[KVCache, ...]] = None    # per-layer KV, FULL_PREFIX / COMPRESSED_MEMORY
    recurrent_state: Any = None                    # RNN hidden/cell, RECURRENT_STATE
    prefix: Optional[tf.Tensor] = None             # raw values, recompute fallback
    static: Optional[tf.Tensor] = None
    future_covariates: Optional[tf.Tensor] = None  # known-future features, sliced per step
    step: int = 0
```

| Family | Populates | Per-step cost |
|---|---|---|
| encoder-only | nothing (never stepped) | n/a |
| decoder-only, cached | `cache`, `static` | O(T) |
| decoder-only, fallback | `prefix`, `static` | O(T²), correct but slow |
| encoder-decoder | `memory`, `cache` or `recurrent_state` | O(T) |
| DeepAR | `recurrent_state`, `static` | O(1) |

The `prefix` field matters more than it looks. It gives a correct-but-slow path for any model that
has not implemented a cache, so incremental decoding can be enabled per model without blocking on
cache work, and cache correctness can be tested by asserting cached and prefix paths agree.

### D-3 — Replace the `hasattr` protocol with a declared one

```python
class IncrementalDecoder(Protocol):
    def init_decode_state(self, batch: TimeSeriesBatch, *, num_samples: int = 1) -> DecodeState: ...
    def decode_step(self, state: DecodeState, step_input: tf.Tensor, *,
                    step: int, training: Optional[bool] = None) -> StepOutput: ...
```

Reuse the existing `StepOutput(prediction, state, distribution, parameters)`. Only the type of
`state` tightens from `Any` to `DecodeState`, which is documentation rather than a break.

Validate in `register_model` when `capabilities.incremental=True`, so a malformed decoder fails at
import rather than at the first `generate()`. Keep the old three hook names working for one release
via a shim that adapts `(previous, static, state)` to the new signature, then remove.

### D-4 — One loop, two feed policies

The duplication in §5 exists because training-time decode and inference-time decode are separate
implementations. They differ in exactly one respect: what gets fed into step *t+1*. Parameterize it.

```python
class FeedPolicy(ABC):
    @abstractmethod
    def next_input(self, *, prediction, target, step, training) -> tf.Tensor: ...

class TeacherForcing(FeedPolicy):        # always the ground truth
class FreeRunning(FeedPolicy):           # always the model's own output; inference default
class ScheduledSampling(FeedPolicy):     # Bernoulli mix, ratio from a schedule callable
```

`ScheduledSampling` should call the existing `training/scheduled_sampling.teacher_forcing_decay`
rather than re-deriving a schedule, which retires the dead code by using it.

`GenerationEngine.run` already accepts an unused `teacher` argument. Give it meaning: pass the policy
plus the teacher tensor, and the same engine drives training and inference. Then `Seq2seq.DecoderV1`,
`Transformer.Decoder`, and `Wavenet`'s decoder delete their loops and implement `decode_step` instead.

This is the change that actually raises the abstraction level. It is also the largest and most
breaking, so it lands last (PR D5).

### D-5 — Make the cache real, and fix masking additively

In `Attention.call`:

```python
if past_key_value is not None:
    k = tf.concat([past_key_value.key, k], axis=1)
    v = tf.concat([past_key_value.value, v], axis=1)
present = KVCache(key=k, value=v)

if use_causal_mask:
    mask = combine(mask, causal_mask(tf.shape(q)[1], tf.shape(k)[1]))
if mask is not None:
    score += (1.0 - tf.cast(mask, score.dtype)) * score.dtype.min / 2   # additive, keep=1
```

Use `score.dtype.min / 2` rather than a literal `-1e9` so float16 does not overflow to `-inf` and
produce NaN after softmax.

Return `present` only when asked, so the existing single-return call sites are unaffected:
`return (outputs, present) if use_cache else outputs`. Roughly 15 call sites across
transformer/informer/autoformer/gpt/bert use the current signature, so an opt-in second return value
avoids touching all of them in one PR.

### D-6 — Canonicalize `teacher_forcing_ratio`

`BaseConfig.attribute_map` remaps names in `__setattr__`/`__getattr__`, so it can rename
`scheduled_sampling` to a canonical field. It **cannot invert semantics**, and §5 shows the meaning
is inverted between wavenet/transformer and seq2seq/rnn. So:

- canonical field `teacher_forcing_ratio: float = 1.0`, where `1.0` means always teacher-force
- in each affected config's `__init__`, accept `scheduled_sampling` explicitly, convert with the
  model's historical polarity, and emit a `DeprecationWarning` naming the conversion applied
- `BaseConfig.validate` gains a range check via each model's `__post_init__` hook, which
  `validate()` already invokes

Do not put the inversion in `attribute_map`. A silent polarity flip inside an aliasing mechanism is
worse than the current inconsistency.

### D-7 — Resolve the diffusion strategy gap

Either register a `DiffusionRollout` (the `diffusion` model exists at `tfts/models/diffusion.py`) or
remove `"diffusion"` from `ForecastGenerationConfig`'s accepted set. Do not leave a config value that
always raises. Recommendation: remove it in the same PR as D-2, add it back with the implementation,
because an accepted-then-rejected value is a worse user experience than an unaccepted one.

### D-8 — The leakage test is the guard for all of this

A repo-wide test parameterized over `list_models()`: run each model twice on batches identical in
the context window and different in the future positions and `future_time_features`, and assert the
predictions are unchanged for models that declare `supports_future_covariates=False`. For models
that declare `True`, assert the *reverse*: predictions must change, otherwise the declared
capability is a lie.

This catches §4 today and prevents the entire class of defect in every family member added later. It
is the single highest-value item in this plan and the cheapest to write.

---

# Part III — Code change plan

## 10. PR sequence

Every PR is independently mergeable. Ordered smallest and safest first.

| PR | Concern | Risk |
|---|---|---|
| D1 | Causal-mask correctness + leakage test | changes informer outputs (see §11) |
| D2 | Decode capability declarations, diffusion gap | none, additive |
| D3 | `DecodeState` + `IncrementalDecoder`, port DeepAR | shim for old hooks |
| D4 | KV cache in `Attention`; make GPT a real decoder-only model | changes GPT outputs |
| D5 | `FeedPolicy`, retire in-model decode loops | largest, most breaking |
| D6 | `teacher_forcing_ratio` migration | deprecation warnings |
| D7 | `DiffusionRollout` | none |

### PR D1 — Causal masking and the leakage test

**Files**

- `tests/test_models/test_no_lookahead.py` (**new**) — write this first, watch it fail
- `tfts/layers/mask_layer.py` — fix `CausalMask` polarity
- `tfts/layers/attention_layer.py` — additive masking, `use_causal_mask` honoured
- `tests/test_layers/test_attention_layer.py` — extend
- `tests/test_layers/test_mask_layer.py` — extend

**`CausalMask` fix.** Return `1` where attending is *allowed*, matching `Attention`'s keep-is-1
convention and the mask polarity documented in `contracts/batch.py`:

```python
mask = tf.linalg.band_part(tf.ones(mask_shape), -1, 0)   # lower triangular incl. diagonal
```

Document the convention in the class docstring, since the bug was a convention mismatch between two
files that each looked self-consistent.

**`Attention` fix.** Additive masking per D-5, with `score.dtype.min / 2`.

**Tests.** The mask test should be numeric and unambiguous:

```python
def test_causal_mask_blocks_future(self):
    # attention weight on any j > i must be exactly 0 after softmax
    ...
def test_causal_mask_row_sums_to_one(self):
    ...
def test_multiplicative_masking_regression(self):
    # asserts a zeroed logit does NOT survive softmax, i.e. the old behaviour is gone
    ...
```

**Done when:** `test_no_lookahead.py` passes for every registered model, and the informer decoder's
first self-attention puts zero weight on future positions.

### PR D2 — Decode capability declarations

**Files**

- `tfts/contracts/capabilities.py` — `ContextMode`, three new `BackboneCapabilities` fields,
  `architecture_family` property
- `tfts/contracts/__init__.py`, `tfts/__init__.py` — exports
- `tfts/models/registry.py` — surface the new fields in `ModelMetadata.as_dict()`; add a
  `family` filter to `list_models`
- all ~25 `tfts/models/*.py` — declare `forecast_modes`, `parallel_horizon`, `incremental`,
  `context_mode`
- `tfts/generation/configuration.py` — drop `"diffusion"` from the accepted strategy set
- `tfts/generation/rollout.py` — `resolve_rollout_strategy` consults `incremental` rather than only
  `ForecastMode.AUTOREGRESSIVE`
- `tests/test_contracts.py`, `tests/test_models/test_registry.py` — extend

**Validation in `BackboneCapabilities.__post_init__`:**

```python
if self.incremental and self.context_mode is None:
    raise ValueError("incremental backbones must declare a context_mode")
if not self.incremental and not self.parallel_horizon:
    raise ValueError("a backbone must be able to decode either in parallel or incrementally")
if ForecastMode.AUTOREGRESSIVE in self.forecast_modes and not self.incremental:
    raise ValueError("autoregressive forecasting requires incremental=True")
```

That third check will fail on `deep_ar` until it declares `incremental=True`, which is the point.

**The backfill is the bulk of the work.** 25 models, mostly one-line additions, but each needs
reading to classify honestly. Two rules to avoid over-claiming:

- Declare `incremental=True` only if the model actually implements `decode_step` after PR D3.
  Until then, everything except DeepAR declares `incremental=False`.
- Declare `context_mode=COMPRESSED_MEMORY` only if the decoder cross-attends encoder output. A model
  that concatenates encoder output into a feature vector is `None`.

**Done when:** `list_models(family="encoder-decoder")` returns seq2seq/transformer/informer/
autoformer, `list_models(family="decoder-only")` returns the honest answer (initially just
`deep_ar`), and `AutoModel` dispatch is unchanged for every existing test.

### PR D3 — `DecodeState` and the incremental protocol

**Files**

- `tfts/generation/state.py` (**new**) — `KVCache`, `DecodeState`
- `tfts/generation/protocol.py` (**new**) — `IncrementalDecoder` Protocol, `validate_decoder`
- `tfts/generation/rollout.py` — rewrite `AutoregressiveRollout` against the protocol; add the
  legacy-hook shim
- `tfts/models/deep_ar.py` — implement `init_decode_state` / `decode_step`, keep the old hooks as
  thin delegates for one release
- `tfts/models/registry.py` — call `validate_decoder` when `capabilities.incremental=True`
- `tfts/generation/__init__.py` — exports
- `tests/test_generation/test_state.py`, `test_protocol.py`, `test_autoregressive_rollout.py`

**The shim** keeps `AutoregressiveRollout` working for backbones that still expose the old hooks:

```python
def _adapt_legacy_decoder(backbone):
    """Wrap initialize_generation_state/decode_step in the IncrementalDecoder protocol."""
    warnings.warn(
        "%s uses the legacy autoregressive hooks; implement init_decode_state/decode_step instead"
        % type(backbone).__name__,
        DeprecationWarning,
    )
    ...
```

**The rewritten rollout** loses its DeepAR shape. `static` is no longer synthesized as
`tf.zeros([B, 1], tf.int32)` by the rollout; `init_decode_state` owns that decision, because only the
model knows whether it has a static embedding. Sample replication (`tf.repeat(..., num_samples)`)
moves into `init_decode_state` too, since a cached decoder must replicate the cache, not just the
values.

**Tests.** The important one is state-shape invariance under `tf.function`:

```python
def test_decode_state_is_retracing_stable(self):
    # stepping H times must not retrace; cache growth is on axis 1, so shapes vary
    # -> assert either a static-shape ring buffer or relaxed input_signature
```

That test will reveal the real cost of a growing KV cache under `tf.function`: naive concat changes
the shape every step and retraces the step function H times. Either pre-allocate to
`context_length + horizon` and write with `tf.tensor_scatter_nd_update`, or accept eager stepping.
**Decide this in D3, not D4**, because it constrains the `KVCache` layout.

**Done when:** DeepAR generates identically before and after (bitwise, fixed seed), and a
deliberately malformed decoder is rejected at `register_model` time.

### PR D4 — KV cache, and a real decoder-only GPT

**Files**

- `tfts/layers/attention_layer.py` — `past_key_value` honoured, `present` returned when `use_cache`
- `tfts/models/gpt.py` — rewrite: causal self-attention, `init_decode_state`, `decode_step`,
  declare `incremental=True`, `context_mode=FULL_PREFIX`, `forecast_modes={DIRECT, AUTOREGRESSIVE}`
- `tfts/models/bert.py` — leave the forward pass alone; only declare capabilities honestly
  (`incremental=False`) and drop the unused `teacher` argument and dead `use_cache` field
- `tests/test_models/test_gpt.py` — extend substantially

**GPT's two paths.** Training uses the parallel causal pass; inference steps with the cache. The
test that matters is that they agree:

```python
def test_parallel_and_incremental_agree(self):
    # teacher-forced parallel forward vs H incremental decode_step calls on the same inputs
    # must match to within float tolerance
def test_cached_and_prefix_paths_agree(self):
    # DecodeState.cache path vs DecodeState.prefix recompute fallback
```

Those two tests are what make the cache trustworthy. Without them a cache bug shows up as slightly
worse metrics and gets blamed on hyperparameters.

**Compatibility.** This changes GPT's numerical output. See §11.

### PR D5 — `FeedPolicy` and retiring the in-model loops

Largest PR; consider splitting per model.

**Files**

- `tfts/generation/feed.py` (**new**) — `FeedPolicy`, `TeacherForcing`, `FreeRunning`,
  `ScheduledSampling`
- `tfts/generation/engine.py` — give the existing `teacher` parameter meaning; accept a policy
- `tfts/training/scheduled_sampling.py` — becomes the schedule source used by `ScheduledSampling`
- `tfts/models/seq2seq.py`, `transformer.py`, `wavenet.py`, `rnn.py` — replace hand-rolled loops with
  `decode_step`; `call` keeps a parallel/teacher-forced path for training
- `tfts/tasks/task_models.py` — `ForecastingModel` drives the loop for incremental backbones
- `tests/test_generation/test_feed.py`, plus per-model equivalence tests

**The migration risk is real.** These four models' `call` signatures currently take `teacher` and
`scheduled_sampling`, and `Seq2seq` has three decoder variants (`DecoderV1` and the two further
decoders around `seq2seq.py:378` and `:426`). Each needs an equivalence test against the current
implementation with `scheduled_sampling` at its existing default before the loop is deleted.

Sequence per model: add `decode_step` alongside the existing loop, test equivalence, then delete the
loop in a follow-up commit. Do not delete and rewrite in one step.

**Done when:** no `if teacher is not None` remains in `tfts/models/`, and
`tfts/training/scheduled_sampling.py` has callers.

### PR D6 — `teacher_forcing_ratio`

**Files**

- `tfts/models/base.py` — document that `attribute_map` handles renames only, not conversions
- `seq2seq.py`, `rnn.py`, `wavenet.py`, `transformer.py` — accept `scheduled_sampling`, convert with
  the model's historical polarity, warn, store `teacher_forcing_ratio`
- `tests/test_models/test_config_migration.py` (**new**) — one case per model asserting the old value
  produces the old behaviour

**Done when:** every legacy config dict still loads, produces a `DeprecationWarning`, and yields the
same decoding behaviour it did before.

### PR D7 — `DiffusionRollout`

Restore `"diffusion"` to the accepted strategy set together with a `DiffusionRollout` that drives
`tfts/models/diffusion.py`, plus its registry mapping entry and a test that
`strategy="diffusion"` resolves rather than raising.

## 11. Compatibility: the honest tension

The companion spatial plan can promise no numerical change to any existing model. **This plan
cannot.** Two PRs change trained-model behaviour:

- **D1** changes informer's decoder attention. Existing informer checkpoints will produce different
  outputs. This is a bug fix, and the old behaviour attended to the future, so preserving it behind a
  flag preserves a look-ahead leak. Recommendation: fix unconditionally, call it out in the changelog
  as a correctness fix, and note that informer results before the fix are not comparable to results
  after.
- **D4** changes GPT's architecture. Recommendation: treat it as a new model rather than a silent
  change. Register the corrected one and keep the current implementation available under its true
  nature, since `Bert(pooling_method="last")` already is it. That gives users an explicit migration
  instead of a checkpoint that loads and misbehaves.

D2, D3, D6, and D7 are behaviour-preserving. D5 must be, and its per-model equivalence tests are how
that gets proven rather than asserted.

## 12. Interaction with the spatio-temporal plan

The two plans are independent and can proceed in parallel, with one coupling worth handling early.

`DecodeState.prefix` and `FeedPolicy.next_input` both carry values whose rank depends on the spatial
layout: `[B, 1, C]` for plain series, `[B, 1, N, C]` for node sets, `[B, 1, H, W, C]` for grids. If
`DecodeState` lands before the spatial contracts, give it rank-agnostic treatment from the start
rather than assuming rank 3, exactly as `SpatialPoolingHead` derives its reduction axes from
`values.shape.rank`.

`RecursiveRollout` needs the same treatment. It currently slides the window with
`current.past_values[:, 1:, :]` and rebuilds a row via
`tf.concat([value, next_row[..., target_dim:]], axis=-1)`, both of which hardcode rank 3.

Suggested order if both are being worked: PR D1 first regardless, since a look-ahead leak invalidates
any benchmark either plan produces.
