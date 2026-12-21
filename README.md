# hatch-finder

`hatchfinder` is a PyTorch library for finding regions in technical drawings
that match a reference hatch pattern. The reference hatch can be a small crop
from the drawing's legend. A binary search mask defines the area of interest.

`HatchFinder.infer()` returns a probability heatmap at the original drawing
resolution, with zero values outside the search mask.

## Installation

Install the package from PyPI with Python 3.11 or newer.

```console
pip install hatchfinder
```

To use the example dataset and configuration files, clone the repository
and install it in editable mode. Run the examples from the repository root.

```console
git clone https://github.com/GreenMap-chan/hatch-finder.git
cd hatch-finder
pip install -e .
```

With `runtime.device: auto`, HatchFinder uses CUDA when available and
otherwise runs on the CPU.

## Pretrained weights

For fine-tuning on your own drawings, we recommend **HatchFinder 17M Base v1.0**.
It was pretrained on synthetic drawings using 896 × 896 tiles.

| Model on Hugging Face | Parameters | Download weights |
| --- | ---: | --- |
| [HatchFinder 17M Base v1.0](https://huggingface.co/GreenMap/hatch-finder-base) | 17.36M | [`hatchfinder-17m-base-v1.0.pt`](https://huggingface.co/GreenMap/hatch-finder-base/resolve/main/hatchfinder-17m-base-v1.0.pt) |

Save `hatchfinder-17m-base-v1.0.pt` in your working directory for the examples
below. The [model card](https://huggingface.co/GreenMap/hatch-finder-base#inference)
also includes a runnable example with a drawing, search mask, and reference hatch.

## Inference

Pass each input to `infer()` as a `pathlib.Path` or a `PIL.Image.Image`.
The drawing and search mask must have the same dimensions. Use white for the
area to search and black for the area to ignore. The reference hatch can
have a different size.

```python
from pathlib import Path

from hatchfinder import HatchFinder

model = HatchFinder(
    load_model_path=Path("hatchfinder-17m-base-v1.0.pt"),
    device="auto",
)

heatmap = model.infer(
    drawing=Path("drawing.png"),
    mask=Path("search_mask.png"),
    hatch=Path("hatch.png"),
    imgsz=896,
    rect=False,
    debug_path=Path("debug"),
    confidence=0.5,
)

print(heatmap.shape)  # [1, 1, height, width]
```

`infer()` converts `drawing` and `hatch` to RGB and includes mask pixels with
normalized grayscale values above `0.5`. To get a binary prediction, apply a
threshold to the returned tensor, for example `heatmap > 0.5`.

`confidence` only controls the debug overlay. Changing it leaves the heatmap
unchanged. With `debug_path` set, the example saves `debug/drawing_debug.png`.
For a Pillow drawing, the filename is `inference_debug.png`.

Set `precision="fp32"` to disable autocast. Use `"fp16"` or `"bf16"` for
mixed precision on supported devices. The default, `None`, preserves the
caller's autocast settings.

### Input size

By default, `infer()` uses the original image sizes. Set `imgsz` to resize a
tile while preserving its aspect ratio. An integer specifies its longest side.
A pair specifies a bounding box in **(height, width)** order. The drawing and
reference hatch use the same scale factor, including when the tile is enlarged.

For a 1792 × 896 drawing, the model receives the following sizes (width × height).

| Call | Input to the model |
| --- | --- |
| `model.infer(drawing, mask, hatch, imgsz=896)` | 896 × 448 |
| `model.infer(drawing, mask, hatch, imgsz=896, rect=False)` | 896 × 896, with 224 white pixels above and below the drawing |

The default `rect=True` uses the fitted size. With `rect=False` and an explicit
`imgsz`, the drawing is centered on the requested canvas. The search mask uses
nearest-neighbor resizing and zero padding. The reference hatch keeps its scaled size.
Both modes return the heatmap and debug overlay in the original drawing
coordinates, with heatmap values set to zero outside the original search mask.

### Reuse encoder features

Pass `drawing_key` or `hatch_key` to reuse encoder features on the same model.
This example searches one drawing from the bundled sample dataset for two
different patterns. The second call reuses the drawing features.

```python
from pathlib import Path

from hatchfinder import HatchFinder

model = HatchFinder(
    load_model_path=Path("hatchfinder-17m-base-v1.0.pt"),
    device="auto",
)
root = Path("examples/sample_dataset/valid")
drawing = root / "drawing/0000554.png"
mask = root / "search_mask/0000554.png"

for name in ("0000554.png", "0000585.png"):
    hatch = root / "hatch" / name
    heatmap = model.infer(
        drawing, mask, hatch,
        imgsz=896,
        rect=False,
        drawing_key=(drawing, mask),
        hatch_key=hatch,
    )
    print(name, heatmap.max().item())
```

Use stable, hashable IDs. File paths work as keys while the files stay unchanged.
Change `drawing_key` whenever the drawing pixels or search mask change, and
change `hatch_key` when the reference hatch changes. Include a document or
revision ID when reusing names across different inputs.
The library uses these IDs directly and accounts for its own resizing, padding
and active inference precision. An omitted key runs that encoder on every call.

Each model retains features for its most recent keyed tile and up to 16 keyed
reference hatches on the inference device. The least recently used hatch is
evicted first. Matching runs for each pair.

Call `model.clear_inference_cache()` to release the features, or after editing
weights in place. Loading a state dict, entering training mode or moving the
model to another device or dtype clears both caches automatically.

### Pixel correlation

`model.pixel_correlation.enabled` determines whether the model includes a
learned correction head. By default, the head uses the decoder logits and two
pixel correlation maps to refine the prediction.

Set `model.pixel_correlation.compute_maps: false` to skip computing the maps.
The head receives the decoder logits and two zero maps, so it can still
change the prediction. Pass `compute_pixel_correlation=False` or `True` to
`infer()` to override `compute_maps` for one call. This option has no effect
on a model built without the correction head.

## Sample dataset

[`examples/sample_dataset`](https://github.com/GreenMap-chan/hatch-finder/tree/main/examples/sample_dataset)
contains 20 training and 10 validation examples. Each split has equal numbers
of positive and negative examples. Use it to check the data pipeline and
training loop. The dataset is too small to train an accurate model.
It comes with the GitHub repository and is excluded from the PyPI package.

The minimal CPU configuration in
[`examples/smoke_test.yaml`][smoke-config]
trains a small model from scratch for one epoch. Run this script from the
repository root. No pretrained weights are required.

```python
from pathlib import Path

from hatchfinder import Train, load_config

if __name__ == "__main__":
    config = load_config(Path("examples/smoke_test.yaml"))
    trainer = Train(config)
    trainer.train()
    print(trainer.output_path)
```

The first run writes to `runs/sample`. If that directory already exists,
the trainer chooses a new name such as `runs/sample_0`.

## Dataset structure

A dataset must contain separate `train` and `valid` splits. Each split has a
JSON Lines manifest with paths to drawings, reference hatches, and targets.
The following layout also includes saved search masks.

```text
dataset/
├── train/
│   ├── manifest.jsonl
│   ├── drawing/
│   ├── search_mask/
│   ├── hatch/
│   └── target/
└── valid/
    ├── manifest.jsonl
    ├── drawing/
    ├── search_mask/
    ├── hatch/
    └── target/
```

Each line in `manifest.jsonl` describes one example. Paths are relative to the
dataset root.

```json
{"drawing":"train/drawing/0001.png","search_mask":"train/search_mask/0001.png","hatch":"train/hatch/0001.png","target":"train/target/0001.png"}
```

- `drawing` is an RGB drawing.
- `search_mask`, when supplied, is a grayscale mask with the search area in white.
- `hatch` is an RGB image of the reference hatch.
- `target` is a grayscale ground-truth mask. White pixels mark matches. An
  all-black target represents a negative example.

Images belonging to one example may have arbitrary filenames, but `drawing`,
`search_mask`, and `target` must have the same spatial dimensions. The hatch
image may have a different size.

### Generate search masks during training

The manifest supports two formats.

- **Saved window.** Supply `drawing`, `hatch`, `search_mask`, and `target`.
  The loader uses the saved window and its target, including when mask
  generation is enabled.
- **Generated window.** Supply `drawing`, `hatch`, and `target`, and set
  `data.search_mask_generation.enabled: true`. The target must mark every
  match across the **entire tile**. An empty target means the reference pattern
  is absent from the tile. The loader generates a window and clips the target
  to it when it samples the training row.

The [full configuration][full-config] shows the default window settings.
With `negative_fraction: 0.20` and
`outside_window_share_of_negatives: 0.50`, the expected mix among generated
training windows is 80% positives, 10% negatives with no match on the tile,
and 10% negatives with matches only outside the window. The trainer logs the
observed proportions each epoch. To generate both types of negatives, supply
whole-tile targets with matches and whole-tile targets without matches.

Window dimensions satisfy `area_fraction_min/max` relative to the whole tile
and `aspect_ratio_min/max` in width divided by height. `min_margin_fraction`
applies independently to both axes. `min_positive_pixels` counts matching
pixels inside a positive window at the augmented drawing resolution, before
batch padding. Both negative types have zero matching pixels inside the window.
For positives and negatives with no match on the tile, `full_tile_probability`
sets the chance of searching the whole tile. These draws override the
rectangular size and margin limits.

When the base canvas adds padding, window fractions and margins use the
bounding box of the transformed drawing content. Generated rectangles stay
entirely inside that content, including after affine transforms. A full-tile
search covers all of the content and gives the padding zero weight.

Validation uses the stored window when supplied. For three-file validation
rows the loader generates a repeatable window using the augmentation seed and
manifest row index. Each pair stays positive or negative according to its
whole-tile target.
To evaluate outside-window negatives at fixed locations, include their saved
validation search masks.

On checkpoint resume, explicit window settings override saved settings. The
two training sampling fractions preserve the best metric and patience. Changing
settings that affect generated validation windows resets that comparison.

## Training

### Fine-tune a pretrained model

[`examples/recommended.yaml`][recommended-config] is the fine-tuning preset for
[HatchFinder 17M Base v1.0](https://huggingface.co/GreenMap/hatch-finder-base).
It enables pixel correlation and skips matching at level 0. Level 1 uses a
lightweight matcher and level 2 uses a dense matcher. Both encoders stay
frozen for the first two epochs.

The [`config.yaml` on Hugging Face](https://huggingface.co/GreenMap/hatch-finder-base/resolve/main/config.yaml)
uses the same settings and expects the weights next to the YAML file.
Paths in a YAML file are relative to that file. Paths passed directly to
`Train` are relative to the working directory.

The following script fine-tunes the model on your `dataset` directory and
exports the best checkpoint for inference. Keep training inside the
`if __name__ == "__main__"` guard so that data loader workers on Windows
can import the script without starting training again.

```python
from pathlib import Path

from hatchfinder import Train, convert_checkpoint_to_model, load_config

if __name__ == "__main__":
    config = load_config(Path("examples/recommended.yaml"))
    trainer = Train(
        config,
        load_model_path=Path("hatchfinder-17m-base-v1.0.pt"),
        dataset_path=Path("dataset"),
        output_path=Path("runs/training"),
    )
    trainer.train()

    run_dir = trainer.output_path
    convert_checkpoint_to_model(run_dir / "best.pt", run_dir / "model.pt")
```

To train the same architecture from scratch with either YAML file, pass
`load_model_path=None`, `checkpoint_path=None`, and `freeze_epochs={}` to
`Train`. This clears any weight paths in the preset and trains both encoders
from the first batch.

For a complete configuration that points to the bundled sample dataset, use
[`examples/full_config.yaml`][full-config].
It allows up to 150 epochs. Use `smoke_test.yaml` for a quick CPU check.

```python
from pathlib import Path

from hatchfinder import Train, load_config

if __name__ == "__main__":
    config = load_config(Path("examples/full_config.yaml"))
    Train(config).train()
```

### Validation and checkpoints

The trainer writes the resolved configuration, a log, and resumable training
checkpoints to `trainer.output_path`. The optional export above creates a
smaller `model.pt` with the model configuration and weights for inference.

By default, `output.unique_run_directory: true` creates a new run directory
when `output.directory` already exists, adding `_0`, `_1`, and so on to the
directory name. Set it to `false` to reuse the directory for a new training
run. Resuming from `training.checkpoint_path` always uses the selected output
directory without adding a suffix.

The trainer validates the starting weights before training. Set
`training.validation_interval` to a fraction of an epoch in `(0, 1]`.
The default `1.0` validates at the end of each epoch. With `0.5`, the trainer
also validates at the first gradient accumulation boundary at or after the
midpoint. Checks that fall on the same boundary run only once.

- `best.pt` stores the weights and training state with the lowest finite
  validation loss. This can be the starting point or a mid-epoch checkpoint.
- `last.pt` stores the training state at the end of the latest completed epoch.
- `training.patience` counts epochs without improvement. Multiple validation
  checks in one epoch count at most once. Training stops at an epoch boundary.

### Freezing blocks and setting learning rates

Use `training.freeze_epochs` to hold selected blocks fixed at the start of
training. Each key is an exact module path from `model.named_modules()`.
Examples include `heatmap_decoder`, `output_comparison`,
`drawing_projections`, `hatch_projections`, and, when enabled,
`pixel_correlation` or an attention level such as `cross_attention.2`.

```yaml
training:
  freeze_epochs:
    drawing_encoder: 2
    drawing_encoder.transformers.2: 0
    hatch_encoder: 0.5
```

In this example the drawing encoder is frozen for the first two epochs.
Its level-2 transformer trains from the first batch because the more specific
path takes precedence. The hatch encoder starts training at the first gradient
accumulation group that begins at or after the midpoint of epoch one.
While frozen, blocks run in evaluation mode and AdamW skips their weights.
When a block resumes training, it uses its optimizer group's current learning
rate. The default `{}` trains all blocks from the start.

A checkpoint resume uses the saved schedule and the saved position within
training. An explicit `freeze_epochs` on resume replaces the entire schedule.
A new run initialized from weights starts counting at zero.

`training.pixel_correlation_lr_multiplier` scales the base learning rate for
the pixel correlation head. For example, `0.5` gives the head half the base
learning rate. The default is `1.0`. All parameter groups use the same
`training.eta_min` at the end of cosine decay.

### Loss and skipped updates

Training uses BCE + soft Dice by default. To train with BCE + Tversky instead,
set `training.loss: bce_tversky`. The settings `training.tversky_fp_weight` and
`training.tversky_fn_weight` default to `0.3` and `0.7` and must sum to one.
Validation and checkpoint selection continue to use BCE + soft Dice, so their
reported values remain comparable across training-loss choices. Existing
checkpoints without `training.loss` continue to use BCE + Dice.

`training.max_consecutive_skipped_updates` sets how many consecutive optimizer
updates can be skipped for a non-finite training loss or gradient norm. The
default `0` stops at the first failure. Set it to `1` to allow one skip and
stop on the second consecutive failure. A skip discards the accumulation group
and leaves the optimizer and learning-rate schedule at their previous step.
A successful update resets the counter. Checkpoints preserve the counter, and
you can set a new limit when resuming. The log identifies the batch and its
sample IDs for a loss failure, or all sample IDs in the group for a gradient
failure. Epoch summaries report the skip count and average the loss over
examples from successful updates.

### Image sizes and batching

Set `data.imgsz` to the base resolution for both training and validation.
An integer sets the longest side. A YAML pair such as `[640, 896]` sets the
bounding height and width. The default `null` keeps the dataset resolution.
As in `infer()`, `data.rect: true` uses the fitted rectangle, and `false`
centers it on the requested canvas. The drawing and reference hatch share the base
scale. Both search and target masks use nearest-neighbor resizing.

Training applies augmentations **after** this step. For example, a square tile
with `data.imgsz: 896` and a drawing resize factor of 1.05 reaches the model
at 941 × 941. Validation uses the base geometry directly (896 × 896 in this
example). On resume, omitted size settings come from the checkpoint. Explicit
changes to the base geometry start a fresh comparison of validation metrics.

**Training requires `batch_size: 1`** when `model.pixel_correlation.enabled`
and `model.pixel_correlation.compute_maps` are both `true`, as in the
recommended preset. This applies even when all images have identical sizes.
Increase `training.gradient_accumulation_steps` for a larger effective batch.

With correlation maps disabled, larger batches are supported. After
augmentation, the loader pads drawings and reference hatches separately to
the maximum height and width of each group in the batch. It pads images
with white and masks with zeros. White padding can affect the hatch encoder,
so consider keeping `batch_size: 1` when hatch sizes vary. Validation always
uses one example per batch.

## Model architecture

### Encoder levels and matching

`model.levels` lists the encoder stages from the original resolution to the
deepest stage. The list length sets the model depth. Each entry defines the
drawing encoder, hatch encoder, and optional matcher at that resolution.
Indices start at zero. Python uses the same structure, for example
`config.model.levels[1].hatch.pool_size`.

The deepest level requires an enabled matcher with positive `dim` and
`feature_dim`. At intermediate levels both encoders continue to compute
features for deeper stages even if matching is disabled.

- In a new model, omit `matching` or set `matching: null` to skip matching.
  When inheriting a trained architecture, use explicit `null` to remove a matcher.
- Set `matching.enabled: false` to keep a matcher's widths, gate, and attention
  settings for later use. The short form `matching: {enabled: false}` also
  works. Supply positive `dim` and `feature_dim` when enabling it.
  Older configurations with `matching.dim: 0` also load.
- `matching.initial_gate` defaults to `0.01`. The bundled presets use `1.0`
  on the deepest level.

```yaml
model:
  levels:
    - drawing: {channels: 64, residual_blocks: 1}
      hatch: {channels: 64, residual_blocks: 1, pool_size: 2}
      matching: {dim: 64, feature_dim: 16, initial_gate: 0.3, lightweight: true}
    - drawing: {channels: 128, residual_blocks: 1}
      hatch: {channels: 128, residual_blocks: 1, pool_size: 4}
      matching:
        dim: 128
        feature_dim: 24
        initial_gate: 1.0
        cross_attention: {num_heads: 4, downsample: 2, token_budget: 36}
  cross_attention:
    hatch_scales: [0.5, 1.0, 2.0]
```

With `matching.lightweight: true`, the decoder receives a channel-wise product
of projected drawing and hatch features. Other enabled matchers use a dense
network. Each dense matcher uses its own `matching.hidden_channels` if set,
falling back to `model.matcher_channels` when the field is omitted or `null`.
For example, level 2 in `recommended.yaml` uses `[192, 96]` even though the
global setting is `[256, 128]`.

### Cross-attention

Add `cross_attention` under `matching` at each level that should use it.
The number of heads (`num_heads`) must divide `matching.dim`. Queries come
from the drawing. The model pools the hatch feature map to a grid that fits
its aspect ratio and embeds the 2D cell centers. `token_budget` limits the
number of cells per scale. A budget of 36 gives a 3×12 grid on an 8×32 map and a
6×6 grid on a large square. The short axis keeps at least two cells when the
input and budget allow it. Global matching and FiLM use the separate
`hatch.pool_size` square pool of the reference hatch at its original input scale.

`model.cross_attention.hatch_scales` defaults to `[1.0]` and applies to every
level with cross-attention. A new model starts with cross-attention disabled
when the block is omitted. To disable inherited cross-attention, set
`matching.cross_attention: null` on its levels and set the shared
`model.cross_attention.hatch_scales` to `[1.0]`.

Sizes that round to the same pixel dimensions share one pass. With several
scales, each drawing location blends their matches with learned weights and
can give its weight to a zero-match option. `downsample` reduces the query
grid before comparison. The fused map is resized once and added through the
level's trainable gate. Additional hatch scales require no extra passes
through the drawing encoder or decoder. Keyed inference reuses hatch features
for all scales. Pixel correlation uses the reference hatch at its input scale
before any cross-attention scaling.

### Encoder transformers

Add a `transformer` block under `drawing` or `hatch` to enable it at a given
level. In either encoder, `min_axis_tokens` limits pooling independently on each axis.
For example, with `downsample: 2` and `min_axis_tokens: 6`, an 8×32 map becomes
8×16.

Setting `window_size` requires `num_blocks >= 2`. With `window_size: 14`,
all but the last transformer block use 14×14 token windows with alternating
half-window offsets. The last block sees the full map pooled by
`global_downsample` (default 4) and adds global context back to the detailed
map. Omit both `window_size` and `global_downsample` to use global attention
in every block.

## Architecture experiments with trained weights

Set `training.load_new_model_config: true` to start a new experiment using either
`load_model_path` or `checkpoint_path` as the weight source (specify only one).
The source must include its model configuration. This mode cannot load a bare
state dictionary. Paths in YAML are relative to that YAML file.

```yaml
training:
  checkpoint_path: ../runs/baseline/best.pt
  load_new_model_config: true
  learning_rate: 0.00003
  epochs: 30
model:
  pixel_correlation:
    enabled: true
data:
  dataset: ./sample_dataset
output:
  directory: ../runs/correlation_experiment
```

Omitted `model` fields inherit the source settings. A supplied `levels` list
sets the new depth. Each existing position inherits its omitted fields, so
`levels: [{}, {}, {hatch: {channels: 192}}]` changes just the third level
of a three-level source. Append a complete entry to grow the model, shorten
the list to remove trailing stages, or set a block to `null` to remove it.
Earlier YAML files and weights with parallel per-level lists still load.
Training, data, runtime and output settings come from the current configuration.

Compatible layers retain their trained weights. New or incompatible layers keep
their normal initialization, including biases. Decoder blocks are matched by
encoder level, and matcher output layers are matched separately from hidden
layers. Changing attention head counts resets the affected attention, including
its output projection. Changing stride, downsample or dropout retains compatible
weights.

Existing gates retain their learned values. Setting `initial_gate: 0.0` on a
new transformer or cross-attention branch initially suppresses its contribution.
Predictions can still change if other layers are reinitialized or the existing
computation changes. For example, adding cross-attention to the lightweight
matcher at level 1 of HatchFinder 17M Base changes the drawing projection
from 23 to 116 output channels. That projection needs new weights even with
a zero gate. Adding blocks inside an existing transformer can also change
predictions immediately.

The run prints and logs the configuration differences, transferred/initialized
layers, unused source layers, and transferred parameter count. Optimizer,
scheduler, epoch count and early stopping start fresh. A unique output directory
is always used, even when `unique_run_directory` is false. The resolved config
records the source path, and new checkpoints contain the full resulting model
configuration, so inference and ordinary resume do not require the source file.
To resume this experiment normally, pass its new checkpoint with
`load_new_model_config: false`. The default `false` preserves ordinary loading
and resume behavior. Initial validation runs before training as usual.

## Hyperparameter tuning

Start from an ordinary training config and describe the search in a separate
YAML file, as in [`examples/tune.yaml`][tune-config].
The tuner resolves `tune.base_config` and `tune.output_dir` relative to the
tuning file. Dataset and weight paths in the base config are relative to the
base config. The standard installation includes Optuna for TPE.

Set `tune.devices` before running either command. The example uses `[0, 1]`
to run one independent trial per GPU on the same machine. Indices refer to
GPUs visible to the launching process, including any `CUDA_VISIBLE_DEVICES`
restriction. Use `[0]` for one GPU or `[cpu]` for a CPU study.

The first command checks the configuration and visible devices without
starting training. The second runs the study.

```shell
python -m hatchfinder.tune examples/tune.yaml --dry-run
python -m hatchfinder.tune examples/tune.yaml
```

### Trials and limits

The tuner proposes the base configuration first as a control, even if some
of its values fall outside the search ranges. Each new trial uses the original
weight source, a fresh optimizer, and the training seed from the base config.
To change the architecture when starting from pretrained weights, use
`training.load_new_model_config: true`.

| Setting under `tune` | What it limits |
|---|---|
| `max_trials` | Successfully completed trials, including a successful control run. Failed trials leave room for replacements. |
| `max_attempts` | Trials started, including failures such as CUDA out-of-memory errors. When omitted or `null` with a finite `max_trials`, the limit is `ceil(1.25 × max_trials)`. |
| `max_model_parameters` | Total model parameters, including frozen ones. Candidates above the limit are marked `over_limit` before training and count toward neither budget. Use `null` for no size limit. |

For example, `max_trials: 32` and `max_attempts: 40` allow up to 40 attempts
to obtain 32 completed trials. Set **both** to `null` to search until you
interrupt the study or the algorithm runs out of candidates.

### Search algorithms

| Algorithm | Selection |
|---|---|
| `coordinate` | Tests one parameter at a time in YAML order. Free devices share the current sweep. Once all its candidates finish, an improvement greater than `coordinate.min_delta` restarts the search at the first parameter. A full pass without improvement ends the study. |
| `random` | Samples unique combinations until the budget or search space is exhausted. |
| `evolution` | Starts with random samples. After `evolution.population_size` successful in-domain trials, combines two distinct parents from the best results using BLX-α crossover and mutation. |
| `tpe` | Starts with random samples, then uses Optuna TPE once `tpe.startup_trials` in-domain results are available. Running trials are taken into account when allocating another GPU. |

### Parameter values and ranges

Every entry in `parameters` sets the same value at all its `paths`. Use separate
entries for independent changes. Paths can address list entries such as
`model.levels[2].drawing.transformer.dropout` or whole values such as `model.matcher_channels`
with `values: [[256, 64], [256, 128]]`. Each entry takes one of these domains.

- `values: [0, 1, 2]` supplies explicit alternatives.
- `range: {min: 0.0002, max: 0.0005, step: 0.00005}` supplies the grid
  `min + k * step <= max`. For integer parameters use an integer step.
- `range: {min: 0.0001, max: 0.001, scale: log}` supplies a continuous range
  for random, evolutionary and TPE searches. The default scale is `linear`.

For an integer field, `range: {min: 3, max: 7}` uses a step of one. All four
algorithms filter the grid by the active architecture. For example, that range
offers kernel sizes 3, 5 and 7. A channel range of 48–64 offers 48, 56 and 64
with eight GroupNorm groups, and 48 and 64 with sixteen groups. Attention heads
must divide their feature width. An explicit `step` further narrows the grid.

### Crossover and mutation

Evolution gives each parent a weight of one plus the number of worse results
in the pool. For each active numeric parameter, the tuner draws uniformly
between the parents' values, extending each end by `crossover_alpha` times
their separation within the search bounds. A child can inherit a setting from
just one parent. When neither parent used it, the tuner samples its domain.

`mutation_probability` applies to each mutable inherited parameter. A positive
rate selects at least one when available. Set it to zero for crossover alone.
By default, 20% of numeric mutations draw from the full domain
(`random_mutation_probability`). The rest add Gaussian noise in linear or log
space. Its standard deviation falls linearly from `mutation_sigma_start` to
`mutation_sigma_end` as a fraction of the domain width over
`mutation_decay_trials` successful in-domain trials after the initial pool.
Interrupted searches resume this schedule using the saved history.

Numeric lists use the actual distances between choices. The tuner snaps results
to the grid or nearest list value, choosing a different value for a mutation
when possible. Boolean, string, mixed and structured choices are inherited or
replaced as whole alternatives. If crossover and mutation repeatedly produce
duplicates or blocked models, the tuner looks for an unseen random combination.

### Model depth and optional blocks

To search model depth, use the integer search path `model.num_levels` with
values such as `[2, 3, 4]`. If a trial can grow beyond the base model, define
each new level in `tune.parameters`. For a fourth level that can be the
deepest, supply `drawing.channels`, `hatch.channels`, `hatch.pool_size`,
`matching.dim`, and `matching.feature_dim` under `model.levels[3]`. The
bundled `tune.yaml` shows how to fix some fields with a single value and
search the others.

The tuner skips parameters belonging to omitted levels or disabled blocks.
To search an optional block, give its path alternatives
such as `[null, {num_heads: 4}]` and tune its fields independently.

To toggle an existing matcher, use `paths: ["model.levels[0].matching.enabled"]`
with `values: [true, false]`. The enabled choice uses the base settings and
the other active search parameters. If the base has no matcher, supply
`matching.dim` and `matching.feature_dim` in the search. Disabling matching
also skips its child parameters and `hatch.pool_size`. The tuner keeps matching
enabled whenever that level is the deepest in a trial. Whole-block alternatives
such as `[null, {dim: 64, feature_dim: 16}]` are also supported.
The saved training config contains only the levels selected for that trial.

### Results and resuming a study

The study stores the original `tune.yaml` verbatim, a resolved `base_config.yaml`,
per-trial configs and checkpoints, and a ranked `results.csv`. The table records
initial validation loss, best finite loss, epoch (including fractional epochs)
and the winning checkpoint path for each completed trial. Epoch zero denotes
the starting weights. A trial requires a finite validation after training starts
to enter the ranking. Use `best_config.yaml` to rerun the best trial.

Run the same command with `resume: true` after an interruption. Completed trials
are reused. An interrupted worker continues from its most advanced committed
checkpoint, or restarts from the original weights if it has no checkpoint.
You can change the devices and increase the budget. The search settings, base
configuration, starting weights and dataset manifests are checked on resume.
With asynchronous algorithms the order of completed trials can affect subsequent
suggestions even with a fixed search seed.

## Tested environment

The project has been tested with the following versions.

- Python 3.11.0
- Pillow 12.3.0
- PyYAML 6.0.3
- Pydantic 2.13.4
- PyTorch 2.12.0.dev20260408+cu128
- Torchvision 0.27.0.dev20260407+cu128
- tqdm 4.70.0

The tested PyTorch and Torchvision packages are nightly builds for CUDA 12.8.
Other PyTorch and Torchvision versions allowed by the package metadata have not
yet been verified.

## License

Licensed under the Apache License 2.0. See
[`LICENSE`](https://github.com/GreenMap-chan/hatch-finder/blob/main/LICENSE).

[smoke-config]: https://github.com/GreenMap-chan/hatch-finder/blob/230355756515ea2cb199f1af721579b9f7b60e7b/examples/smoke_test.yaml
[full-config]: https://github.com/GreenMap-chan/hatch-finder/blob/230355756515ea2cb199f1af721579b9f7b60e7b/examples/full_config.yaml
[recommended-config]: https://github.com/GreenMap-chan/hatch-finder/blob/230355756515ea2cb199f1af721579b9f7b60e7b/examples/recommended.yaml
[tune-config]: https://github.com/GreenMap-chan/hatch-finder/blob/230355756515ea2cb199f1af721579b9f7b60e7b/examples/tune.yaml
