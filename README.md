# hatch-finder

`hatchfinder` is a PyTorch library for locating a supplied hatch
pattern inside a masked region of a drawing. The model produces a probability
heatmap with the same spatial dimensions as the drawing.

## Installation

Install the package from PyPI:

```console
pip install hatchfinder
```

To work with the example dataset and configuration files, clone the repository
and install it in editable mode:

```console
git clone https://github.com/GreenMap-chan/hatch-finder.git
cd hatch-finder
pip install -e .
```

Python 3.11 or newer is required. PyTorch selects CPU or CUDA automatically
when `runtime.device` is set to `auto`.

## Tested environment

The project has been tested with the following versions:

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

## Pretrained weights

For fine-tuning on your own drawings, we recommend **HatchFinder 17M Base v1.0**.
It was pretrained on synthetic drawings using 896 × 896 tiles.

| Model on Hugging Face | Parameters | Download weights |
| --- | ---: | --- |
| [HatchFinder 17M Base v1.0](https://huggingface.co/GreenMap/hatch-finder-base) | 17.36M | [`hatchfinder-17m-base-v1.0.pt`](https://huggingface.co/GreenMap/hatch-finder-base/resolve/main/hatchfinder-17m-base-v1.0.pt) |
| [HatchFinder 23M](https://huggingface.co/GreenMap/hatch-finder-23m) | 23.33M | [`hatch-finder.pt`](https://huggingface.co/GreenMap/hatch-finder-23m/resolve/main/hatch-finder.pt) |

Save `hatchfinder-17m-base-v1.0.pt` in your working directory for the examples
below. The [model card](https://huggingface.co/GreenMap/hatch-finder-base#inference)
also includes a runnable example with a sample drawing, search mask, and hatch.

## Inference

Create a model from a saved `.pt` file and pass paths or Pillow images to
`infer`:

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

`drawing` and `hatch` are converted to RGB. `mask` is converted to grayscale
and binarized at `0.5`. The returned tensor contains probabilities in the
masked area and zeros outside it. When `debug_path` is provided, an overlay is
saved as `<drawing_name>_debug.png`.

By default, `infer()` uses the original image sizes. Set `imgsz` to resize a
tile while preserving its aspect ratio. An integer specifies its longest side.
A pair specifies a bounding box in **(height, width)** order. The drawing and
legend use the same scale factor, including when the tile is enlarged.

For a 1792 × 896 drawing (width × height):

| Call | Input to the model |
| --- | --- |
| `model.infer(drawing, mask, hatch, imgsz=896)` | 896 × 448 |
| `model.infer(drawing, mask, hatch, imgsz=896, rect=False)` | 896 × 896, with 224 white pixels above and below the drawing |

The default `rect=True` uses the fitted size. With `rect=False` and an explicit
`imgsz`, the drawing is centered on the requested canvas. The search mask uses
nearest-neighbor resizing and zero padding. The legend keeps its scaled size.
Both modes return the heatmap and debug overlay in the original drawing
coordinates, with heatmap values set to zero outside the original search mask.

### Reuse encoder features

Pass either or both keys when an input is reused across calls on the same model:

```python
heatmap = model.infer(
    drawing, mask, hatch,
    drawing_key=(sheet_id, tile_x, tile_y, mask_id),
    hatch_key=(legend_id, legend_scale),
    precision="fp16",
)
```

Use stable, hashable IDs. Change `drawing_key` whenever the tile pixels or
search mask change, and change `hatch_key` when the legend pixels change.
Include a document or revision ID when reusing names across different inputs.
The library uses these IDs directly and accounts for its own resizing, padding
and active inference precision. An omitted key runs that encoder on every call.

Each model retains features for its most recent keyed tile and up to 16 keyed
legends on the inference device. Legend entries are evicted in least-recently-used
order. Matching runs for each pair. With `model.pixel_correlation.enabled: true`,
the correction head uses similarity maps by default. Set `compute_maps: false`
in that block to supply zero maps and keep the decoder logits. Pass
`compute_pixel_correlation=False` or `True` to `infer()` to override this setting
for one call. A disabled correction head stays disabled.
Call `model.clear_inference_cache()` to release the features, or after editing
weights in place. Loading a state dict, entering training mode or moving the
model to another device or dtype clears both caches automatically.

## Model levels and cross-attention

`model.levels` lists the encoder stages from the original resolution to the deepest stage.
Each entry defines the drawing encoder, legend encoder and matching at that resolution.
The list length sets the model depth. Add a `transformer` under either encoder or
`cross_attention` under `matching` to enable that block at the given level.
Python uses the same structure, for example `config.model.levels[1].hatch.pool_size`.
Each entry defaults to a matching gate of 0.01. The presets explicitly use
`initial_gate: 1.0` on their deepest level.
For a new model, set `matching: null` or omit the block to skip matching at an
intermediate stage. Set `matching.enabled: false` to disable a matcher and
keep its widths, gate and attention settings for later reuse. A disabled block
can also be written as `matching: {enabled: false}`. Enabling it requires
positive `dim` and `feature_dim`. When inheriting a trained architecture, use explicit
`null` to remove its matcher. Both encoders still compute features for deeper stages. The deepest
stage of each model requires matching with positive `dim` and `feature_dim`.
Older configurations with `matching.dim: 0` also load.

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

Indices start at zero. Cross-attention requires a positive `matching.dim` divisible by
`num_heads`. Queries come from the drawing. With its `token_budget`, the model
pools the legend feature map to a grid fitted to its aspect ratio and embeds the
2D cell centers. A budget of 36 gives a 3×12 grid on an 8×32 feature map and a
6×6 grid on a large square. The short axis keeps at least two cells when the
input and budget allow it. Global matching and FiLM use the separate
`hatch.pool_size` square pool of the native legend at that level.

`cross_attention.hatch_scales` defaults to `[1.0]` and applies to all listed
levels. A new model starts with cross-attention disabled when the block is omitted.
To disable inherited cross-attention, set `matching.cross_attention: null` on its
levels and set the shared `cross_attention.hatch_scales` to `[1.0]`.
Sizes that round to the same pixel dimensions share one pass. With several
scales, each drawing location blends their matches with learned weights and
can give its weight to a zero-match option. `downsample` reduces the query
grid before comparison. The fused map is resized once and added through the
level's trainable gate. The drawing encoder and decoder run once per pair.
Keyed inference reuses the legend features for all scales. Optional pixel
correlation still uses the native legend.

On levels with `matching.lightweight: true`, the decoder receives a channel-wise product
of projected drawing and legend features. Other levels use the dense matcher
configured by `matcher_channels`.

In either encoder, `min_axis_tokens` limits pooling independently on each axis.
For example, with `downsample: 2` and `min_axis_tokens: 6`, an 8×32 map becomes
8×16. With `window_size: 14`, all but the last transformer block use 14×14 token
windows with alternating half-window offsets. The last block sees the full map
pooled by `global_downsample` (default 4) and adds global context back to the
detailed map. Omitting `window_size` keeps global attention in every block.

## Training

[`examples/recommended.yaml`](examples/recommended.yaml) is the fine-tuning
preset for [HatchFinder 17M Base v1.0](https://huggingface.co/GreenMap/hatch-finder-base).
It uses pixel correlation, skips matching at level 0, and uses a lightweight
matcher at level 1 and a dense matcher at level 2. Both encoders stay frozen
for the first two epochs.

The [`config.yaml` on Hugging Face](https://huggingface.co/GreenMap/hatch-finder-base/resolve/main/config.yaml)
uses the same settings and expects the weights next to the YAML file.
The example below passes the weights, dataset, and output paths directly to
`Train`, which resolves them relative to the current working directory.

```python
from pathlib import Path

from hatchfinder import Train, load_config

if __name__ == "__main__":
    config = load_config(Path("examples/recommended.yaml"))
    Train(
        config,
        load_model_path=Path("hatchfinder-17m-base-v1.0.pt"),
        dataset_path=Path("dataset"),
        output_path=Path("runs/training"),
    ).train()
```

To train from scratch, omit `load_model_path` and pass `freeze_epochs={}`
to `Train` so both encoders learn from the first batch.

For the bundled sample dataset, use `examples/full_config.yaml`.

```python
from pathlib import Path

from hatchfinder import Train, load_config

config = load_config(Path("examples/full_config.yaml"))
Train(config).train()
```

Relative paths in a configuration file are resolved relative to that YAML
file, not to the current working directory. Training writes the resolved
configuration, a log, `best.pt`, and `last.pt` to the configured output
directory.

By default, `output.unique_run_directory: true` creates a new run directory
when `output.directory` already exists, adding `_0`, `_1`, and so on to the
directory name. Set it to `false` to reuse the directory for a new training
run. Resuming from `training.checkpoint_path` always uses the selected output
directory without adding a suffix.

Use `training.freeze_epochs` to hold selected blocks fixed at the start of
training. Each key is an exact module path from `model.named_modules()`.
Other paths include `heatmap_decoder`, `output_comparison`,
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

Training uses BCE + soft Dice by default. To train with BCE + Tversky instead,
set `training.loss: bce_tversky`; `training.tversky_fp_weight` and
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
failure. Epoch summaries count skips and average loss over successful updates'
examples.

Set `data.imgsz` to the base resolution for both training and validation.
An integer sets the longest side. A YAML pair such as `[640, 896]` sets the
bounding height and width. The default `null` keeps the dataset resolution.
As in `infer()`, `data.rect: true` uses the fitted rectangle, and `false`
centers it on the requested canvas. The drawing and legend share the base
scale. Both search and target masks use nearest-neighbor resizing.

Training applies augmentations **after** this step. For example, a square tile
with `data.imgsz: 896` and a drawing resize factor of 1.05 reaches the model
at 941 × 941. Validation uses the base geometry directly (896 × 896 in this
example). On resume, omitted size settings come from the checkpoint. Explicit
changes to the base geometry start a fresh comparison of validation metrics.

Using `batch_size: 1` is strongly recommended when hatch images in the dataset
have different dimensions. Batches containing multiple examples pad smaller
hatch images to the largest height and width in the batch. The padding uses a
white background and may affect the hatch encoder. To retain a larger effective
batch without padding multiple hatch images together, keep `batch_size: 1` and
raise `gradient_accumulation_steps` instead. This is not a concern when all
hatch images in the dataset have the same dimensions, in which case a larger
batch size can be used.

`best.pt` and `last.pt` are resumable training checkpoints. To create a smaller
model-only file for inference:

```python
from pathlib import Path

from hatchfinder import convert_checkpoint_to_model

convert_checkpoint_to_model(
    Path("runs/full_sample/best.pt"),
    Path("runs/full_sample/model.pt"),
)
```

### Tune training on multiple GPUs

Start from an ordinary training config and describe the search in a separate
[`tune.yaml`](examples/tune.yaml). Both paths in its `tune` section are
relative to that file. Dataset and weight paths in the base config are
relative to the base config. The standard installation includes Optuna for TPE.

```shell
python -m hatchfinder.tune examples/tune.yaml --dry-run
python -m hatchfinder.tune examples/tune.yaml
```

`devices: [0, 1]` runs one independent training process per GPU on the same
machine. Indices refer to devices visible to the launching process, including
an existing `CUDA_VISIBLE_DEVICES` mask. Use `[0]` for one GPU or `[cpu]` for
a CPU study. A successful control run counts toward `max_trials`. Failed
workers count toward `max_attempts`.
Each new trial uses the original weight source, a fresh optimizer and the
training seed from the base config. To change the architecture when starting
from pretrained weights, use `training.load_new_model_config: true`.

| Algorithm | Selection |
|---|---|
| `coordinate` | Tests one parameter at a time in YAML order. Free devices share the current sweep. Once all its candidates finish, an improvement greater than `coordinate.min_delta` restarts the search at the first parameter. A full pass without improvement ends the study. |
| `random` | Samples unique combinations until the budget or search space is exhausted. |
| `evolution` | Starts with random samples. After `evolution.population_size` successful in-domain trials, combines two distinct parents from the best results using BLX-α crossover and mutation. |
| `tpe` | Starts with random samples, then uses Optuna TPE once `tpe.startup_trials` in-domain results are available. Running trials are taken into account when allocating another GPU. |

Every entry in `parameters` sets the same value at all its `paths`. Use separate
entries for independent changes. Paths can address list entries such as
`model.levels[2].drawing.transformer.dropout` or whole values such as `model.matcher_channels`
with `values: [[256, 64], [256, 128]]`. Each entry takes one of these domains.

- `values: [0, 1, 2]` supplies explicit alternatives.
- `range: {min: 0.0002, max: 0.0005, step: 0.00005}` supplies the grid
  `min + k * step <= max`. For integer parameters use an integer step.
- `range: {min: 0.0001, max: 0.001, scale: log}` supplies a continuous range
  for random, evolutionary and TPE searches. The default scale is `linear`.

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

For an integer field, `range: {min: 3, max: 7}` uses a step of one. All four
algorithms filter the grid by the active architecture. For example, that range
offers kernel sizes 3, 5 and 7. A channel range of 48–64 offers 48, 56 and 64
with eight GroupNorm groups, and 48 and 64 with sixteen groups. Attention heads
must divide their feature width. An explicit `step` further narrows the grid.

To search model depth, use the integer search path `model.num_levels` with
values such as `[2, 3, 4]`.
Parameters belonging to deeper levels or disabled
blocks are skipped. Shortening a model drops the blocks on the omitted stages.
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

The study stores the original `tune.yaml` verbatim, a resolved `base_config.yaml`,
per-trial configs and checkpoints, and a ranked `results.csv`. The table records
initial validation loss, best finite loss, epoch (including fractional epochs)
and the winning checkpoint path for each completed trial. Epoch zero denotes
the starting weights. A trial requires a finite validation after training starts
to enter the ranking. Use `best_config.yaml` to repeat the winning training.

Run the same command with `resume: true` after an interruption. Completed trials
are reused. An interrupted worker continues from its most advanced committed
checkpoint, or restarts from the original weights if it has no checkpoint.
You can change the devices and increase the budget. The search settings, base
configuration, starting weights and dataset manifests are checked on resume.
With asynchronous algorithms the order of completed trials can affect subsequent
suggestions even with a fixed search seed.

## Dataset structure

A dataset must contain separate `train` and `valid` splits. Each split has a
JSON Lines manifest with paths to drawings, legends and targets. Datasets with
saved search windows also supply search masks, as shown below.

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
dataset root:

```json
{"drawing":"train/drawing/0001.png","search_mask":"train/search_mask/0001.png","hatch":"train/hatch/0001.png","target":"train/target/0001.png"}
```

- `drawing` is an RGB drawing.
- `search_mask`, when supplied, is a grayscale mask of the area in which to search.
- `hatch` is an RGB image of the hatch pattern to find.
- `target` is a grayscale ground-truth mask. White pixels mark matches; an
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
  match across the **entire tile**. An empty target means the legend is absent
  everywhere on that tile. The loader generates a window and clips the target
  to it when it samples the training row.

The defaults for the optional mode are shown in
[the complete configuration](examples/full_config.yaml). With
`negative_fraction: 0.20` and `outside_window_share_of_negatives: 0.50`,
training draws about 80% positives, 10% pairs with an absent legend, and 10%
pairs with the legend visible only outside the window. The trainer logs the
observed proportions among generated windows per epoch. Rows with whole-tile
targets must supply each requested source pool.

Window dimensions satisfy `area_fraction_min/max` relative to the whole tile
and `aspect_ratio_min/max` in width divided by height. `min_margin_fraction`
applies independently to both axes. `min_positive_pixels` counts matching
pixels inside a positive window at the augmented drawing resolution, before
batch padding. Both negative types have zero matching pixels inside the window.
`full_tile_probability` selects the whole tile for positive and absent-legend
samples, overriding the rectangular size and margin limits for that draw.
When the base canvas adds padding, window fractions and margins use the
bounding box of the transformed drawing content. Generated rectangles stay
entirely inside that content, including after affine transforms. A full-tile
search covers all of the content and gives the padding zero weight.

Validation uses the stored window when supplied. For three-file validation
rows the loader generates a repeatable window using the augmentation seed and
manifest row index, keeping each original pair and its positive or absent type.
To evaluate outside-window negatives at fixed locations, include their saved
validation search masks.

On checkpoint resume, explicit window settings override saved settings. The
two training sampling fractions preserve the best metric and patience. Changing
settings that affect generated validation windows resets that comparison.

## Sample dataset

[`examples/sample_dataset`](https://github.com/GreenMap-chan/hatch-finder/tree/main/examples/sample_dataset)
contains 20 training and 10 validation examples. It is intentionally small and
is only suitable for checking the data pipeline and training loop, not for
training an accurate model. Each split contains an equal number of positive and
negative examples. The sample dataset is stored in the GitHub repository and is
not installed by `pip`.

The minimal CPU configuration in
[`examples/smoke_test.yaml`](https://github.com/GreenMap-chan/hatch-finder/blob/main/examples/smoke_test.yaml)
uses a reduced model and runs one epoch on this sample dataset. From the
repository root:

```python
from pathlib import Path

from hatchfinder import Train, load_config

config = load_config(Path("examples/smoke_test.yaml"))
Train(config).train()
```

Training output is written to `runs/sample`.

The full example configuration is available at
[`examples/full_config.yaml`](https://github.com/GreenMap-chan/hatch-finder/blob/main/examples/full_config.yaml).

## Architecture experiments with trained weights

Set `training.load_new_model_config: true` to start a new experiment using either
`load_model_path` or `checkpoint_path` as the weight source (specify only one).
The source must include its model configuration; bare state dictionaries are not
supported in this mode. Paths in YAML are relative to that YAML file.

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

Compatible layers retain their trained weights; new or incompatible layers keep
their normal initialization, including biases. Decoder blocks are matched by
encoder level, and matcher output layers are matched separately from hidden
layers. Changing attention head counts resets the affected attention, including
its output projection. Changing stride, downsample or dropout retains compatible
weights. Existing learned gates are retained; `initial_gate` applies to new
branches. A new transformer or cross-attention branch can use `initial_gate: 0.0`
to initially preserve the original predictions. Adding blocks inside an existing
transformer does not provide that guarantee.

The run prints and logs the configuration differences, transferred/initialized
layers, unused source layers, and transferred parameter count. Optimizer,
scheduler, epoch count and early stopping start fresh. A unique output directory
is always used, even when `unique_run_directory` is false. The resolved config
records the source path, and new checkpoints contain the full resulting model
configuration, so inference and ordinary resume do not require the source file.
To resume this experiment normally, pass its new checkpoint with
`load_new_model_config: false`. The default `false` preserves ordinary loading
and resume behavior. Initial validation runs before training as usual.

## License

Licensed under the Apache License 2.0. See
[`LICENSE`](https://github.com/GreenMap-chan/hatch-finder/blob/main/LICENSE).
