# Colab and RTX PRO 6000 workflow

## Runtime

In hosted Colab, select **CPU** for notebook 01 and **RTX PRO 6000** for the
training, profiling, and benchmark notebooks. Run **Experiment storage** in each notebook and approve the Google Drive mount.
The cell prints the notebook's experiment folder.

Allow about 12.7 GB of runtime disk for corpus preparation or full main training,
plus room for download caches. FP32 model weights, gradients, and two Adam moments
occupy roughly 2.5 GB for a main model before activations, logits, and overhead.
Each main-model checkpoint uses about 1.9 GB on Drive for the FP32 weights and
two Adam moments. Budget about 38 GB per main model, or 76 GB for both, plus the corpus.

Notebook 00 reports the GPU, runs CPU correctness checks, records activation
magnitudes across widths, and profiles all four models in one cell. If a profile
runs out of memory, reduce `MICROBATCH_SIZE` in that cell and rerun it. Each proxy and main training notebook has its own microbatch control. Main runs default to 4 sequences per microbatch and restore their saved settings on resume. The global batch size stays at 128.

## GitHub and environment

Open notebook 00 in Colab, mount Drive, and run the setup cell. All hosted notebooks
use [seungjun-green/base-model-research](https://github.com/seungjun-green/base-model-research).
The first setup in a new experiment saves the current commit of the repository's
default branch in `source.json` on Drive. Later notebooks and fresh runtimes reuse
that commit automatically. Use a new `EXPERIMENT` name to pick up a newer revision.

Setup uses Colab's current Python and keeps its installed PyTorch build. It
installs the project in that runtime and reuses compatible dependencies. Notebook
06 adds the evaluation harness. Run setup again when you connect to a fresh VM.
Each training run records its package versions in `run.json`. To resume an
existing run, use the recorded PyTorch, NumPy, and μP versions. Older
virtual-environment snapshots remain on Drive for reference.

The default workspace is `/content/bmr` where `/content` exists, otherwise
`~/bmr-workspace`. On a local/remote runtime choose a persistent SSD directory.
The hosted runtime can be replaced between notebooks. The checkout, installed
packages and local dataset cache are disposable. Mounting Drive again
reopens the saved experiment. All notebooks launch the same Python package.

## Notebook order

1. `00_setup_and_checks.ipynb`: inspect environment and diagnostics; profile the four shapes.
2. `01_prepare_data.ipynb`: prepare the common dataset once.
3. `02_standard_proxy_search.ipynb`: standard family's 32 trials.
   Before notebook 03, run [the Hugging Face upload notebook](https://colab.research.google.com/github/seungjun-green/base-model-research/blob/main/notebooks/01_upload_data_to_hf.ipynb) once on a Colab CPU. Give it a write token. It uploads the prepared Drive corpus to the private dataset `<your-HF-username>/bmr-fineweb-edu-tinyllama`.
4. `03_modified_proxy_search.ipynb` runs the standard proxy's 32 combinations with `h = x + current_attention + alpha * previous_attention`. Layers 2–28 each learn one scalar. Layer 1 and the SwiGLU FFN use the standard residual updates.
5. `04_train_standard_main.ipynb` trains Standard using the follow-up winner `S5`.
6. `05_train_modified_main.ipynb` trains Modified2 using `trial_031` from its original 32 trials. Layers 2–28 learn separate attention and FFN scalars.
7. `06_benchmarks.ipynb` scores the completed Standard and Modified2 main checkpoints alongside three pretrained references.

With your original `My Drive/bmr/data/fineweb_edu` upload, open the [optional 158M timing notebook](https://colab.research.google.com/github/seungjun-green/base-model-research/blob/main/notebooks/time_standard_main.ipynb)
on the RTX PRO 6000. It trains one standard main model with a seeded random draw from the shared trials.
Colab decodes the original Qwen tokens and re-encodes documents with TinyLlama on demand.
The ETA includes this conversion. Checkpoints and metrics go under `My Drive/bmr/runs/standard_158m_timing_fineweb_edu/`.

In hosted Colab, the first code cell in notebooks 02 and 03 mounts Google Drive for results. In the next cell,
set `MICROBATCH_SIZE`, `RUN_SMOKE`, and `RUN_FULL`. Notebook 02 defaults to 4 sequences
and notebook 03 defaults to 16. A manual size must divide 128.
To run a fresh sweep with a different size, choose a new `EXPERIMENT` in the storage cell
and use that name in subsequent notebooks for that experiment.
Notebook 02 enables only `RUN_SMOKE`, which trains trial 000 on 20 tokens per
parameter (about 267 million tokens) and validates 20 times. For the full search,
set `RUN_SMOKE = False` and `RUN_FULL = True`. A completed trial 000 counts toward
the 32, leaving 31 trials. Enabling both runs trial 000 first and then the remaining trials.

Notebook 03 enables the full sweep by default. All 32 trials, including trial 000, run
under the no-ReLU architecture. On rerun the sweep skips its finished trials.
In RunPod JupyterLab, open notebook 03 on the GPU Pod and select **Run All Cells**.
Use a read token for the same Hugging Face account, through `HF_TOKEN` or the hidden prompt.
The notebook downloads and verifies about 1.3 GB of training and validation shards,
reuses them across trials, and saves results under `/workspace/bmr/runs/`.
Find `results.csv`, `best_hparams.json`, and per-trial metrics under
`My Drive/bmr/runs/learned_alpha_no_relu_proxy_sweep/proxy/previous_attention_with_alpha/`.
The earlier ReLU sweep used `My Drive/bmr/runs/learned_alpha_proxy_sweep/`.

Notebooks 02–05 display a tqdm bar for optimizer updates with training loss, tokens
per second, and estimated time remaining. A resumed main run starts the bar at its saved step.
The full proxy searches also show how many of the 32 trials have finished.

Use one training process per GPU. Every full trial or main run validates on the same
held-out split at 5%, 10%, …, 100% of its one-pass budget. Reopening a sweep skips
terminal trials. An unfinished proxy trial restarts from its seed. Rerunning
notebook 04 or 05 restores the latest main checkpoint and continues with the next
optimizer update. Work since that save is repeated. Before the first validation,
the main run restarts from its seed.

## Google Drive

Hosted notebooks use `drive.mount("/content/drive")`. Keep `USE_GOOGLE_DRIVE = True`
in the **Experiment storage** cell. Notebook 01 prepares the corpus on the runtime SSD, then copies the
tokenizer, manifest, and verified shards to `My Drive/bmr/data/fineweb_edu_tinyllama/`
(about 12.7 GB). Before either proxy mode in notebook 02 starts, it copies the training shards
covering its token budget and the validation split into `/content/bmr/data/proxy_shards/`
(about 1.3 GB combined). Run **Copy proxy data from Google Drive to /content** after setup.
Its tqdm bar shows how many shards are ready. All trials on that runtime read
those local files. A fresh runtime
needs a fresh copy. If the full corpus is already prepared on the runtime, training uses it directly.
Main training copies and verifies shards on first use. A resumed main run fetches the shards
it needs from its saved token position. An existing, larger TinyLlama corpus works as well:
each run reads only its assigned training prefix.
If tokenization itself was interrupted, rerunning starts it again in a fresh temporary directory.
Notebook 06 reads just the saved tokenizer.

The standard and original gated runs use `My Drive/bmr/runs/standard_vs_gated_160m_tinyllama/`. To continue
an existing experiment, use its original folder name for `EXPERIMENT` in all notebooks.

| Notebook | Output in the experiment folder |
| --- | --- |
| 00 | Environment, diagnostic reports and GPU profiles |
| 02–03 | Each family's proxy metrics, trial results and winning `best_hparams.json` |
| 04–05 | All 20 validation checkpoints per main model, the latest checkpoint pointer, metrics and final result |
| 06 | Per-model/task results and `comparison.csv` in `benchmarks/` or `benchmarks_debug/` |

Each checkpoint contains the updated weights, optimizer state and position in the
training stream. The 20th includes the last gradient update. Notebook 06 loads
that final checkpoint from each completed run.

Notebooks 04 and 05 include their selected proxy records and verify the shared training settings and dataset fingerprint. On RunPod they can download the full prepared corpus using `HF_TOKEN`. Their outputs go under `runs/standard_vs_modified2_160m/main/standard/` and `runs/standard_vs_modified2_160m/main/modified2/`, relative to `My Drive/bmr` on Colab or `/workspace/bmr` on RunPod.
Earlier weights-only files can still be evaluated with their original protocol.

For a self-hosted runtime with local storage, set `USE_GOOGLE_DRIVE = False` and choose a persistent
`BMR_WORKSPACE`. Command-line users with an authenticated `rclone` remote
can use `bmr train --remote`, `bmr sweep --remote`, or `bmr sync` for backups.

## Hugging Face checkpoint backups

In notebooks 04 and 05, `UPLOAD_TO_HF = True` backs up the local validation checkpoints while training continues. Use a write-capable `HF_TOKEN` with permission to create or update the private model repository `<your-HF-username>/bmr-main-checkpoints`. The notebook prints the link to the run folder. Standard and Modified2 use separate folders, with one subfolder per run fingerprint. Allow about 38 GB of Hub storage per model.

Each upload publishes the checkpoint files together with `checkpoints/latest.json` and `run.json`. A finished run also publishes `result.json` and `metrics.jsonl`. Wait for the training cell to finish before stopping the pod. If an upload fails, rerunning the updated notebook on the same volume catches up from the local files.

To restore on a fresh RunPod volume, download the contents of the linked run folder to `/workspace/bmr/runs/standard_vs_modified2_160m/main/standard/` or `main/modified2/` under the same experiment. Place the backed-up `source.json` in `/workspace/bmr/runs/standard_vs_modified2_160m/` before running notebook setup. Use the package versions recorded in `run.json`. The training cell detects the restored run and resumes from its latest checkpoint.

