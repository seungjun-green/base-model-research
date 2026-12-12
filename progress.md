# Standard vs. learned-alpha model progress

Updated December 12, 2026. [Current experiment design](PROJECT_OUTLINE.md)

## Experiment checklist

- [x] Prepare FineWeb-Edu with the TinyLlama 32k tokenizer and upload it to Drive. The shared corpus has 3,167,907,840 training targets and 2,609,879 validation tokens. [Notebook 01](notebooks/local/01_prepare_data.ipynb)
- [x] Complete the standard 13.3M proxy sweep. All **32 of 32** trials finished. **`trial_004`** had the lowest final validation loss, **4.4548**. [Notebook 02](notebooks/02_standard_proxy_search.ipynb)
- [x] Complete the learned-alpha proxy sweep with ReLU. All 32 trials finished. Trial 006 won with final validation loss 4.8085.
- [x] Complete the current learned-alpha proxy sweep without ReLU. All 32 trials finished. **`trial_031`** had the lowest final validation loss, **4.4732**. [Notebook 03](notebooks/03_modified_proxy_search.ipynb)
- [x] Complete all 32 Modified2 trials with separate attention and FFN scalars. `trial_031` won with a final validation loss of 4.5635. [Modified2 results](results/proxy/modified2/results.csv)
- [x] Complete eight follow-ups per architecture. Standard improved to 4.4100 with `S5`. Modified2’s best follow-up, `M4`, reached 4.5878. [Follow-up results](write-up.md#eight-follow-up-trials-per-architecture)
- [ ] Train the 157.8M Standard model using μP transfer from `S5`. [Notebook 04](notebooks/04_train_standard_main.ipynb)
- [ ] Train the 157.8M Modified2 model using μP transfer from `trial_031`. [Notebook 05](notebooks/05_train_modified_main.ipynb)
- [ ] Evaluate both final checkpoints and the three pretrained references on all seven benchmarks. [Notebook 06](notebooks/06_benchmarks.ipynb)
- [ ] Compare the main models’ final validation losses and benchmark scores to assess the effect of reusing previous-layer attention and FFN outputs.

## Standard proxy results

- [All 32 trial results](results/proxy/standard/results.csv)
- [Winning hyperparameters for `trial_004`](results/proxy/standard/best_hparams.json)

- [Selected follow-up settings for `S5`](results/proxy/standard/followup/best_hparams.json)

## Modified proxy results

- [All 32 learned-alpha trial results](results/proxy/modified/results.csv)
- [Winning hyperparameters for `trial_031`](results/proxy/modified/best_hparams.json)
