# Experiment log

## Standard proxy hyperparameter sweep

All **32 trials completed**. **`trial_004`** had the lowest final validation loss (**4.4548**), followed by `trial_006` at 4.6281. The median was 5.3231 and the highest was 7.0515.

Each run trained the same 13,326,336-parameter standard proxy from scratch on 266,526,720 TinyLlama-tokenized FineWeb-Edu targets (20 per parameter). The sweep used seed 42, a context length of 2,048, and a global batch of 128 sequences. Each trial ran 20 validations. Selection used held-out cross-entropy at the end of the full token budget. [Training notebook](notebooks/02_standard_proxy_search.ipynb) · [Trial manifest](experiments/trials_seed42.json)

Later architecture experiments reused `trial_000`. Its standard-proxy reference is **5.7894** at the full budget (rank 25 of 32).

### Results ranked by final validation loss

Hyperparameters are rounded for display. The CSV preserves every sampled value and the JSON records the winning configuration. [Full-precision results](results/proxy/standard/results.csv) · [Winning settings](results/proxy/standard/best_hparams.json)

| Rank | Trial | Final validation loss ↓ | Peak learning rate | Init multiplier | Embedding multiplier | Output multiplier | Attention multiplier |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | `trial_004` | 4.4548 | 0.018805 | 0.51174 | 8.7377 | 2.9742 | 2.1638 |
| 2 | `trial_006` | 4.6281 | 0.017151 | 8.6103 | 0.44838 | 0.69826 | 0.91906 |
| 3 | `trial_008` | 4.6696 | 0.0020486 | 4.6276 | 2.515 | 0.59438 | 2.5124 |
| 4 | `trial_019` | 4.6894 | 0.0077776 | 0.52921 | 0.14973 | 0.34676 | 3.599 |
| 5 | `trial_028` | 4.6917 | 0.0028839 | 0.95811 | 7.5102 | 1.22 | 0.92913 |
| 6 | `trial_023` | 4.7139 | 0.03714 | 3.2888 | 2.7474 | 0.82838 | 1.4233 |
| 7 | `trial_012` | 4.7323 | 0.010121 | 0.87537 | 1.3504 | 2.0849 | 1.4528 |
| 8 | `trial_001` | 4.8592 | 0.084502 | 3.3287 | 3.7336 | 0.35662 | 0.87148 |
| 9 | `trial_020` | 4.9799 | 0.053179 | 2.5085 | 0.3402 | 3.6724 | 2.166 |
| 10 | `trial_030` | 4.9900 | 0.030121 | 6.199 | 0.19076 | 1.1616 | 0.33781 |
| 11 | `trial_021` | 5.0345 | 0.014147 | 0.792 | 0.35033 | 0.32659 | 3.0534 |
| 12 | `trial_031` | 5.0745 | 0.010393 | 0.36515 | 2.0837 | 1.8764 | 2.1061 |
| 13 | `trial_015` | 5.1641 | 0.00069848 | 0.38653 | 2.1078 | 1.1713 | 2.1971 |
| 14 | `trial_016` | 5.1721 | 0.0098388 | 0.64979 | 4.2466 | 0.39719 | 0.26625 |
| 15 | `trial_011` | 5.2836 | 0.021988 | 0.82762 | 1.3724 | 0.36836 | 0.34344 |
| 16 | `trial_024` | 5.2950 | 0.0056532 | 1.9939 | 0.14753 | 0.79181 | 0.28057 |
| 17 | `trial_009` | 5.3513 | 0.025959 | 0.5956 | 0.37727 | 1.6586 | 0.36831 |
| 18 | `trial_022` | 5.3516 | 0.0023299 | 0.25394 | 0.40918 | 1.2456 | 0.40813 |
| 19 | `trial_025` | 5.3821 | 0.0030337 | 0.4568 | 0.19456 | 0.333 | 1.2751 |
| 20 | `trial_013` | 5.4215 | 0.0045787 | 1.3135 | 0.40542 | 0.2723 | 0.83907 |
| 21 | `trial_003` | 5.4304 | 0.00048053 | 1.2858 | 0.13416 | 2.4803 | 1.4406 |
| 22 | `trial_010` | 5.4884 | 0.00039785 | 0.10345 | 3.7484 | 1.5794 | 1.7662 |
| 23 | `trial_002` | 5.5143 | 0.0012954 | 7.1372 | 1.9397 | 2.4471 | 0.8548 |
| 24 | `trial_029` | 5.6425 | 0.00063231 | 0.4604 | 1.0999 | 0.84419 | 0.26544 |
| 25 | `trial_000` | 5.7894 | 0.020983 | 0.75467 | 5.2143 | 1.7284 | 0.32459 |
| 26 | `trial_018` | 5.8992 | 0.00028638 | 2.4697 | 0.78039 | 0.71901 | 0.57676 |
| 27 | `trial_014` | 5.9373 | 0.00044031 | 0.65623 | 5.091 | 0.47822 | 0.29386 |
| 28 | `trial_026` | 6.0524 | 0.00032492 | 7.0834 | 1.4525 | 0.65405 | 1.2867 |
| 29 | `trial_005` | 6.2363 | 0.00038363 | 0.85791 | 0.12235 | 0.38346 | 1.6612 |
| 30 | `trial_007` | 6.3699 | 0.00037018 | 0.1819 | 0.89415 | 0.46899 | 1.6013 |
| 31 | `trial_017` | 6.6429 | 0.00018627 | 2.7843 | 0.83899 | 0.39096 | 1.0029 |
| 32 | `trial_027` | 7.0515 | 0.00011706 | 8.2626 | 0.92174 | 2.19 | 0.31445 |

## Modified proxy sweep with learned alpha and no ReLU

All 32 trials completed with the same hyperparameter combinations as the standard sweep. Layers 2–28 used `h = x + current_attention + alpha * previous_attention`, with one learned scalar per layer and the standard SwiGLU FFN. The lowest final validation loss was **4.4732** on **`trial_031`**. [Sweep notebook](notebooks/03_modified_proxy_search.ipynb) · [Trial results](results/proxy/modified/results.csv) · [Winning settings](results/proxy/modified/best_hparams.json)

## Earlier trial 000 gate experiments

These observations come from the shared Colab output. The residual + tanh entry records an intermediate validation.

| Proxy architecture | Observed outcome |
|---|---|
| Original GELU-gated proxy (attention and FFN gates) | Diverged at update 16 with a nonfinite gradient norm. The last completed update was 15. |
| Add previous output (`add_previous`) | Diverged at update 18 with a nonfinite gradient norm. |
| Learn the scale of the previous output (`scale_previous`) | Diverged at update 17 with a nonfinite gradient norm. |
| Multiply by the projected previous output (`multiply_previous`) | Validation loss was 10.3735 at update 47, the uniform-prediction level for 32,000 tokens. The run was interrupted after 64 updates with a last logged gradient norm of zero. |
| Direct residual + tanh gate | Validation loss fell from 7.4474 at update 51 to 7.4131 at update 204. All four gate matrices in layers 14 and 28 had zero gradient RMS at the printed updates 50, 100, 150, and 200. |

[Original gated proxy gradient measurements](results/diagnostics/original_modified_trial_000/gradient_measurements.zip) · [Three-variant comparison notebook](notebooks/compare_gate_variants.ipynb) · [Residual + tanh notebook](notebooks/trial_000_residual_tanh_proxy.ipynb)
