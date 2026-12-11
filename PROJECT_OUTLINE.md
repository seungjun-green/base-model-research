# Base Model Architecture Research Project

Updated December 8, 2026. Both 32-trial proxy sweeps are complete. [Experiment progress and saved results](progress.md)

## 1. Research objective

The new proxy tests reuse on **both** residuals. For layers 2–28 it adds `alpha_attn * previous_attention` to the attention sum and `alpha_ffn * previous_ffn` to the FFN sum. The two weights are independently trained scalars initialized at zero. Layer 1 uses ordinary residuals. This 13,326,390-parameter proxy has its own 32-trial sweep on the same hyperparameter list. [Attention and FFN sweep notebook](notebooks/03_attention_ffn_alpha_proxy_search.ipynb)

In the completed attention-only comparison, the standard proxy used its ordinary attention residual. The modified proxy added the preceding layer’s attention output to that sum, weighted by one learned scalar per layer. Both used the same SwiGLU FFN residual. The tables below describe that comparison.

Compare the two families on the same 32 hyperparameter combinations, then transfer each winner to a matching main model with μP. The standard main model is configured. The learned-alpha main model below is the proposed scale-up. Notebook 05 still runs the earlier GELU-gated model and requires a winner from that family. [Notebook 05](notebooks/05_train_modified_main.ipynb) · [Current main config](configs/models/modified_main.yaml)

## 2. Model configurations

| Setting | Standard proxy | Modified proxy | Standard main | Modified main (proposed) |
|---|---:|---:|---:|---:|
| Decoder layers | 28 | 28 | 28 | 28 |
| Hidden width | 144 | 144 | 576 | 576 |
| Query heads | 16 | 16 | 16 | 16 |
| KV heads | 8 | 8 | 8 | 8 |
| Head dimension | 18 | 18 | 72 | 72 |
| FFN intermediate dimension | 432 | 432 | 1,728 | 1,728 |
| Vocabulary size | 32,000 | 32,000 | 32,000 | 32,000 |
| Learned previous-attention scalars | 0 | 27 | 0 | 27 |
| Total unique parameters | 13,326,336 | 13,326,363 | 157,814,784 | 157,814,811 |

The standard main model adapts Qwen3 to a 32,000-entry TinyLlama vocabulary. Both proxy families use causal grouped-query attention, pre-norm RMSNorm, QK normalization, RoPE, a SwiGLU FFN, and tied input/output embeddings. Scaling from proxy to main multiplies the hidden width, head dimension, and FFN width by four. Depth and head counts stay fixed. [Qwen3 reference configuration](https://huggingface.co/Qwen/Qwen3-0.6B-Base/blob/main/config.json)

## 3. Decoder block in the proxy comparison

In the equations below, `x` is the current layer’s input. `previous_attention` is the preceding layer’s attention output **after its output projection and before residual addition**. The model passes that tensor directly to the next layer, preserving its gradients.

| Operation | Standard proxy | Modified proxy (`previous_attention_with_alpha`) |
|---|---|---|
| Current attention | `current_attention = Attention(RMSNorm(x))` | Same |
| Attention residual, layer 1 | `h = x + current_attention` | Same |
| Attention residual, layers 2–28 | `h = x + current_attention` | `h = x + current_attention + alpha * previous_attention` |
| Block output, all layers | `output = h + SwiGLU_FFN(RMSNorm(h))` | Same |

Each layer from 2 through 28 learns its own scalar `alpha`, initialized to zero and shared across the batch, sequence positions, and hidden dimensions. The attention sum goes directly into the FFN’s RMSNorm without a ReLU. Layer 1 has no predecessor and therefore no alpha. The 27 scalars account for the entire parameter difference between the proxies. [Decoder implementation](src/base_model_research/models.py) · [Modified proxy config](configs/models/modified_proxy.yaml)

### Earlier architecture experiments

The earlier ReLU variant applied `ReLU(x + current_attention + alpha * previous_attention)`. The original GELU-gated design replaced both identity residuals with learned products. Its attention gate multiplied two projections elementwise, `GELU(W1(x)) ⊙ W2(previous_attention)`, with an analogous gate on the previous FFN output. It used four new matrices per layer and narrower attention and FFN projections. The main config still labeled `modified` implements this original design. [ReLU experiment notebook](notebooks/trial_000_previous_attention_relu_with_alpha_proxy.ipynb) · [Legacy main config](configs/models/modified_main.yaml)

## 4. Dataset and shared training settings

| Setting | Agreed choice |
|---|---|
| Dataset | [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) |
| Tokenizer for all models we train | TinyLlama 32k tokenizer |
| Training objective | Next-token prediction |
| Context length | **2048 tokens** |
| Global batch size | **128 sequences per optimizer update** |
| Tokens per full optimizer update | **262,144** |
| Random seed | **42 for every run** |
| Input/output embedding weights | Tied; count the shared matrix once |

Use microbatches and gradient accumulation as needed to reach the global batch size. Use a shared held-out validation set for both model families.

Each trial or main run makes one pass through its assigned 20P training-token budget. Evaluate validation loss at 20 evenly spaced optimizer boundaries, including the final update. Proxy trials save metrics only. Each main run saves its model weights and optimizer state after every validation and keeps all 20 checkpoints. Resume training from the latest saved validation. Benchmark the final checkpoint from each completed main run.

## 5. Token budgets: retain the 20× rule

For every proxy trial and every main-model run:

$$
\text{training tokens}=20\times\text{actual total unique model parameters}
$$

Use each model's actual parameter count, including the shared embedding matrix once.

| Model | Training tokens per run | Training runs |
|---|---:|---:|
| Standard proxy | 266,526,720 (~0.267B) | 32 |
| Modified proxy | 266,527,260 (~0.267B) | 32 |
| Standard main | 3,156,295,680 (~3.156B) | 1 |
| Modified main (proposed) | 3,156,296,220 (~3.156B) | 1 |

Total planned training runs: **64 proxy trials + 2 main runs = 66 runs**. Use the single fixed seed, 42.

## 6. Hyperparameters to tune

Search the following five hyperparameters:

| Hyperparameter | Meaning | Search range |
|---|---|---:|
| Base peak learning rate | Base Adam learning-rate setting, before μP's parameter-group scaling | 0.0001–0.1 |
| Initialization multiplier | Scales initial random weights | 0.1–10 |
| Embedding multiplier | Multiplies token vectors after embedding lookup | 0.1–10 |
| Output multiplier | Multiplies final next-token scores before softmax | 0.25–4 |
| Attention multiplier | Multiplies attention scores before attention softmax | 0.25–4 |

These are fixed scalar settings chosen through proxy trials, rather than extra scalar parameters learned during a run.

### 6.1 What the embedding and output multipliers do

- **Embedding multiplier:** after looking up a token's vector, multiply every entry by the chosen number before it enters the decoder.
- **Output multiplier:** after computing the vocabulary scores, multiply every score by the chosen number before softmax.

For example, an embedding multiplier of 2 changes `[0.2, -0.4]` into `[0.4, -0.8]`. An output multiplier of 2 changes scores `[1, 2, 3]` into `[2, 4, 6]`.

The two multipliers act on different computed values even though the underlying input/output weight matrix is shared. The shared matrix's initialization and learning rate are controlled by the global initialization multiplier and base learning-rate setting; the input and output uses do not receive separate matrix initializations or learning rates.

These two tunable multipliers are additions to the standard Qwen3 implementation for our μP experiment. Apply them to **both** model families.

### 6.2 How to generate 32 combinations

Use **log-uniform random sampling**, following the μP paper's GPT-3 proxy-search method:

| Hyperparameter | Sampling rule |
|---|---|
| Base peak learning rate | Draw an exponent uniformly from −4 to −1; calculate 10 to that power |
| Initialization multiplier | Draw an exponent uniformly from −1 to 1; calculate 10 to that power |
| Embedding multiplier | Draw an exponent uniformly from −1 to 1; calculate 10 to that power |
| Output multiplier | Draw an exponent uniformly from −1 to 1; calculate 4 to that power |
| Attention multiplier | Draw an exponent uniformly from −1 to 1; calculate 4 to that power |

One combination contains one sampled value for each of the five hyperparameters. Repeat 32 times using **seed 42**. For example, a learning-rate exponent of −2.5 produces approximately 0.00316.

Test the **same 32 sampled combinations on both proxy families**. The standard and modified proxies therefore each receive 32 trials. The number 32 is our agreed search budget.

The original paper's GPT-3 search calls the output/attention knobs **temperatures**, which are reciprocals of the multipliers used here. Reciprocating those log-uniform distributions leaves the same 0.25–4 bounds and sampling distribution. The paper also searched a relative-position embedding multiplier; our agreed five-knob search uses Qwen3's RoPE and excludes that extra knob. See [μP Appendix F.4](https://arxiv.org/html/2203.03466#A6.SS4).

## 7. Proxy evaluation and model selection

Evaluate proxies by **held-out next-token cross-entropy**. Monitor training loss and stability as well.

- Select the lowest-validation-loss combination independently for the standard family.
- Select the lowest-validation-loss combination independently for the modified family.

Proxy benchmark evaluation is unnecessary. The purpose of these models is to select hyperparameters for their corresponding main models.

## 8. Optimizer settings

| Setting | Agreed value |
|---|---|
| Optimizer | Adam with μP scaling, using `mup.MuAdam` |
| Adam betas | (0.9, 0.95) |
| Adam epsilon | 1e-8 |
| Weight decay | 0 |
| Global gradient-norm clipping | 1.0 |

Keep these settings fixed across trials and families. The base peak learning rate is one of the five searched hyperparameters.

## 9. μP transfer from proxy to main model

Transfer each proxy family's winning hyperparameters to its corresponding main model. Initialize fresh main-model weights; the transferred objects are the selected hyperparameter settings.

The width multiplier is **576 / 144 = 4**. The learned-alpha proxy winner requires a main configuration from the same family.

### 9.1 Hidden weights

The attention and FFN projection matrices grow in width. At four times their proxy fan-in, μP scales these hidden weights as follows. Each previous-attention alpha remains a scalar at either width.

| Quantity | Main-model setting relative to its proxy |
|---|---|
| Hidden-weight initialization variance | Divide by 4 |
| Hidden-weight initialization standard deviation | Divide by 2 |
| Hidden-weight Adam learning rate | Divide by 4 |

Keep the chosen base hyperparameter constants; μP produces the corresponding parameter-group scaling. Input-like and normalization parameters follow their appropriate μP rules. Use the [official μP library](https://github.com/microsoft/mup), including base-shape registration, μP initialization, `MuAdam`, and a shared readout for tied embeddings.

### 9.2 Shared embedding/output matrix: both uses

Qwen3 uses one shared matrix for input embeddings and the output vocabulary projection. Use μP's equivalent **Table 8 formulation**, which supports this weight sharing.

| Item | Proxy: width 144 | Main: width 576 |
|---|---|---|
| Width multiplier | 1 | 4 |
| Shared matrix initialization variance | Selected proxy value | Same variance |
| Shared matrix Adam learning rate | Selected proxy value | Same learning rate |
| Input computation | Embedding lookup × selected embedding multiplier | Same operation and same selected multiplier |
| Output computation | Raw vocabulary scores × selected output multiplier | Raw vocabulary scores × the same selected output multiplier, then **divide by 4** |

The output division occurs **after** the shared matrix is used to compute scores. It changes the output computation, while the input lookup uses the shared matrix without that division. Both uses contribute gradients to the same matrix.

The additional **1/4 is calculated from the width ratio; it is not a searched hyperparameter**. The separate-output initialization/LR rows in the summary's table are replaced by the shared-weight formulation for this matrix. See [μP Table 8 and Appendix B.1](https://arxiv.org/html/2203.03466).

### 9.3 Attention scaling

Use μP's **1 / head_dimension** attention-score factor with the selected attention multiplier. Head dimension grows from 18 to 72, while the chosen attention multiplier stays fixed.

## 10. Cosine learning-rate schedule

Use cosine learning-rate decay. **Each run's schedule must span that run's complete training duration**, computed from its own 20× parameter token budget and the global batch size.

| Model | Approximate optimizer updates, rounding up |
|---|---:|
| Standard proxy | 1,017 |
| Modified proxy | 1,017 |
| Standard main | 12,041 |
| Modified main (proposed) | 12,041 |

Recompute schedule duration for each model size. Preserve μP's parameter-group learning-rate ratios when applying the scheduler.

During implementation on 2026-11-12, the user selected **1% warmup** and cosine decay to **10% of the peak learning rate**. Apply these settings to both families and all model sizes. Warmup spans 1% of each run's own total optimizer updates (rounding up).

### Qwen3's published learning rate

The **Qwen3 Technical Report does not disclose an exact numerical pretraining learning rate for Qwen3-0.6B**. Section 3.2 describes selecting learning-rate and batch-size strategies through scaling-law experiments without publishing the numerical LR for this model. Our learning rate therefore comes from the agreed proxy search. See [Qwen3 Section 3.2](https://arxiv.org/html/2505.09388#S3.SS2).

## 11. Main-model benchmark evaluation

Evaluate both trained main models on the agreed seven benchmarks:

1. HellaSwag
2. PIQA
3. ARC-Easy
4. WinoGrande
5. OpenBookQA
6. MMLU
7. LAMBADA

Use the [EleutherAI LM Evaluation Harness](https://github.com/EleutherAI/lm-evaluation-harness) with consistent benchmark settings across compared models. ARC-Challenge was removed from the agreed benchmark list.

Compare these five models:

| Model | Role |
|---|---|
| Our standard main model (~157.81M) | Trained baseline |
| Proposed modified main model (~157.81M) | Learned-alpha architecture comparison after training |
| [Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base) | Pretrained base reference |
| [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B) | Pretrained base reference |
| [SmolLM2-360M](https://huggingface.co/HuggingFaceTB/SmolLM2-360M) | Pretrained base reference |

Use the base checkpoints listed above. Pythia-410M was mentioned as an optional additional reference, but is not part of the main five-model comparison.

## 12. Updated training-compute estimate

Use the rough estimate `training FLOPs ≈ 6 × parameters × training tokens`.

| Group | Runs | Approximate total training FLOPs |
|---|---:|---:|
| Standard proxy | 32 | 0.68 EFLOPs |
| Modified proxy | 32 | 0.68 EFLOPs |
| Standard main | 1 | 2.99 EFLOPs |
| Modified main (proposed) | 1 | 2.99 EFLOPs |
| **Total** | **66** | **7.34 EFLOPs** |

Total: approximately **7.341 × 10^18 FLOPs**. This is a coarse estimate and excludes validation, additional attention costs, recomputation, and other overhead.

Notebook 00 profiles the four checked-in configs. Its modified-main timing applies to the original GELU-gated model.

## 13. Source material and references

### Local PDF notes already read during planning

- [Qwen3 attention notes](</Users/seungjunlee/Desktop/base model paper/Qwen3_Attention_Box_Notes.pdf>)
- [Qwen3-0.6B architecture notes](</Users/seungjunlee/Desktop/base model paper/Qwen3-0.6B_Architecture_Notes.pdf>)
- [Chinchilla summary](</Users/seungjunlee/Desktop/base model paper/Chinchilla_Paper_Summary.pdf>)
- [FineWeb summary](</Users/seungjunlee/Desktop/base model paper/FineWeb_Paper_Summary.pdf>)
- [GLU variants summary](</Users/seungjunlee/Desktop/base model paper/GLU_Variants_Improve_Transformer_Summary.pdf>)
- [μP / Tensor Programs V summary](</Users/seungjunlee/Desktop/base model paper/muP_TensorProgramsV_Summary.pdf>)

### Primary references

- [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388)
- [Qwen3-0.6B-Base configuration](https://huggingface.co/Qwen/Qwen3-0.6B-Base/blob/main/config.json)
- [Qwen3 model implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3/modeling_qwen3.py)
- [Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer](https://arxiv.org/abs/2203.03466)
- [Official μP library](https://github.com/microsoft/mup)
- [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202)
- [Training Compute-Optimal Large Language Models / Chinchilla](https://arxiv.org/abs/2203.15556)
- [FineWeb-Edu dataset card](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)
- [EleutherAI LM Evaluation Harness](https://github.com/EleutherAI/lm-evaluation-harness)

