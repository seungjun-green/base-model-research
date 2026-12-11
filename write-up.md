# Does reusing the previous layer’s output help a language model?

We trained three 13.3M-parameter decoder architectures from scratch on FineWeb-Edu. Each used the same 32 hyperparameter settings, training seed (42), TinyLlama tokenizer, and held-out validation set. Each trial trained on 20 tokens per parameter. We compared the final validation loss, measured as next-token cross-entropy. Lower is better.

## What changed in the modified proxies?

In each layer, `x` is the incoming residual stream. The layer first computes `current_attention = Attention(RMSNorm(x))` and forms the attention residual `h`. It then computes `current_ffn = SwiGLU_FFN(RMSNorm(h))`. The table shows how each architecture forms the two residual sums in layers 2–28.

| Proxy | After attention | After the feed-forward network (FFN) |
|---|---|---|
| Standard | `h = x + current_attention` | `output = h + current_ffn` |
| Modified · attention only | `h = x + current_attention + α_attn × previous_attention` | `output = h + current_ffn` |
| Modified 2 · attention + FFN | `h = x + current_attention + α_attn × previous_attention` | `output = h + current_ffn + α_ffn × previous_ffn` |

`previous_attention` and `previous_ffn` are the preceding layer’s attention and FFN outputs, respectively, taken after their output projections and before residual addition. Both modified proxies use the standard widths and apply no ReLU to the residual sums.

Layer 1 uses the standard equations in all three models because it has no predecessor. In layers 2–28, each α is a learned scalar initialized to zero. The attention-only model adds **27 parameters**. The attention + FFN model learns two independent scalars per layer, adding **54 parameters**. [Decoder implementation](src/base_model_research/models.py)

## Proxy results

| Proxy architecture | Best trial | Best validation loss ↓ | Mean loss ↓ | Lowest loss among all three |
|---|---|---:|---:|---:|
| Standard | `trial_004` | **4.4548** | 5.3748 | 8/32 |
| Learned α on attention only | `trial_031` | 4.4732 | **5.3673** | 7/32 |
| Learned α on attention + FFN | `trial_031` | 4.5635 | 5.3943 | **17/32** |

**Best validation loss** is the lowest final loss across one architecture’s 32 trials. **Mean loss** averages those 32 final losses. For **lowest loss among all three**, we compared the three models at each matching trial ID and awarded one win to the model with the lowest final loss. The count gives a narrow win the same weight as a large one. [Standard results](results/proxy/standard/results.csv) · [Attention-only results](results/proxy/modified/results.csv) · [Attention + FFN results](results/proxy/modified2/results.csv)

The standard proxy produced the best individual run. Attention-only had the lowest mean loss. Adding FFN reuse won the most head-to-head comparisons, yet had the highest mean loss because its larger losses outweighed its wins. Both modified proxies selected `trial_031`, where adding FFN reuse raised final loss from **4.4732** to **4.5635**. At this proxy size and training seed, the sweeps show no consistent advantage from reusing both outputs.
