# DyPAM: Dynamic Positional Attention Modulation for Parameter-Efficient Fine-Tuning of Large Language Models

This repository provides the source code for reproducing the experiments in the paper. **DyPAM** (Dynamic Positional Attention Modulation) is a parameter-efficient fine-tuning method for large language models that adapts how positional information contributes to attention.

## Method Overview

DyPAM addresses attention heterogeneity from two complementary perspectives: **input-conditioned, dimension-wise modulation** and **head-wise and layer-wise structural modulation**, enabling fine-grained and structured adaptation of positional attention.

DyPAM operates on the query and key representations in self-attention and applies multiplicative modulation aligned with the RoPE-induced dimension pairing structure:

```
# 1. Construct modulation features from hidden states (Sec 3.2)
M = H @ A @ B                              # low-rank projection, reshaped per head
m = M[t, h]                                # modulation feature for token t, head h

# 2. Input-conditioned, dimension-wise modulation (Sec 3.3)
g_Q = E_Q @ m                              # dimension-wise scores for query
g_K = E_K @ m                              # dimension-wise scores for key

# 3. Head-wise and layer-wise structural modulation (Sec 3.4)
g_Q = g_Q + beta_h_Q + beta_Q              # add head-wise and layer-wise biases
g_K = g_K + beta_h_K + beta_K

# 4. Normalize and apply modulation (Sec 3.5)
s = 1 + alpha * (sigmoid(g) - 0.5)         # bounded in [1 - alpha/2, 1 + alpha/2]
Q_hat = s_Q * Q                            # applied to dimension pairs before RoPE
K_hat = s_K * K
```

Key components:
- **Low-rank projection** (`token_proj`): LoRA-based projection `A @ B` mapping hidden states to per-head modulation features `m`, with rank `r << d`
- **Dimension embedding** (`freq_embed`): Learnable matrices `E_Q`, `E_K` that project modulation features to dimension-wise modulation scores, with each row corresponding to one pair of attention dimensions (reflecting RoPE structure)
- **Layer-wise bias** (`layer_bias`): Per-layer learnable bias `beta` capturing layer-specific preferences over attention dimensions
- **Head-wise bias** (`layer_bias` with `--head_wise_bias`): Per-head learnable bias `beta_h` allowing different attention heads to maintain distinct structural biases
- **Identity initialization**: At initialization, modulation factors equal 1 (no modification to pretrained representations)

## Project Structure

```
├── finetune.py          # Training entry point
├── eval.py              # Evaluation (single/batch/recompute modes)
├── dypam_models.py      # Core: DyPAM attention modules for Llama/Qwen/Gemma
├── dypam_utils.py       # Model conversion, saving, answer extraction
├── config.sh            # Path configuration
├── run_dypam.sh         # Training launcher
├── run_eval_all.sh      # Evaluation launcher
├── script/
│   ├── run_dypam_base.sh    # Base training script with full arg handling
│   └── ds_config_infer.json # DeepSpeed config for inference
├── utils/
│   ├── data_utils.py    # Dataset loading (Alpaca format)
│   ├── model_utils.py   # Tokenizer/model creation
│   ├── ds_utils.py      # DeepSpeed config
│   └── utils.py         # print_rank_0, set_random_seed, etc.
└── data/
    ├── train/           # commonsense_15k.json, math_10k.json
    └── test/            # Benchmark datasets (AQuA, GSM8K, ARC, etc.)
```

## Quick Start

### Environment Setup

```bash
pip install -r requirements.txt
```

Tested with: `torch>=2.1`, `transformers>=4.47`, `deepspeed>=0.12`

### Training

```bash
# Train DyPAM model
bash run_dypam.sh <data_type> <model_name>

# Examples:
bash run_dypam.sh math gemma-3-4b-it
bash run_dypam.sh common Llama-3.2-3B
bash run_dypam.sh math Qwen3-8B
```

### Evaluation

```bash
bash run_eval_all.sh <data_type> <model_name> <epoch>

# Example:
bash run_eval_all.sh math gemma-3-4b-it 2
```

## Key Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--dypam` | - | Enable DyPAM fine-tuning |
| `--embed_dim` | 64 | Modulation feature dimension per head (`d_e` in the paper) |
| `--lora_dim` | 128 | Rank of the low-rank projection (`r` in the paper) |
| `--gate_alpha` | 0.3 | Modulation strength `alpha`: scale bounded in `[1 - alpha/2, 1 + alpha/2]` |
| `--freq_embed_init_std` | 0.01 | Std for dimension embedding initialization |
| `--layer_bias_init_std` | 0.01 | Std for layer-wise/head-wise bias initialization |

## Supported Models

- **Llama**: Llama-3.2
- **Qwen**: Qwen3 series
- **Gemma**: Gemma-3

## Data

Place training and test data in the `data/` directory:

- **Training**: `data/train/commonsense_15k.json` or `data/train/math_10k.json` (Alpaca format)
- **Testing**: `data/test/<dataset>/test.json` for each benchmark dataset

Commonsense benchmarks: BoolQ, PIQA, SocialIQA, ARC-Challenge, ARC-Easy, OpenBookQA, HellaSwag, WinoGrande

Math benchmarks: MultiArith, GSM8K, AddSub, AQuA, SingleEq, SVAMP, MAWPS
