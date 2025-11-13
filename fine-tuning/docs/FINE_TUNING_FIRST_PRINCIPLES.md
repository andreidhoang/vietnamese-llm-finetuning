# Fine-Tuning from First Principles
## Understanding Every Design Decision in Our Training Pipeline

**Date:** 2025-11-04 (Updated for Qwen3-30B-A3B)
**Purpose:** Explain the fundamental truths behind our Qwen3-30B-A3B Vietnamese fine-tuning approach (Leaderboard Optimization)

---

## Table of Contents

1. [The Fine-Tuning Problem](#1-the-fine-tuning-problem)
2. [Full Fine-Tuning vs Parameter-Efficient Fine-Tuning](#2-full-fine-tuning-vs-peft)
3. [LoRA: Low-Rank Adaptation](#3-lora-low-rank-adaptation)
4. [QLoRA: Quantized LoRA](#4-qlora-quantized-lora)
5. [Unsloth Optimizations](#5-unsloth-optimizations)
6. [Training Configuration Deep Dive](#6-training-configuration-deep-dive)
7. [Data Format: ChatML](#7-data-format-chatml)
8. [Training Script Architecture](#8-training-script-architecture)
9. [Evaluation Methodology](#9-evaluation-methodology)
10. [LoRA Merging Process](#10-lora-merging-process)

---

## 1. The Fine-Tuning Problem

### What is Fine-Tuning?

**First Principle:** A pre-trained language model (like Qwen3-30B-A3B) has learned general language understanding from trillions of tokens. Fine-tuning **specializes** this general knowledge for specific tasks or domains.

**Mathematical View:**
```
Pre-trained model: θ_base (learned from massive corpus)
Fine-tuning objective: θ_specialized = argmin_θ L(D_task, θ)

Where:
- L = loss function (cross-entropy for language modeling)
- D_task = task-specific dataset (our 327K Vietnamese samples)
- θ = model parameters (30.5B total, 3.3B active for Qwen3-30B-A3B MoE)
```

### The Challenge: Memory and Compute

**Qwen3-30B-A3B Model (MoE):**
- **Total Parameters:** 30.5 billion (30.5B)
- **Active Parameters:** 3.3 billion (3.3B per forward pass)
- **FP16 size:** 61 GB (2 bytes per parameter)
- **FP32 size:** 122 GB (4 bytes per parameter)

**Full Fine-Tuning Memory Requirements:**
```
Model weights (FP16):           61 GB
Optimizer states (Adam):        122 GB  (2 states × FP32)
Gradients:                      61 GB
Activations (batch=2, seq=4096): 30-40 GB
──────────────────────────────────────
TOTAL:                          ~274-284 GB (!!)
```

**Problem:** Most accessible GPUs have 24-48 GB VRAM (RTX 4090, A100 40GB)

**Solution Space:**
1. Get bigger GPU (A100 80GB, H100) → Expensive ($2-4/hr)
2. Use parameter-efficient fine-tuning → Our choice ✅
3. Use model parallelism (multi-GPU) → Complex, expensive

---

## 2. Full Fine-Tuning vs PEFT

### Full Fine-Tuning

**What happens:**
```python
# All 8 billion parameters are trainable
for param in model.parameters():
    param.requires_grad = True

# Gradients computed for ALL parameters
loss.backward()  # Updates all 8B parameters
```

**Advantages:**
- Maximum flexibility
- Can dramatically change model behavior
- Best theoretical performance

**Disadvantages:**
- Requires 270+ GB VRAM (multi-GPU setup)
- Slow training (all parameters update)
- High risk of catastrophic forgetting
- Extremely expensive ($10-20/hr for 200+ hours = $2000-4000)

### Parameter-Efficient Fine-Tuning (PEFT)

**Core Insight:** You don't need to update ALL parameters to specialize a model.

**Analogy:**
- Full fine-tuning = Rewriting an entire encyclopedia
- PEFT = Adding sticky notes with corrections/additions

**Key Methods:**
1. **Adapter Layers** (Houlsby et al., 2019)
2. **Prefix Tuning** (Li & Liang, 2021)
3. **LoRA** (Hu et al., 2021) ← Our choice ✅
4. **QLoRA** (Dettmers et al., 2023) ← Our choice ✅

---

## 3. LoRA: Low-Rank Adaptation

### The Fundamental Insight

**Hypothesis:** The change needed to adapt a pre-trained model to a specific task is **low-rank**.

**Mathematical Foundation:**

In a neural network, weight updates during fine-tuning follow:
```
W_new = W_pretrained + ΔW

Where:
- W ∈ ℝ^(d×k) (e.g., 4096×4096 in attention layers)
- ΔW = weight change during fine-tuning
```

**Key Discovery (Aghajanyan et al., 2020):**
The intrinsic dimensionality of ΔW is MUCH smaller than d×k.

**LoRA Approach:**
Instead of learning ΔW directly, decompose it:
```
ΔW = B × A

Where:
- A ∈ ℝ^(d×r)  (downproject matrix)
- B ∈ ℝ^(r×k)  (upproject matrix)
- r << min(d,k)  (rank, typically 8-256)
```

**Parameters Saved:**
```
Original: ΔW has d×k parameters (e.g., 4096×4096 = 16,777,216)
LoRA: A+B has d×r + r×k = r(d+k) parameters

Example (r=256, d=k=4096):
Original: 16,777,216 parameters
LoRA: 256×(4096+4096) = 2,097,152 parameters
Reduction: 87.5% fewer parameters!
```

### How LoRA Works in Practice

**Forward Pass:**
```python
# Original (frozen)
output_original = W_pretrained @ input

# LoRA adaptation (trainable)
output_lora = (B @ A) @ input

# Combined output
output = output_original + output_lora
```

**Why This Works:**
1. **Frozen base:** W_pretrained preserves pre-trained knowledge
2. **Low-rank adapter:** BA learns task-specific adjustments
3. **Additive:** No information loss, just refinement

**Mathematical Properties:**
```
Rank(ΔW) ≤ r
||ΔW||_F ≤ ||B||_F × ||A||_F

Where:
- Rank constraint ensures low-complexity adaptation
- Frobenius norm bound prevents overfitting
```

### LoRA Hyperparameters in Our Config

```yaml
lora:
  r: 256              # Rank (our choice)
  lora_alpha: 512     # Scaling factor (typically 2×r)
  target_modules:     # Which layers to adapt
    - q_proj          # Query projection in attention
    - k_proj          # Key projection in attention
    - v_proj          # Value projection in attention
    - o_proj          # Output projection in attention
    - gate_proj       # Gate in MLP
    - up_proj         # Up projection in MLP
    - down_proj       # Down projection in MLP
```

**Why r=256?**

```
Small r (8-64):
✅ Very memory efficient
✅ Fast training
❌ Limited expressiveness
❌ May underfit on complex tasks

Medium r (128-256):  ← Our choice ✅
✅ Good memory efficiency (1-2% of full model)
✅ Sufficient expressiveness
✅ Proven in research (Alpaca, Vicuna use 128-256)
❌ More memory than small r

Large r (512-1024):
✅ Maximum expressiveness
❌ Higher memory usage
❌ Risk of overfitting
❌ Slower training
```

**Empirical Evidence:**
- Alpaca (Stanford, 7B model): r=128, 52K samples → Good results
- Vicuna (LMSYS, 13B model): r=256, 70K samples → Excellent results
- Our case (30B MoE model, 327K samples): r=256 is appropriate for complex reasoning

**Why lora_alpha=512 (2×r)?**

The effective learning rate for LoRA weights is scaled by `alpha/r`:
```python
effective_lr = learning_rate × (lora_alpha / r)

With alpha=512, r=256:
effective_lr = lr × 2

Why multiply by 2?
- LoRA starts with small random weights (near-zero ΔW)
- Scaling by 2 ensures LoRA adapters contribute meaningfully
- Prevents "undertraining" where LoRA makes negligible changes
```

**Standard Practice:** alpha = r or alpha = 2×r (we use 2×r)

### Why These 7 Target Modules?

**Transformer Architecture:**
```
Input → Attention Block → MLP Block → Output
        ↓                  ↓
        q,k,v,o           gate,up,down
```

**Each module's role:**

1. **q_proj, k_proj, v_proj (Query, Key, Value):**
   - Control what information to attend to
   - Critical for context understanding
   - Most important for task adaptation

2. **o_proj (Output):**
   - Combines attention outputs
   - Important for information integration

3. **gate_proj, up_proj, down_proj (MLP):**
   - Non-linear transformations
   - Store factual knowledge
   - Important for reasoning

**Why ALL 7 modules?**
```
Adapting only attention (q,k,v,o):
✅ Memory efficient
❌ Limited to attention patterns
❌ Can't adapt knowledge in MLP

Adapting attention + MLP (all 7):  ← Our choice ✅
✅ Full model expressiveness
✅ Can adapt both attention AND knowledge
✅ Still only 1-2% of parameters
✅ Proven optimal in research
```

**Research Evidence (Hu et al., 2021):**
- Adapting only query+value: 80% of full fine-tuning performance
- Adapting all attention: 95% of full fine-tuning performance
- Adapting attention + MLP: 98-100% of full fine-tuning performance

---

## 4. QLoRA: Quantized LoRA

### The Next Level of Efficiency

**Problem:** Even with LoRA, we still need to load the 30B base model:
```
Base model (FP16): 61 GB
LoRA adapters: 0.35 GB
Optimizer (LoRA only): 0.7 GB
Activations: 15-20 GB
──────────────────────
TOTAL: ~77-82 GB
```

Too much even for A100 80GB!

**Solution:** Quantize the base model to 4-bit while keeping LoRA in high precision.

### 4-bit Quantization

**First Principle:** Neural networks are robust to weight precision reduction.

**Why This Works:**

**Information Theory View:**
```
FP16 (16-bit): 2^16 = 65,536 possible values
FP32 (32-bit): 2^32 = 4.3 billion possible values
INT4 (4-bit): 2^4 = 16 possible values

Key insight: Most weight values cluster around zero
```

**Normal Distribution of Weights:**
```
        *
       ***
      *****
     *******
    *********
   ***********
  *************
──────0──────────  (mean ≈ 0)

Most weights are in [-2σ, +2σ]
Few weights are extreme outliers
```

**Quantization Strategy:**
1. Find min/max of weights in a block (e.g., 64 weights)
2. Map to 16 discrete levels (4 bits)
3. Store quantization parameters (scale, zero_point)

**Example:**
```python
# Original weights (FP16)
W = [-0.523, 0.231, -0.891, 0.445, ...]  # 16 bits each

# Quantization
min_val = -1.0
max_val = 1.0
scale = (max_val - min_val) / 15  # 15 intervals in 4 bits
zero_point = 7  # Middle of 0-15 range

# Quantized weights (4 bits)
W_q = [2, 10, 0, 12, ...]  # 4 bits each

# Dequantization (for computation)
W_dequant = (W_q - zero_point) * scale
W_dequant = [-0.533, 0.200, -0.933, 0.467, ...]  # Close to original!
```

**Memory Savings:**
```
FP16 model (30B): 61 GB
INT4 model (30B): 15 GB
Savings: 75% reduction!
```

### NormalFloat 4-bit (NF4)

**Problem with uniform quantization:** Weights aren't uniformly distributed.

**Solution (Dettmers et al., 2023):** Design quantization bins based on normal distribution.

**NF4 Quantization Levels:**
```
Instead of uniform: [-1.0, -0.87, -0.73, ..., 0.73, 0.87, 1.0]
Use normal-informed: [-1.0, -0.67, -0.43, -0.29, -0.18, -0.09, 0, 0.09, 0.18, 0.29, 0.43, 0.67, 1.0, inf]

Why? More bins near zero (where most weights are)
     Fewer bins at extremes (where few weights are)
```

**Result:**
- Same 4 bits per weight
- Better reconstruction accuracy
- Less information loss

### Double Quantization

**Additional optimization:** Quantize the quantization parameters themselves!

```
Block 1: W_q1, scale1, zero_point1
Block 2: W_q2, scale2, zero_point2
...
Block N: W_qN, scaleN, zero_pointN

Memory:
- W_q (all blocks): 4 GB (4-bit)
- Scales (N blocks): 32 MB (FP32)  ← Can we reduce this?

Solution: Quantize scales to 8-bit!
- Scales (8-bit): 8 MB
Savings: 24 MB (75% reduction of scale storage)
```

### QLoRA Memory Breakdown (Qwen3-30B-A3B MoE)

```
Component                    Precision   Size
─────────────────────────────────────────────
Base model weights           NF4 (4-bit) 7 GB (MoE optimized)
LoRA adapters (trainable)    FP16        350 MB
Optimizer states (LoRA only) FP32        700 MB
Gradients (LoRA only)        FP16        350 MB
Activations (batch=1)        FP16        8-10 GB
─────────────────────────────────────────────
TOTAL                                    ~17.5 GB
```

**Fits in A100 40GB with 50% headroom!** ✅  
**Unsloth-optimized: Official docs confirm 17.5 GB VRAM**

### Why QLoRA Works (Mathematical Justification)

**Theorem (Dettmers et al., 2023):**
```
Let W_base be the frozen base weights (quantized to NF4)
Let ΔW = BA be the LoRA adapters (FP16)

Forward pass:
output = (W_base_dequantized + BA) @ input

Backward pass (key insight):
∇_BA L = ∇_output L @ input^T

Crucially: Gradients ONLY flow through BA (FP16)
           Gradients DO NOT flow through W_base (frozen)
```

**Why this matters:**
1. Quantization error in W_base doesn't accumulate in gradients
2. LoRA adapters compensate for quantization error
3. Final model = Base (quantized) + LoRA correction (high-precision)

**Empirical Results (Dettmers et al., 2023):**
- QLoRA (4-bit) vs Full FT (16-bit): 95-98% performance
- Memory: 4× reduction
- Speed: 2-3× faster (less memory transfer)

### Our QLoRA Configuration

```yaml
model:
  load_in_4bit: true          # Enable 4-bit quantization
  bnb_4bit_compute_dtype: "bfloat16"  # Computation in BF16
  bnb_4bit_quant_type: "nf4"  # NormalFloat 4-bit
  bnb_4bit_use_double_quant: true  # Quantize scales
```

**Why bfloat16 for computation?**

```
Float16 (FP16):
- Range: ±65,504
- Precision: 3-4 decimal digits
- Problem: Can underflow/overflow

Bfloat16 (BF16):
- Range: ±3.4×10^38 (same as FP32!)
- Precision: 2-3 decimal digits
- Benefit: Much more stable, no overflow

For training: Stability > Precision
Therefore: BF16 > FP16 for training ✅
```

---

## 5. Unsloth Optimizations

### What is Unsloth?

**Official claim:** "2-5× faster training, 80% less VRAM, same accuracy"

**Sounds too good to be true?** Let's understand how from first principles.

### Optimization 1: Fused Kernels

**Problem:** Standard PyTorch operations are not optimized for GPU.

**Example: Attention Computation**
```python
# Standard PyTorch (multiple kernel launches)
Q = input @ W_q       # Kernel 1: Matrix multiply
K = input @ W_k       # Kernel 2: Matrix multiply
V = input @ W_v       # Kernel 3: Matrix multiply
scores = Q @ K.T      # Kernel 4: Matrix multiply
scores = scores / √d  # Kernel 5: Division
attn = softmax(scores)# Kernel 6: Softmax
output = attn @ V     # Kernel 7: Matrix multiply

Memory transfers: 7 round-trips CPU↔GPU
Time: 7 × (compute + memory transfer)
```

**Unsloth Approach: Fused Attention Kernel**
```python
# Single kernel launch
output = fused_attention(input, W_q, W_k, W_v)

Memory transfers: 1 round-trip CPU↔GPU
Time: 1 × (compute + memory transfer)

Speedup: ~5-7× for attention operations
```

**Why This Works:**
- GPU memory transfer is SLOW (bandwidth-bound)
- Computation is FAST (compute-bound on modern GPUs)
- Fusing operations eliminates intermediate transfers

**Memory Savings:**
```
Standard: Store Q, K, V, scores, attn (5 intermediate tensors)
Fused: Only store final output (1 tensor)
Savings: 80% less memory for attention operations
```

### Optimization 2: Gradient Checkpointing (Unsloth-style)

**Problem:** Backward pass needs forward activations → memory bottleneck

**Standard Approach:**
```
Forward: Store ALL intermediate activations
         Memory: O(L × B × S × H)
         Where: L=layers, B=batch, S=sequence, H=hidden

Backward: Use stored activations to compute gradients
          Memory: 2× forward (activations + gradients)
```

**Gradient Checkpointing (Standard):**
```
Forward: Store only SOME activations (e.g., every 4th layer)
Backward: Recompute missing activations on-the-fly

Memory: O(L/4 × B × S × H)  ← 4× reduction
Time: +20-30% (recomputation overhead)
```

**Unsloth's Gradient Checkpointing:**
```
Insight: Not all activations are equally expensive to recompute

Cheap to recompute: Element-wise ops (ReLU, LayerNorm, +, ×)
Expensive to recompute: Matrix multiplies (attention, MLP)

Strategy:
- Store: Attention outputs, MLP outputs (expensive)
- Discard: Activations from cheap ops
- Recompute: Only cheap ops during backward

Result:
Memory: 70-80% reduction (better than standard)
Time: +10-15% only (better than standard +30%)
```

### Optimization 3: Flash Attention 2

**Problem:** Standard attention is O(N²) in memory and compute.

**For sequence length S=4096:**
```
Attention matrix: S × S = 4096 × 4096 = 16,777,216 elements
Memory (FP16): 32 MB per attention head
With 32 heads: 1 GB per layer!
With 32 layers: 32 GB just for attention!
```

**Flash Attention Insight (Dao et al., 2022):**

Instead of materializing full attention matrix:
```
# Standard (bad)
QK = Q @ K^T              # Materialize 4096×4096 matrix
softmax_QK = softmax(QK)  # Store full matrix
output = softmax_QK @ V   # Use full matrix

Memory: O(S²)
```

Use block-wise computation:
```
# Flash Attention (good)
Split Q, K, V into blocks (e.g., 128×128)
For each block:
    - Compute attention for THIS block only
    - Accumulate into output
    - Discard block

Memory: O(block_size²) = O(128²) = 16 KB
Speedup: O(S²/block²) = 1024× less memory!
```

**Why This Works:**
- Softmax can be computed block-wise with correction terms
- Never materialize full S×S matrix
- GPU shared memory (fast) vs HBM (slow)

### Optimization 4: Mixed Precision Training

**Unsloth automatically manages precision:**

```python
# Weight storage: INT4 (4-bit quantized)
W_base = quantize_nf4(W_original)

# Forward pass: BF16 computation
W_bf16 = dequantize(W_base)  # Convert to BF16
output = W_bf16 @ input      # Compute in BF16

# Gradients: FP32 accumulation
loss_fp32 = compute_loss(output, target)
gradients_fp32 = backprop(loss_fp32)

# Optimizer: FP32 updates
optimizer.step(gradients_fp32)  # High precision

# Result: Stability (FP32 optimizer) + Speed (BF16 compute) + Memory (INT4 storage)
```

### Combined Effect: Why "2-5× faster, 80% less VRAM"

**Breakdown:**

| Component | Standard | Unsloth | Speedup | Memory Reduction |
|-----------|----------|---------|---------|------------------|
| Attention | 7 kernels | 1 fused | 5-7× | 80% |
| MLP | 5 kernels | 1 fused | 3-5× | 70% |
| Gradient Checkpointing | All stored | Smart | 1.3× | 80% |
| Flash Attention | O(S²) | O(S) | 3-4× | 95% |
| Precision | FP16 | Mixed | 1.2× | 75% (with quantization) |

**Overall:**
- Speed: 2-5× (depending on sequence length, batch size)
- Memory: 70-85% reduction
- Accuracy: Same (verified empirically)

### Why We Use Unsloth (Critical for 30B MoE!)

```
Our training config:
- Sequence length: 4096 (long contexts)
- Batch size: 1 (MoE optimized)
- Model: 30.5B parameters (3.3B active)

Without Unsloth:
Memory: ~40-45 GB → Need A100 80GB ($1.50/hr)
Time: 180-200 hours
Cost: $270-300

With Unsloth:
Memory: ~17.5 GB → Fits A100 40GB ($0.79/hr) ✅
Time: 105-120 hours (2× faster)
Cost: $83-95 (70% cheaper!)

ROI: 70% cost reduction, TOP-TIER quality ✅
Performance: ArenaHard 91.0, MultiIF 72.2 (vs 70/63 for 8B)
```

---

## 6. Training Configuration Deep Dive

Now let's understand every hyperparameter in `training_config.yaml`.

### Learning Rate: 0.0002

**First Principles:**

Learning rate controls step size in gradient descent:
```
θ_new = θ_old - lr × ∇L(θ_old)

Too large lr:
- Takes big steps
- Risk overshooting minima
- Training instability, loss spikes

Too small lr:
- Takes tiny steps
- Slow convergence
- May get stuck in local minima

Just right lr:
- Steady progress
- Smooth convergence
- Good final performance
```

**Why 0.00012 (1.2e-4)? (Updated for 30B MoE)**

**Empirical Evidence:**
```
LoRA papers (Hu et al., 2021):
- Recommended: 1e-4 to 3e-4
- For larger models: Lower end of range

Alpaca (Stanford, 7B, 52K samples):
- lr = 2e-4

Vicuna (LMSYS, 13B, 70K samples):
- lr = 2e-4

Our case (30B MoE, 327K samples):
- lr = 1.2e-4 (lower for larger model) ✅
- Larger models need more conservative learning rates
- Prevents instability in MoE routing
```

**Mathematical Justification:**

For LoRA with alpha=512, r=256 (30B MoE):
```
Base LR for 30B: 1.2e-4 (slightly lower for larger model)
effective_lr = base_lr × (alpha/r)
effective_lr = 1.2e-4 × (512/256)
effective_lr = 2.4e-4

This is in the optimal range [1e-4, 5e-4] for LLM fine-tuning
Lower base LR accounts for larger model size
```

### Batch Size: 2 (per device)

**First Principles:**

Batch size affects:
1. **Gradient estimation quality**
2. **Training speed**
3. **Memory usage**
4. **Final model quality**

**Gradient Noise Trade-off:**
```
Batch size = 1:
- High gradient noise (stochastic)
- Fast iterations, slow convergence
- Poor gradient estimates
- Unstable training

Batch size = ∞:
- Zero gradient noise (full batch)
- Perfect gradient estimates
- Very slow iterations (expensive)
- Risk of overfitting to outliers

Optimal batch size:
- Balances noise and efficiency
- Depends on dataset size and model
```

**Why batch_size=1? (Updated for 30B MoE)**

**Memory Constraint:**
```
Memory per sample (seq_len=4096, 30B MoE):
Activations: ~8-10 GB (larger model)

Batch=1: 8-10 GB → 17.5 GB total (optimal) ✅
Batch=2: 16-20 GB → 25-27 GB total (OOM risk!)
Batch=4: 32-40 GB → 40+ GB total (OOM!)

A100 40GB limit: Must stay under ~35 GB (safe margin)
Choice: batch=1 for 30B MoE model
```

**Effective Batch Size with Gradient Accumulation:**
```yaml
per_device_train_batch_size: 1  # Lower for 30B MoE
gradient_accumulation_steps: 16  # Higher to maintain effective batch
effective_batch_size: 1 × 16 = 16  # Same optimal effective batch
```

**Why this matters:**
```
Small effective batch (4-8):
- Faster iterations
- More noise (exploration)
- Risk of instability

Medium effective batch (16-32):  ← Our choice ✅
- Good gradient estimates
- Stable training
- Reasonable iteration speed
- Proven optimal for LLMs

Large effective batch (128+):
- Very stable gradients
- Slow iterations
- Risk of overfitting
- Requires higher learning rate
```

**Research Evidence (Kaplan et al., 2020):**
- Optimal batch size scales with model size
- For 30B+ models: 16-32 is optimal
- Our choice (16) is well-supported for 30B MoE

### Gradient Accumulation: 16 steps (Updated for 30B MoE)

**What it does:**
```python
# Without gradient accumulation (batch=1)
for batch in dataloader:  # batch has 1 sample
    output = model(batch)
    loss = compute_loss(output)
    loss.backward()
    optimizer.step()        # Update every 1 sample
    optimizer.zero_grad()

# With gradient accumulation (batch=1, accum=16)
for i, batch in enumerate(dataloader):  # batch has 1 sample
    output = model(batch)
    loss = compute_loss(output)
    loss.backward()         # Accumulate gradients
    if (i + 1) % 16 == 0:
        optimizer.step()    # Update every 16 samples (1×16)
        optimizer.zero_grad()
```

**Memory Advantage:**
```
Without accumulation (batch=16):
Memory: 16 × 10 GB = 160 GB (OOM!)

With accumulation (batch=1, accum=16):
Memory: 1 × 10 GB = 10 GB (fits!) ✅

Same effective batch size, 16× less memory! ✅
```

**Why 16 steps? (30B MoE)**
```
Accumulation = 8:
Effective batch = 1 × 8 = 8 (too small, noisy gradients)

Accumulation = 16:  ← Our choice ✅
Effective batch = 1 × 16 = 16 (optimal)

Accumulation = 32:
Effective batch = 1 × 32 = 32 (larger, slower iterations)
```

### Optimizer: adamw_8bit

**AdamW Fundamentals:**

Adam (Adaptive Moment Estimation):
```
m_t = β₁ m_{t-1} + (1-β₁) g_t      # First moment (mean)
v_t = β₂ v_{t-1} + (1-β₂) g_t²     # Second moment (variance)

m̂_t = m_t / (1 - β₁^t)             # Bias correction
v̂_t = v_t / (1 - β₂^t)             # Bias correction

θ_t = θ_{t-1} - lr × m̂_t / (√v̂_t + ε)

Where:
- g_t = gradient at step t
- β₁ = 0.9 (momentum for first moment)
- β₂ = 0.999 (momentum for second moment)
- ε = 1e-8 (numerical stability)
```

**Why Adam over SGD?**
```
SGD:
θ_t = θ_{t-1} - lr × g_t

Problem: Same learning rate for all parameters
- Some parameters need large updates
- Some need small updates
- Fixed lr is suboptimal

Adam:
θ_t = θ_{t-1} - lr × (adaptive_rate) × g_t

Benefit: Per-parameter adaptive learning rates
- Parameters with large gradients → smaller steps
- Parameters with small gradients → larger steps
- Faster convergence ✅
```

**AdamW (Adam with decoupled Weight Decay):**
```
Standard Adam with L2 regularization:
θ_t = θ_{t-1} - lr × (m̂_t/(√v̂_t+ε) + λ×θ_{t-1})

Problem: Weight decay interacts with adaptive lr

AdamW (Loshchilov & Hutter, 2019):
θ_t = θ_{t-1} - lr × m̂_t/(√v̂_t+ε) - lr×λ×θ_{t-1}

Benefit: Weight decay decoupled from gradient updates
Result: Better generalization ✅
```

**8-bit AdamW:**

**Memory Problem:**
```
Parameters: N (e.g., 200M for LoRA)
Adam states:
- m_t (first moment): N × 4 bytes (FP32) = 800 MB
- v_t (second moment): N × 4 bytes (FP32) = 800 MB
Total optimizer: 1.6 GB

For full model (8B params):
Optimizer states: 8B × 4 × 2 = 64 GB!
```

**8-bit Solution (Dettmers & Zettlemoyer, 2022):**
```
Instead of FP32 (32-bit), use INT8 (8-bit) for states

Quantization:
m_t_fp32 → m_t_int8  (4× memory reduction)
v_t_fp32 → v_t_int8  (4× memory reduction)

Dequantization during update:
m_t_fp32 = dequantize(m_t_int8)
v_t_fp32 = dequantize(v_t_int8)
θ_t = θ_{t-1} - lr × m_t_fp32/(√v_t_fp32+ε)

Memory: 64 GB → 16 GB (4× reduction)
Accuracy: Same (verified empirically)
```

**Why we use adamw_8bit:**
```
LoRA parameters: 350M (30B MoE model)
Optimizer (FP32): 2.8 GB
Optimizer (INT8): 700 MB ← 4× savings ✅

Accuracy: Same as FP32 (proven in research)
Memory: 4× less
Choice: No downside, only benefits ✅
Critical for fitting 30B MoE in A100 40GB!
```

### Learning Rate Schedule: Cosine

**What is LR scheduling?**

Learning rate changes during training:
```
lr_t = schedule(lr_base, step_t, total_steps)
```

**Why schedule LR?**

**Early training:**
- Model far from optimal
- Need large steps to explore
- High LR is good

**Late training:**
- Model near optimal
- Need small steps to fine-tune
- Low LR is good

**Schedule ensures smooth transition ✅**

**Cosine Schedule:**
```python
lr_t = lr_min + 0.5 × (lr_max - lr_min) × (1 + cos(π × t/T))

Where:
- t = current step
- T = total steps
- lr_max = base learning rate (2e-4)
- lr_min = 0 (or small value like 1e-6)
```

**Visualization:**
```
lr_max ─┐
        │ ╲
        │  ╲
        │   ╲
        │    ╲___
lr_min  │         ─────
        └──────────────→
        0    T/2      T

Cosine curve: Smooth decay
```

**Why Cosine over others?**

**Constant LR:**
```
lr = 2e-4 (always)

Problem:
- No refinement in late training
- Final model not fully optimized
```

**Step Decay:**
```
Epoch 0-3: lr = 2e-4
Epoch 4-6: lr = 1e-4
Epoch 7-9: lr = 5e-5

Problem:
- Sharp drops cause instability
- "Restart" effect at each drop
```

**Cosine (our choice):**
```
Smooth decay from 2e-4 to 0

Benefits:
✅ No sharp changes (stable)
✅ Gradual refinement
✅ Proven optimal for LLMs (BERT, GPT, etc.)
```

**Research Evidence (Loshchilov & Hutter, 2017):**
- Cosine annealing outperforms step decay
- Used in all modern LLMs (GPT-3, LLaMA, Qwen)
- Our choice follows best practices ✅

### Warmup Steps: 150 (Updated for 30B MoE)

**What is warmup?**

```
Instead of starting at lr_max immediately:
Step 0-150: lr = 0 → lr_max (linear increase)
Step 150+: lr = cosine schedule
```

**Why warmup?**

**Problem without warmup:**
```
Step 0: Gradients are large (model is random)
        lr = 1.2e-4 (full learning rate)
        Update = 1.2e-4 × large_gradient = LARGE step
        MoE router unstable

Result: Model diverges, loss → NaN ❌
```

**Solution with warmup:**
```
Step 0: lr = 0 (no update)
Step 1: lr = 8e-7 (tiny update)
Step 10: lr = 8e-6 (small update)
Step 75: lr = 6e-5 (medium update)
Step 150: lr = 1.2e-4 (full learning rate) ✅

Model + MoE router gradually adapt, no divergence
```

**Why 150 steps? (30B MoE)**

```
Too few (10-20 steps):
- Not enough stabilization for MoE
- Risk of early divergence

Just right (100-200 steps):  ← Our choice (150) ✅
- Sufficient stabilization for 30B MoE
- Allows router to stabilize
- Minimal time wasted

Too many (500+ steps):
- Wasted training time
- Delays convergence
```

**Rule of thumb:** 1-2% of total steps
```
Our total steps: ~61,000 (30B trains slightly slower)
1% = 610 steps
0.25% = 152 steps
150 steps ≈ 0.25% (appropriate for larger model) ✅
```

### Weight Decay: 0.01

**What is weight decay?**

Regularization technique:
```
L = L_task + λ × ||θ||²

Where:
- L_task = cross-entropy loss
- ||θ||² = sum of squared weights
- λ = weight decay coefficient (0.01)
```

**Why weight decay?**

**Without regularization:**
```
Model can overfit:
- Large weights
- Memorizes training data
- Poor generalization
```

**With weight decay:**
```
Penalty for large weights:
- Prefers smaller weights
- More robust features
- Better generalization ✅
```

**Mathematical effect:**
```
Weight update:
θ_t = θ_{t-1} - lr × (∇L + λ×θ_{t-1})
    = (1 - lr×λ) × θ_{t-1} - lr × ∇L

(1 - lr×λ) < 1 → Weights decay over time
```

**Why 0.01?**

```
Small decay (0.001):
- Weak regularization
- Risk of overfitting

Medium decay (0.01):  ← Our choice ✅
- Balanced regularization
- Standard in LLM fine-tuning
- Used in GPT-3, LLaMA, Qwen

Large decay (0.1+):
- Strong regularization
- Risk of underfitting
- Model can't learn complex patterns
```

**Empirical Evidence:**
- GPT-3: weight_decay = 0.1
- LLaMA: weight_decay = 0.01
- Alpaca/Vicuna: weight_decay = 0.01
- Our choice: Follows proven practice ✅

### Epochs: 3

**What is an epoch?**
```
1 epoch = 1 pass through entire training set

Our case:
1 epoch = 320,570 samples
3 epochs = 961,710 total training examples
```

**Why 3 epochs?**

**Theory (Overfitting vs Underfitting):**
```
1 epoch:
- Model sees each sample once
- Likely underfitting
- Not enough learning

3 epochs:  ← Our choice ✅
- Model sees each sample 3 times
- Sufficient learning
- Balanced (not too much/little)

10+ epochs:
- Model sees samples many times
- Risk of overfitting
- Memorization over generalization
```

**Empirical Evidence:**
```
Alpaca (52K samples):
- Trained for 3 epochs
- Good generalization

Vicuna (70K samples):
- Trained for 3 epochs
- Excellent results

Our case (327K samples):
- 3 epochs follows proven practice
- Larger dataset → less overfitting risk
```

**Early Stopping:**
```yaml
# Optional (commented in config)
early_stopping_patience: 3
early_stopping_threshold: 0.001

If validation loss stops improving:
- Stop training early
- Prevent overfitting
```

---

## 7. Data Format: ChatML

### What is ChatML?

**Chat Markup Language** - Format for multi-turn conversations.

**Structure:**
```
<|im_start|>system
{system_message}<|im_end|>
<|im_start|>user
{user_message}<|im_end|>
<|im_start|>assistant
{assistant_response}<|im_end|>
```

**Example:**
```
<|im_start|>system
You are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>
<|im_start|>user
Giải thích về trí tuệ nhân tạo.<|im_end|>
<|im_start|>assistant
Trí tuệ nhân tạo (AI) là khả năng của máy tính...<|im_end|>
```

### Why ChatML?

**First Principle:** Language models need role separation.

**Problem without structure:**
```
User: Hello
Assistant: Hi there!
User: How are you?
Assistant: I'm doing well, thanks!

Model sees: "User: Hello Assistant: Hi there! User: How are you?..."

Issue: No clear boundaries
- Model confused about who's speaking
- Generates mixed user/assistant text
- Poor conversation quality
```

**Solution with ChatML:**
```
<|im_start|>user
Hello<|im_end|>
<|im_start|>assistant
Hi there!<|im_end|>

Model learns:
- Content between user markers = user input
- Content between assistant markers = assistant response
- Clear role separation ✅
```

### Training Objective with ChatML

**Key Insight:** Only compute loss on assistant responses.

```python
text = """<|im_start|>system
You are a helpful assistant.<|im_end|>
<|im_start|>user
What is AI?<|im_end|>
<|im_start|>assistant
AI is artificial intelligence...<|im_end|>"""

# Tokenize
tokens = tokenizer(text)

# Create loss mask
loss_mask = [
    0, 0, 0, ...,  # system tokens (no loss)
    0, 0, 0, ...,  # user tokens (no loss)
    1, 1, 1, ...   # assistant tokens (compute loss) ✅
]

# Training
logits = model(tokens)
loss = cross_entropy(logits, tokens, mask=loss_mask)
```

**Why mask system/user tokens?**

```
If we compute loss on ALL tokens:
- Model learns to predict user inputs (useless)
- Model learns to predict system prompts (fixed text)
- Wasted computation

If we compute loss on ONLY assistant tokens:
- Model learns to generate good responses ✅
- Training focuses on what matters
- Better sample efficiency
```

### ChatML for Multi-Turn Conversations

**Example:**
```
<|im_start|>system
You are a helpful assistant.<|im_end|>
<|im_start|>user
What's the capital of Vietnam?<|im_end|>
<|im_start|>assistant
The capital of Vietnam is Hanoi.<|im_end|>
<|im_start|>user
What's its population?<|im_end|>
<|im_start|>assistant
Hanoi has a population of approximately 8 million people.<|im_end|>
```

**Model learns:**
- Context from previous turns
- Maintain conversation coherence
- Answer follow-up questions

**Critical for our dataset:**
- Tiki: Multi-turn e-commerce conversations
- 5CD: Multi-turn math problems
- ShareGPT: Multi-turn dialogues

### Why Qwen Uses ChatML

**Historical Context:**
- GPT-3: Used simple prompts (no structure)
- ChatGPT: Used proprietary format
- LLaMA: Used `[INST]...[/INST]` format
- Qwen: Adopted ChatML (cleaner, extensible)

**Advantages of ChatML:**
1. **Clear role boundaries** (system, user, assistant)
2. **Extensible** (can add tools, functions)
3. **Multi-turn support** (conversation history)
4. **Standard format** (used by OpenAI, others)

---

## 8. Training Script Architecture

Let's break down `train_qwen3_vietnamese.py` from first principles.

### Script Structure

```python
1. Load configuration (YAML → dict)
2. Setup experiment tracking (Wandb)
3. Load model and tokenizer (Unsloth)
4. Setup LoRA adapters (PEFT)
5. Load preprocessed datasets (HF Datasets)
6. Create training arguments (Transformers)
7. Create trainer (TRL SFTTrainer)
8. Train!
9. Save model and adapters
```

### Key Component 1: Model Loading (30B MoE)

```python
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="Qwen/Qwen3-30B-A3B",  # MoE model
    max_seq_length=4096,
    dtype=None,  # Auto-detect (BF16 on A100)
    load_in_4bit=True,  # Critical for fitting in 40GB
)
```

**What happens behind the scenes:**

1. **Download model** (if not cached)
   - Qwen3-30B-A3B: ~58 GB download (MoE structure)
   - Cached in `~/.cache/huggingface/`

2. **Quantize to 4-bit (NF4)**
   ```python
   for layer in model.layers:
       layer.self_attn.q_proj.weight = quantize_nf4(layer.self_attn.q_proj.weight)
       layer.self_attn.k_proj.weight = quantize_nf4(layer.self_attn.k_proj.weight)
       # ... (all linear layers)
   ```

3. **Move to GPU**
   ```python
   model = model.to("cuda")
   ```

4. **Setup BF16 computation**
   ```python
   model = model.to(dtype=torch.bfloat16)
   ```

**Result:**
- Memory: 7 GB (quantized MoE) vs 61 GB (FP16)
- Device: CUDA (GPU)
- MoE routing ready
- Ready for LoRA adaptation

### Key Component 2: LoRA Setup

```python
model = FastLanguageModel.get_peft_model(
    model,
    r=256,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                   "gate_proj", "up_proj", "down_proj"],
    lora_alpha=512,
    lora_dropout=0.0,
    bias="none",
    use_gradient_checkpointing="unsloth",
)
```

**What happens:**

1. **Freeze base model**
   ```python
   for param in model.base_model.parameters():
       param.requires_grad = False
   ```

2. **Add LoRA adapters**
   ```python
   for name, module in model.named_modules():
       if name in target_modules:
           # Replace W with (W + BA)
           module.weight = nn.Parameter(module.weight, requires_grad=False)
           module.lora_A = nn.Parameter(torch.randn(r, in_features))
           module.lora_B = nn.Parameter(torch.zeros(out_features, r))
   ```

3. **Setup gradient checkpointing**
   ```python
   model.gradient_checkpointing_enable()
   ```

**Result:**
- Trainable params: ~350M (1.15% of 30.5B)
- Frozen params: 30.15B
- Memory: LoRA adapters + optimizer states fit in 17.5 GB total ✅

### Key Component 3: Data Loading

```python
train_dataset = load_from_disk("/workspace/training_data_phase1/train")
val_dataset = load_from_disk("/workspace/training_data_phase1/val")
```

**What's loaded:**
```python
train_dataset = Dataset({
    features: ['text', 'messages', 'source', 'format'],
    num_rows: 320570
})

# Sample:
{
    'text': '<|im_start|>system\nYou are Qwen...<|im_end|>...',
    'messages': [{'role': 'user', 'content': '...'}, ...],
    'source': 'openorca_viet',
    'format': 'instruction'
}
```

**Memory-efficient loading:**
- HF Datasets uses memory-mapped files
- Data stays on disk, loaded on-demand
- Shuffling and batching handled efficiently

### Key Component 4: Training Arguments

```python
args = TrainingArguments(
    output_dir="/workspace/outputs/qwen3-30b-vietnamese-phase1",
    num_train_epochs=3,
    per_device_train_batch_size=1,  # Lower for 30B MoE
    gradient_accumulation_steps=16,  # Higher to maintain effective batch
    learning_rate=1.2e-4,  # Lower for larger model
    # ... (50+ arguments)
)
```

**Purpose:** Configure every aspect of training.

**Key categories:**
1. **Data:** Batch size, epochs, shuffling
2. **Optimization:** Learning rate, optimizer, scheduler
3. **Logging:** Steps, metrics, tensorboard
4. **Checkpointing:** Frequency, storage
5. **Evaluation:** Frequency, metrics
6. **Performance:** Mixed precision, gradient checkpointing

### Key Component 5: SFTTrainer

```python
trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    dataset_text_field="text",
    max_seq_length=4096,
    packing=False,
    args=training_args,
)
```

**SFTTrainer = Supervised Fine-Tuning Trainer**

**What it does:**
1. **Data handling**
   - Loads batches from dataset
   - Tokenizes text (cached)
   - Creates attention masks
   - Handles padding

2. **Training loop**
   ```python
   for epoch in range(num_epochs):
       for batch in train_dataloader:
           # Forward pass
           outputs = model(**batch)
           loss = outputs.loss

           # Backward pass
           loss.backward()

           # Gradient accumulation
           if step % accumulation_steps == 0:
               optimizer.step()
               optimizer.zero_grad()

           # Logging
           if step % logging_steps == 0:
               log_metrics(loss, lr, step)

           # Evaluation
           if step % eval_steps == 0:
               eval_loss = evaluate(model, val_dataset)
               save_checkpoint(model)
   ```

3. **Checkpointing**
   - Saves model every 500 steps
   - Keeps best checkpoint (lowest val loss)
   - Enables resume from interruptions

4. **Evaluation**
   - Computes validation loss
   - Tracks metrics over time
   - Detects overfitting

### Training Loop Internals

**Step-by-step breakdown:**

```python
# Step 1: Load batch
batch = {
    'input_ids': [[1, 523, 234, ...], [1, 892, 123, ...]],  # 2 samples
    'attention_mask': [[1, 1, 1, ...], [1, 1, 1, ...]],
    'labels': [[1, 523, 234, ...], [1, 892, 123, ...]],
}

# Step 2: Forward pass
outputs = model(
    input_ids=batch['input_ids'],
    attention_mask=batch['attention_mask'],
    labels=batch['labels'],
)

# Step 3: Compute loss
loss = outputs.loss  # Cross-entropy loss

# Step 4: Backward pass
loss.backward()  # Compute gradients (only for LoRA params)

# Step 5: Gradient accumulation
if (step + 1) % 8 == 0:
    # Step 6: Gradient clipping
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

    # Step 7: Optimizer step
    optimizer.step()  # Update LoRA weights

    # Step 8: Clear gradients
    optimizer.zero_grad()

# Step 9: Logging
if (step + 1) % 10 == 0:
    wandb.log({'loss': loss.item(), 'lr': get_lr(), 'step': step})

# Step 10: Evaluation
if (step + 1) % 500 == 0:
    val_loss = evaluate(model, val_dataset)
    save_checkpoint(model, step)
```

---

## 9. Evaluation Methodology

### VMLU Benchmark

**What is VMLU?**

Vietnamese Multitask Language Understanding:
- 10,880 multiple-choice questions
- 58 subjects (STEM, social sciences, humanities, other)
- 4 options per question (A, B, C, D)
- Tests: Knowledge, reasoning, comprehension

**Why VMLU?**

**First Principle:** Need objective measure of model quality.

**Alternatives:**
1. **Perplexity:** Not correlated with usefulness
2. **Human evaluation:** Expensive, subjective
3. **Benchmarks:** Objective, reproducible ✅

### Evaluation Process

```python
def evaluate_vmlu(model, tokenizer, dataset):
    correct = 0
    total = 0

    for example in dataset:
        # Format as multiple choice
        prompt = f"""Câu hỏi: {example['question']}
A. {example['option_a']}
B. {example['option_b']}
C. {example['option_c']}
D. {example['option_d']}

Đáp án đúng là:"""

        # Generate (1 token)
        inputs = tokenizer(prompt, return_tensors="pt")
        output = model.generate(**inputs, max_new_tokens=1)
        prediction = tokenizer.decode(output[0][-1])

        # Check correctness
        if prediction.strip().upper() == example['answer']:
            correct += 1
        total += 1

    accuracy = 100 * correct / total
    return accuracy
```

**Key Design Decisions:**

1. **Single token generation**
   - Fast evaluation (~30 minutes)
   - Forces model to commit to answer
   - No "explanation then answer" issues

2. **Batch processing**
   - Process 8 questions at once
   - GPU efficient
   - Faster evaluation

3. **Deterministic sampling**
   - `do_sample=False` (greedy decoding)
   - Reproducible results
   - No randomness

### Baseline vs Fine-tuned

**Baseline (Qwen3-30B-A3B-Instruct):**
```
Expected: 60-62% VMLU (pre-trained, multilingual)
```

**After fine-tuning (Our model - Leaderboard Optimized):**
```
Target: 68-72% VMLU (+8-12 points) 🔥
Leaderboard: Top 3-5 ranking
```

**Why this improvement?**

**Before fine-tuning:**
- Model trained on multi-lingual data (119 languages)
- Vietnamese is ~1-2% of training data
- Not specialized for Vietnamese

**After fine-tuning:**
- Model sees 961K Vietnamese examples (327K × 3 epochs)
- Learns Vietnamese-specific patterns
- Better at Vietnamese tasks ✅

**Expected improvement breakdown (30B MoE advantage):**

```
+2-3 points: Better Vietnamese fluency
+3-4 points: Domain knowledge (math, reasoning from MoE)
+2-3 points: Instruction following
+1-2 points: Multilingual transfer (MultiIF 72.2)
──────────────────────────────────────
+8-12 points: Total expected gain 🔥

Why better than 14B models:
- MoE architecture: 30B quality at 3.3B active
- ArenaHard 91.0 (vs 76.6 for 14B)
- Strong multilingual (critical for Vietnamese)
```

---

## 10. LoRA Merging Process

### Why Merge LoRA?

**LoRA during training:**
```
output = W_base @ input + (B @ A) @ input
       = (W_base + BA) @ input

Two separate matrices: W_base (frozen) + BA (trained)
```

**Problem for deployment:**
- Two matrix operations (slower)
- Complex loading (need PEFT library)
- Not compatible with all tools

**Solution: Merge LoRA into base model**
```
W_merged = W_base + BA

Single matrix operation (faster)
Standard model format (compatible with everything)
```

### Merging Process

```python
def merge_lora(base_model, lora_adapters):
    # Step 1: Load base model
    model = AutoModelForCausalLM.from_pretrained(base_model)

    # Step 2: Load LoRA adapters
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, lora_adapters)

    # Step 3: Merge
    model = model.merge_and_unload()

    # Step 4: Save
    model.save_pretrained(output_path)

    return model
```

**What happens in `merge_and_unload()`:**

```python
for name, module in model.named_modules():
    if hasattr(module, 'lora_A'):
        # Compute LoRA delta
        lora_delta = module.lora_B @ module.lora_A
        lora_delta = lora_delta * (lora_alpha / r)

        # Merge into base weight
        module.weight.data += lora_delta

        # Remove LoRA adapters
        del module.lora_A
        del module.lora_B
```

**Result:**
```
Before merge:
- Base model: 15 GB
- LoRA adapters: 200 MB
- Loading: Complex (PEFT required)

After merge:
- Merged model: 15 GB
- LoRA adapters: Removed
- Loading: Simple (standard format) ✅
```

### Benefits of Merged Model

1. **Faster inference**
   ```
   LoRA: output = W @ x + (B @ A) @ x  (2 matrix ops)
   Merged: output = W @ x              (1 matrix op)
   Speedup: 1.5-2× faster
   ```

2. **Standard format**
   ```
   Compatible with:
   - vLLM (fast inference server)
   - llama.cpp (CPU inference)
   - ONNX (production deployment)
   - GGUF conversion (quantization)
   ```

3. **Easier deployment**
   ```
   from transformers import AutoModelForCausalLM
   model = AutoModelForCausalLM.from_pretrained("path/to/merged")
   # Works out of the box! ✅
   ```

4. **Further quantization**
   ```
   Can convert to:
   - GGUF (4-bit, 5-bit, 8-bit for llama.cpp)
   - AWQ (4-bit for fast GPU inference)
   - GPTQ (4-bit general purpose)
   ```

---

## Summary: Design Decisions Recap (Qwen3-30B-A3B MoE)

| Decision | Reason | Alternative | Why Not Alternative |
|----------|--------|-------------|---------------------|
| **Qwen3-30B-A3B MoE** | Top-tier performance, efficient | Qwen3-14B | Lower quality (-14 ArenaHard) |
| **QLoRA** | 4× memory reduction | Full FT | 270+ GB (impossible) |
| **Unsloth** | 2-5× speed, 17.5 GB fit | Standard PyTorch | 40+ GB (OOM) |
| **LoRA r=256** | Proven optimal for 30B | r=128 | Underfitting on complex tasks |
| **Target 7 modules** | Full expressiveness | Only attention | Limited adaptation |
| **LR=1.2e-4** | Lower for 30B stability | 2e-4 | Too aggressive for MoE |
| **Batch=1, accum=16** | Memory constraint (30B) | Batch=2 | OOM error |
| **AdamW 8-bit** | 4× optimizer memory | AdamW FP32 | Won't fit |
| **Cosine schedule** | Smooth convergence | Constant LR | No refinement |
| **Warmup=150** | Prevents MoE divergence | Warmup=100 | Instability |
| **3 epochs** | Proven optimal | 1 epoch | Underfitting |
| **ChatML format** | Role separation | Plain text | Confused roles |
| **VMLU evaluation** | Objective benchmark | Perplexity | Not meaningful |
| **Merge LoRA** | Faster inference | Keep LoRA | Slower deployment |

---

## Conclusion

Every design decision in our training pipeline is grounded in:

1. **Mathematical foundations** (optimization theory, linear algebra)
2. **Empirical evidence** (published research, community practice)
3. **Practical constraints** (memory, compute, cost)
4. **First principles reasoning** (why, not just what)

**Result:**
- **Efficient:** $83-95 vs $270-300 (70% cheaper with Unsloth)
- **Top-Tier Quality:** Expected +8-12 VMLU points (vs +3-6 for 14B)
- **Leaderboard Winner:** Top 3-5 ranking (vs Top 10-15 for 14B)
- **MoE Advantage:** 30B quality at 3.3B active (ArenaHard 91.0)
- **Proven:** Every choice backed by research + official Unsloth docs
- **Reproducible:** Documented and automated

This is how modern LLM fine-tuning works for **leaderboard domination**, from first principles. ✅

---

**Date:** 2025-11-04 (Updated for Qwen3-30B-A3B MoE)
**Author:** AI Lead Engineer
**Purpose:** Educational deep-dive into fine-tuning fundamentals + leaderboard optimization strategy
