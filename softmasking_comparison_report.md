# Softmasking Implementation Comparison Report

**Repos compared:**
- `ishnbl/mdlm_aryan` (referred to as **Repo A**)
- `ishnbl/soft-masked-diffusion-language-models` (referred to as **Repo B**)

---

## 1. Overview

Both repos implement a two-pass soft-masking technique for masked diffusion language models (MDLM). The core idea is the same: instead of feeding the backbone a hard `[MASK]` token embedding, you run a quick first pass to get predicted probabilities, then build a soft/interpolated input embedding (or token mixture) that blends the mask with confident predictions. This gives the second pass richer context at masked positions.

Despite sharing the same high-level algorithm, the implementations diverge significantly in how they parameterize the mixing coefficient, what space they interpolate in, what optimizations they apply, and how they integrate with the broader training/sampling loop.

---

## 2. Module Identity

| | Repo A (`mdlm_aryan`) | Repo B (`soft-masked-diffusion-language-models`) |
|---|---|---|
| Module name | `SoftMaskingModule` in `soft_masking.py` | `TransparencyHead` in `language/transparency_head.py` |
| Algorithm class | `Diffusion` in `diffusion.py` | `MDLM_SM(MDLM)` in `language/algo.py` |
| Base framework | MDLM via Lightning | MDLM via Lightning (`trainer_base.py` → `AbsorbingState` → `MDLM` → `MDLM_SM`) |

---

## 3. Lambda (Mixing Coefficient) Computation

Both repos compute a per-position scalar `λ ∈ [0, 1]` that controls how much the soft prediction bleeds into the mask embedding. Higher `λ` = more feedback, less pure mask.

### Repo A formula
```
λ = clamp(ω_s, 0, 1) * sigmoid(softplus(ω_a) * (-H(p) - (-softplus(ω_b))))
```
- **Input**: Shannon entropy `H(p)` of predicted probs (`torch.special.entr`)
- **3 learnable params**: `ω_s`, `ω_a`, `ω_b` (raw, then re-parameterized in `compute_lambda`)
- **Constraints**:
  - `ω_s ∈ (0,1)` via hard clamp (preserves full gradient in valid range, avoids sigmoid saturation near 0/1)
  - `ω_a > 0` via `softplus`
  - `ω_b ≤ 0` via `-softplus` (negative bias shifts sigmoid rightward)
- **AMP guard**: forces `float32` for `entr()` to prevent NaN in fp16/bf16

### Repo B formula
```
λ = sigmoid(scale) * sigmoid(steepness * (neg_entropy - centre))
```
- **Input**: negative entropy `Σ p log p` (which is negative of H, so high confidence → less negative → higher λ)
- **4 learnable params**: `raw_scale`, `raw_centre_neg`, `raw_steep`, `raw_temperature`
- **Constraints**:
  - `scale ∈ (0,1)` via `sigmoid(raw_scale)` (logit-parameterized)
  - `centre < 0` via `-softplus(raw_centre_neg) - ε`
  - `steepness > 0` via `softplus(raw_steep) + ε`
  - `temperature > 0` via `softplus(raw_temperature) + ε`
- Lambda is computed over all positions, then zeroed at unmasked positions afterward

### Key divergence
Both formulas are mathematically equivalent in structure (sigmoid of entropy-scaled linear), but differ in:
- Repo A uses 3 params; Repo B uses 4 (adds a learnable temperature for the pre-entropy softmax)
- Repo A uses `H(p)` (standard entropy, always ≥ 0); Repo B uses negative entropy (always ≤ 0)
- Repo A's `ω_b` constraint uses negated softplus (less common); Repo B's centre uses direct negative softplus

---

## 4. Feedback Computation (What Gets Mixed)

This is where the implementations diverge most substantially.

### Repo A — operates in **embedding space**

The module computes a weighted embedding vector, then interpolates with the mask embedding.

**Mode 1: `topk` (default)**
```python
# Zero out mask token prob, take top-k, normalize, weighted-avg embeddings
topk_probs, topk_indices = torch.topk(probs, self.k, dim=-1)
feedback_embeds = sum(topk_embeds * topk_probs_norm)   # (B, L, H)
```

**Mode 2: `full` (ablation)**
```python
# Temp-scaled softmax over full vocab, matmul with embedding weight matrix
scaled_probs = softmax(log(probs) / tau, dim=-1)
feedback_embeds = scaled_probs @ embedding_layer.weight   # (B, L, H)
```

Both modes then produce a dense `(B, L, H)` tensor in hidden-dimension space.

### Repo B — operates in **token-index/probability space**

The module returns sparse index+weight pairs (or a dense probability vector), and the backbone is expected to consume these directly.

**Mode 1: `mixinputs_with_topk` (default)**
```python
# Returns a sparse tuple: (indices (B,T,k+1), probs (B,T,k+1))
# Component 1: original token index with weight (1 - λ)
# Component 2: top-k predicted indices with weights λ * topk_probs
final_indices = cat([input_ids.unsqueeze(-1), topk_indices], dim=-1)
final_probs   = cat([(1 - λ), λ * topk_probs], dim=-1)
return (final_indices, final_probs)
```

**Mode 2: `mixinputs_with_temp` (ablation)**
```python
# Dense probability vector
p_out = (1 - λ) * one_hot(xt) + λ * softmax(logits / temp)  # (B, T, V)
return p_out
```

### Key divergence
- Repo A works entirely in embedding space — the backbone receives a pre-computed embedding vector
- Repo B works in token/probability space — the backbone receives a sparse mixture of token indices or a soft distribution over vocabulary
- Repo A's approach requires the backbone to accept `inputs_embeds` kwarg; Repo B's approach requires the backbone to accept sparse `(indices, probs)` or a dense prob tensor
- Repo B's sparse tuple format is more memory-efficient: `(B, T, k+1)` vs `(B, L, H)` for Repo A (especially when H is large)
- Repo A's top-k zeroes out the mask token before selection; Repo B does not explicitly do this

---

## 5. Interpolation Strategy

### Repo A — two modes
1. **LERP** (default): `(1 - λ) * v0 + λ * v1`
2. **SLERP** (optional): Spherical linear interpolation in hidden space
   - Normalizes vectors, computes angle via `arccos(dot)`, uses sin-weighted combo
   - Falls back to LERP when vectors are nearly collinear (`dot > 0.9995`)
   - Controlled by `interp_mode='spherical'`

### Repo B — linear only
Only linear mixing, but applied in probability space rather than embedding space. No SLERP equivalent.

### Key divergence
- Repo A's SLERP option is unique — it respects the geometry of the embedding manifold when interpolating, which can be more principled than LERP for high-dimensional vectors but adds computation (trig ops, normalization)
- Repo B's probability-space mixing is simpler and more interpretable as a distribution mixture

---

## 6. Base Vector (v0) for Unmasked Positions

### Repo A
- `v0` is **always the mask token embedding**, regardless of position:
  ```python
  mask_embed = embedding_layer(self.mask_token_id_tensor)  # (H,)
  v0 = mask_embed.expand_as(real_embeds)                   # (B, L, H)
  ```
- Soft interpolation is computed everywhere, but final output uses `torch.where(is_mask_3d, soft_mask_embeds, real_embeds)` to restore real token embeddings at unmasked positions

### Repo B
- `v0` is **one-hot of the current token `xt`** (which for unmasked positions is the actual token)
- Lambda is explicitly zeroed at unmasked positions: `lambda_tensor[~mask_positions] = 0.0`
- So at unmasked positions: `(1 - 0) * one_hot(xt) + 0 * p_pred = one_hot(xt)` — identity

### Key divergence
- Repo A's approach computes soft embeddings at all positions (with mask_embed as v0), then masks out — cleaner for gradient flow since `torch.where` is differentiable
- Repo B zeros lambda at unmasked positions — the mixing formula reduces to identity naturally, but requires an explicit mask operation on the lambda tensor
- Repo A avoids contaminating the mixing with ground-truth embeddings (since v0 is always the mask token, not the real token) — this is explicitly called out in comments as intentional

---

## 7. Training Integration

Both use a two-pass approach with a stochastic gate during training.

### Repo A (`_forward_pass_diffusion` in `diffusion.py`)
```python
do_soft_masking = (use_soft_masking and rand() < p_sm)
if do_soft_masking:
    model_output = self._forward_with_soft_masking(xt, unet_conditioning)
    # _forward_with_soft_masking:
    #   Pass 1 (no_grad): raw logits → probs (pre-parameterization)
    #   Pass 2 (grad): soft embeddings → backbone → parameterized output
else:
    model_output = self.forward(xt, unet_conditioning)
```

Critical detail: Pass 1 uses **raw (pre-parameterization) logits** → `softmax`. This is intentional — using parameterized probs (which force `mask_index → -inf` and unmasked to one-hot) would collapse entropy and corrupt the feedback signal.

### Repo B (`nll` in `algo.py`)
```python
use_soft_mask = not train_mode or (rand() < sm_prob)
if use_soft_mask:
    log_x_theta_pass1 = self.forward(xt, sigma).detach()   # Pass 1
    log_x_theta = self.forward(xt, sigma, log_p_x0=log_x_theta_pass1)  # Pass 2
else:
    log_x_theta = self.forward(xt, sigma)
```

Note: Repo B feeds **parameterized log probs** (output of `_process_model_output`) into `TransparencyHead`, not raw logits. This means the mask-index channel is already forced to `-inf`. Repo B doesn't explicitly address this issue.

### Key divergence
- Repo A explicitly guards against feeding parameterized probs into the soft masking module, using raw logits instead — this is a deliberate design choice
- Repo B feeds parameterized log probs (already SUBS-processed), which may degrade entropy signal at masked positions since mask index is forced to `-inf`
- Repo A's gate probability (`p_sm`, default 0.5) is separately configurable from training; Repo B uses `sm_prob` from config
- Repo A's `use_soft_mask` during `val_mode` evaluates with `not train_mode=True`, so soft masking is always on during validation in Repo B

---

## 8. Inference / Sampling Integration

Both avoid extra NFE (number of function evaluations) at inference by caching probs from the previous decoding step.

### Repo A (`_ddpm_update` / `_sample`)
```python
# Returns (log_p_x0, x_next, raw_probs)
soft_inputs = self._build_soft_inputs(x, prev_probs)  # uses probs from step i-1
raw_logits, log_p_x0 = self._forward_pass_raw(x, sigma, inputs_embeds=soft_inputs)
raw_probs = raw_logits.softmax(dim=-1)  # cache for step i+1
```
- Caches `raw_probs` (pre-parameterization) across steps
- `sm_prev_probs = None` at step 0 → falls back to plain embedding lookup
- Noise removal step also reuses cached probs

### Repo B (`generate_samples` / `_ddpm_caching_update` in `MDLM_SM`)
```python
log_p_x0_cache_sm = None
for i in range(num_steps):
    log_p_x0_cache_sm, p_x0_cache, x_next, _ = self._ddpm_caching_update(
        x, t, dt, p_x0=p_x0_cache, log_p_x0_sm=log_p_x0_cache_sm, ...)
# Inside _ddpm_caching_update:
log_p_x0_sm = self.forward(x, sigma_t, log_p_x0_sm)  # reuses prev step log_p_x0
p_x0 = log_p_x0_sm.exp()
```
- Caches `log_p_x0_sm` (parameterized log probs) across steps

### Key divergence
- Repo A caches raw probs; Repo B caches parameterized log probs — same concern as training (parameterized values have mask index corrupted)
- Repo B integrates soft masking only with `ddpm_cache` sampler; Repo A works with `ddpm` sampler
- Repo B supports `mdlm`, `remdm-cap`, and `remdm-loop` sampling strategies within the same `_ddpm_caching_update` method — much richer sampling zoo
- Repo B adds nucleus sampling (`p_nucleus` threshold) after the forward pass to filter low-probability tokens before categorical sampling

---

## 9. Noise Schedule

### Repo A
- Introduces a **clipped noise schedule** for soft-masking training:
  - `t_min = 0.2`, `t_max = 0.8` (configurable)
  - Sampling extreme timesteps causes high gradient variance; clipping avoids this
  - Full schedule `[sampling_eps, 1.0]` preserved for baseline (non-SM) runs
  - Implemented in `_sample_t()`:
    ```python
    t = self.t_min + (self.t_max - self.t_min) * _eps_t
    ```

### Repo B
- Uses full schedule `[sampling_eps, 1.0]`, no clipping
- `LogLinear` noise schedule hardcoded (not configurable); Repo A supports `geometric`, `loglinear`, `cosine`, `cosinesqr`, `linear`

### Key divergence
- The clipped schedule in Repo A is an explicit optimization from the paper (Algorithm 1, Appendix A.2) — absent in Repo B
- Repo B has a richer set of **sampler strategies** at inference but fewer noise schedule options

---

## 10. Optimizer and Parameter Groups

### Repo A
```python
params = backbone.params + noise.params + soft_masking_module.params
optimizer = AdamW(params, lr=config.optim.lr)
```
- Single flat parameter group — same learning rate for everything

### Repo B
```python
param_groups = [
    {'params': main_params,         'lr': config.optim.lr},
    {'params': tran_head_params,    'lr': config.optim.tran_head_lr},
]
optimizer = AdamW(param_groups, ...)
```
- Two parameter groups — separate (potentially lower) learning rate for `TransparencyHead`
- This is a meaningful design choice: the transparency head is a small module with fast-adapting parameters; using a separate LR gives independent control

---

## 11. Monitoring / Observability

### Repo A
- No per-step logging of soft masking parameters

### Repo B
- `MDLM_SM.training_step` logs all 4 transparency params at every training step:
  ```python
  self.log('transparency/scale', ...)
  self.log('transparency/centre', ...)
  self.log('transparency/steepness', ...)
  self.log('transparency/temperature', ...)
  ```
- Makes it easy to see whether the module is learning meaningful values during training

---

## 12. Architecture Scope

### Repo A
Backbone support: DIT, DiMamba, AutoRegressive, HF-DIT (any `AutoModelForMaskedLM`)

Soft masking integration requires the backbone to accept `inputs_embeds` kwarg. Repo A adds this support to the DIT backbone.

### Repo B
Backbone: DIT only (hardcoded in `TrainerBase.__init__`)

Backbone needs to accept the sparse `(indices, probs)` tuple or dense prob tensor returned by `TransparencyHead`.

---

## 13. Code Quality Differences

| Aspect | Repo A | Repo B |
|---|---|---|
| mask_token_id buffer | Yes — `register_buffer('mask_token_id_tensor', ...)` | No — used inline |
| Early exit (no masks) | Yes — `if not is_mask.any(): return real_embeds` | No explicit check |
| AMP guard (fp16 entropy) | Yes — `probs = probs.float()` before `entr()` | Not present |
| Input validation | Yes — checks `probs.sum() ≈ 1` in `forward()` | No |
| Inline comments explaining paper eqs | Extensive | Moderate |
| SLERP support | Yes | No |
| Nucleus sampling | No | Yes |
| Config-driven hyperparams | `sm_topk`, `sm_feedback_mode`, `sm_tau_init`, `p_sm`, `t_min`, `t_max` | `init_scale`, `init_centre`, `init_steep`, `init_temperature`, `mixinputs_k`, `transparency_alg`, `sm_prob` |

---

## 14. Summary Table

| Dimension | Repo A (`mdlm_aryan`) | Repo B (`soft-masked-diffusion-language-models`) |
|---|---|---|
| Module name | `SoftMaskingModule` | `TransparencyHead` |
| Lambda params | 3 (ω_s, ω_a, ω_b) | 4 (scale, centre, steepness, temperature) |
| Lambda input | Shannon entropy H(p) | Negative entropy Σp·log p |
| Mixing domain | **Embedding space** | **Token-index / probability space** |
| Feedback mode 1 | Top-k embedding avg | Top-k sparse (indices, probs) tuple |
| Feedback mode 2 | Full-vocab embedding matmul | Full-vocab soft prob mix |
| Interpolation | LERP or SLERP | Linear only |
| v0 base vector | Always mask token embedding | One-hot of current token xt |
| Pass 1 probs | Raw (pre-parameterization) | Parameterized (post-SUBS) |
| AMP guard | Yes | No |
| Clipped noise schedule | Yes (t_min=0.2, t_max=0.8) | No |
| Separate LR for SM head | No | Yes |
| Parameter monitoring | No | Yes (4 params per step) |
| Nucleus sampling | No | Yes |
| Sampling strategies | ddpm | mdlm, remdm-cap, remdm-loop |
| Noise schedule options | 5 types | LogLinear only (hardcoded) |
| Backbone support | DIT, DiMamba, AR, HF | DIT only |
| Early-exit optimization | Yes | No |
| Buffer registration | Yes | No |

---

## 15. Notable Divergence: Raw vs Parameterized Probs

This is the most semantically important difference. In `subs` parameterization, `_subs_parameterization` does two things:
1. Forces `logits[:, :, mask_index] = -inf`
2. For unmasked positions, forces all logits to `-inf` except the true token

If you feed these parameterized probs into the soft-masking module:
- At mask positions: mask token has zero probability (good, it's what we want to predict away from), but unmasked positions are collapsed to one-hot — this kills entropy and makes λ large everywhere
- More critically, the feedback signal for masked positions reflects the non-mask distribution correctly, but the entropy landscape is distorted

**Repo A explicitly prevents this** by using raw backbone logits (before parameterization) for the Pass 1 feedback signal, with extensive inline comments explaining why.

**Repo B does not address this** — it passes `log_x_theta` (output of `self.forward()` which applies parameterization) to `TransparencyHead`. This is a potential correctness concern, particularly for the entropy-based λ computation.

---

## 16. What Each Repo Does Better

### Repo A does better:
- **Correctness**: Uses raw pre-parameterization probs for feedback — avoids the SUBS distortion problem
- **Interpolation geometry**: SLERP option for more principled vector interpolation
- **Noise schedule**: Clipped schedule reduces gradient variance at extremes during SM training
- **Robustness**: AMP guard, input validation, early-exit, buffer registration
- **Architecture breadth**: Works with DiMamba, AR, HF models, not just DIT

### Repo B does better:
- **Memory efficiency**: Sparse `(indices, probs)` format avoids expanding to full embedding dimension
- **Observability**: Per-step logging of all transparency parameters
- **Optimizer design**: Separate learning rate for the transparency head
- **Sampling richness**: Multiple sampler strategies (mdlm, remdm-cap, remdm-loop) + nucleus sampling
- **Temperature for top-k**: `get_only_topk_probs` uses softmax over top-k logits (not normalized raw probs like Repo A)
- **Modularity**: Clean class hierarchy (`TrainerBase → Diffusion → AbsorbingState → MDLM → MDLM_SM`)
