# motoman-vla

Single-arm **reasoning-before-acting Vision-Language-Action (CoTinyVLA-style)** policy for language-conditioned multi-step 3-cube stacking on a **Motoman SDA10F + Robotiq 2F-85** shelf cell in MuJoCo, trained and iterated entirely on a single 8 GB consumer GPU (RTX 2080 Super).

![CoTinyVLA single-arm 3-cube tower demo with live Plan/Now chain-of-thought reasoning](media/demo_tower.gif)

The policy (`motoman_vla/cotiny.py`) is an independent clean-room implementation inspired by **CoTinyVLA** ([Lee et al., 2026](#references)), built on `Qwen3.5-0.8B` with LoRA and a 4-block FiLM-MLP conditional flow-matching head. Before predicting an 8-step joint and gripper action chunk, the VLM writes out the task plan and current subgoal (e.g., `Plan: 1. red onto yellow. 2. green onto red. / Now: reach the green cube / Act:`), reusing the generation KV/recurrent cache for single-pass hidden-state extraction at `Act:` and selecting the medoid across 5 flow samples. Training data comes from an online state-conditioned replanner (`motoman_vla/state_expert.py`, `motoman_vla/ik.py`) that can finish a tower from arbitrary disturbed states, letting `motoman_vla/stack_data.py` record clean runs alongside recovery episodes for noise bursts, missed grasps, wrong-cube grabs, and mid-episode takeovers. On a fresh 100-episode held-out test split (`50` untouched layouts x `2` counterfactual instructions, `seed=60,000,000+`), the Round 5 DAgger policy achieves **38.0% full 3-cube towers** (`38/100`, 95% Wilson CI `[29.1%, 47.8%]`), **86.0% first-cube placement** (`mean stage 1.29`), **98.0% first-lift language grounding** (`98/100`, 95% CI `[93.0%, 99.4%]`), and **97.4% counterfactual differentiation** (`38/39` pairs), compared to **50.0%** (`20/40`, 95% CI `[35.2%, 64.8%]`) on the smaller validation split used during tuning.

---

## Demos & Media

![4-stage CoTinyVLA stacking progression showing Plan/Now reasoning transitions](media/stack_storyboard.png)

Watch full 720p evaluation clips and raw policy-camera feeds on the **[Video Demos page](docs/demos.md)**.

### Simulated Shelf Cell & Camera Views

![Simulated Motoman SDA10F shelf cell and policy camera inputs](media/scene.png)

---

## Results

All evaluations use disjoint seed ranges for training (`10M`), DAgger (`30M`), validation (`val`, `50M`), and final testing (`test`, `60M`). Every layout is evaluated with paired counterfactual instructions (identical initial scene, different target stacking order, e.g., *"stack the green cube on the yellow cube, then the red cube on the green cube"*). Full per-run JSON summaries with Wilson confidence intervals, failure histograms, and latency stats are recorded in [docs/eval_summaries.json](docs/eval_summaries.json).

### Held-Out Test Split (`split=test`, `n=100`, `seed=60,000,000+`)

Evaluated once on 50 untouched layouts x 2 counterfactual orders using the Round 5 checkpoint (`replan=4`, `n_samples=5`, `agg=medoid`, `single_pass=true`, `fp16` on CUDA):

| Metric | Result | 95% Wilson CI | Notes |
|---|---:|---:|---|
| **Full 3-cube towers** | **38.0% (38/100)** | `[29.1%, 47.8%]` | `43/100` reached stage 2 (`5` knocked or unreleased before settling) |
| **Mean stage (0-2)** | **1.29** | - | Matches `val` (`1.28`); `86/100` placed at least 1 cube |
| **Lifted any cube** | **99.0% (99/100)** | `[94.6%, 99.8%]` | - |
| **Grounded (1st lift)** | **98.0% (98/100)** | `[93.0%, 99.4%]` | Matches or exceeds `val` (`95.0%`) |
| **Counterfactual differs** | **97.4% (38/39 pairs)** | `[86.8%, 99.5%]` | Same initial scene, different first cube lifted |
| **Empty closes / ep** | **0.68** | - | - |

**Stage progression & failure breakdown (`test`, `n=100`):**
- **Stage 0 -> 1 (first cube onto base):** **86 / 100 (86%)** succeeded (`14` failures: `released_away: 6`, `wrong_cube: 4`, `slipped: 3`, `holding_at_end: 1`).
- **Stage 1 -> 2 (second cube onto 1-cube tower):** **43 / 86 (50%)** succeeded (`43` of the `62` total failures, or **69%**, occur here: `released_away: 10`, `never_lifted: 10`, `wrong_cube: 6`, `slipped: 5`, `knocked_tower: 5`, `picked_tower_apart: 3`, `holding_at_end: 3`, `missed_tower: 1`).
- **Stage 2 -> done (clean release & hold):** **38 / 43 (88%)** held and completed (`5` failures: `released_away: 2`, `knocked_tower: 1`, `wrong_cube: 1`, `slipped: 1`).
- **Placement precision:** Across `123` successful cube placements, median XY offset from tower center was **1.3 cm** (`max 2.5 cm`) with **+0.0 cm** median height offset.

### Development Progression (`split=val`, `seed=50,000,000+`)

The validation split was used to iterate on data cleaning, training, and inference settings (`replan=4`, `n_samples=5`). Note that early rows use `n=20` episodes and later rows use `n=40`. At `n=40`, the 95% Wilson CI is roughly +/-15 percentage points, so 1-episode differences across DAgger rounds 3-6 (`47.5%-50.0%`) are within sampling noise. The two clear large effects on `val` are joint LoRA + head fine-tuning (`0% -> 20%`) and replanning every 4 steps instead of 8 (`10% -> 40%`).

| Stage / Intervention | Split & n | Full Towers | 95% Wilson CI | Mean Stage (0-2) | Lifted Any | Grounded (1st Lift) | CF Differs | Key Takeaway |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **CoTiny v1** (`Qwen3.5-0.8B` + LoRA CoT, L1 head) | `val`, 20 | 0.0% (0/20) | `[0.0%, 16.1%]` | 0.10 | 30.0% | 30.0% (6/6 lifted) | 100% | Lifted right cube when it grasped, but hovered above target |
| + FlowHead + **idle/dwell frames removed** (head FT) | `val`, 20 | 0.0% (0/20) | `[0.0%, 16.1%]` | 0.55 | 100% | 100% | 100% | Hover eliminated (42% of raw demos were idle dwell frames) |
| + Joint FT (LoRA + FlowHead) | `val`, 20 | 20.0% (4/20) | `[8.1%, 41.6%]` | 0.80 | 80.0% | 80.0% | 100% | First full 3-cube towers |
| CoTiny DAgger Round 3 (replan 8, base) | `val`, 40 | 10.0% (4/40) | `[4.0%, 23.1%]` | 0.75 | 95.0% | 95.0% | 100% | Bottlenecked on second cube (stage 1 -> 2) |
| CoTiny DAgger Round 3 + **replan every 4 steps** | `val`, 40 | 40.0% (16/40) | `[26.3%, 55.4%]` | 1.28 | 97.5% | 95.0% | 100% | Largest single gain (zero retraining) |
| CoTiny DAgger Round 3 + replan 4 + 5-sample median | `val`, 40 | 47.5% (19/40) | `[32.9%, 62.5%]` | 1.30 | 100% | 97.5% | 100% | `64.7%` (11/17) from stage 1 (`expert_stages=1`) |
| CoTiny DAgger Round 4 *(stage-1 prefixing)* | `val`, 40 | 27.5% (11/40) | `[16.1%, 42.8%]` | 1.03 | 92.5% | 90.0% | 100% | `76.5%` (13/17) from stage 1; cube-1 regressed |
| CoTiny DAgger Round 5 *(stage-1 prefixing)* | `val`, 40 | 50.0% (20/40) | `[35.2%, 64.8%]` | 1.28 | 95.0% | 95.0% | 100% | Selected for `test` eval (`0.58` empty closes/ep) |
| CoTiny DAgger Round 6 *(stage-1 prefixing)* | `val`, 40 | 47.5% (19/40) | `[32.9%, 62.5%]` | 1.30 | 97.5% | 95.0% | 100% | Within noise of Round 5; `76.5%` (13/17) from stage 1 |
| **Round 5 on untouched test split** *(5-sample medoid)* | **`test`, 100** | **38.0% (38/100)** | **`[29.1%, 47.8%]`** | **1.29** | **99.0%** | **98.0%** | **97.4%** | **Unbiased final benchmark (no hyperparameter tuning)** |

### Inference Latency (RTX 2080 Super, 8 GB VRAM)

Measured with CUDA-synchronized timers (`CoTinyRunner.latency_summary()`) across `8,837` replans during the 100-episode test evaluation (`fp16` VLM weights + `fp32` flow head, single-pass cached hidden-state extraction, 2 concurrent eval workers sharing ~6.0 / 8.2 GB VRAM):

| Stage | Median | p95 | Notes |
|---|---:|---:|---|
| **Steady-state replan (`Now:` + `Act:` + flow head)** | **750.2 ms** | **898.7 ms** | ~2.6 GB VRAM per worker in `fp16` |
| **First replan (`Plan:` + `Now:` + `Act:` + flow head)** | **1328.8 ms** | - | Generates episode plan once, then caches it |
| **VLM generation + 1-token cached hidden state** | **736.6 ms** | - | Single-pass cache trims ~35-40 ms vs. re-encoding (`0.0017 rad` mean action diff) |
| **Flow head (5 samples x 10 Euler steps)** | **13.5 ms** | - | Negligible vs. VLM autoregressive decode |

*Real-time gap:* Each 4-step action chunk spans `400 ms` of simulated time at 10 Hz, so `750 ms` steady-state latency is roughly **1.9x slower than real-time** on an RTX 2080 Super (the simulator waits for the policy). Profiling shows `Qwen3.5-0.8B` falls back to pure-PyTorch implementations of `causal_conv1d` and `gated_delta_rule` without the optional `causal-conv1d` and `flash-linear-attention` CUDA kernels; installing those kernels (or running on a newer GPU) is required before real-time physical deployment.

---

## Architecture

```text
MuJoCo Shelf Cell (Motoman SDA10F right arm + Robotiq 2F-85, 10 Hz)
  │  2x RGB (right_cam, wrist_cam) + 8-D joint/gripper state
  ▼
State-Conditioned Expert (StackStateExpert) ──► Clean + Recovery Demos
  │                                               ▲
  │  Expert takeover on DivergenceGate trigger    │ (Stage-1 Targeted DAgger)
  ▼                                               │
CoTinyPolicy (Qwen3.5-0.8B + LoRA + FlowHead) ────┘
  │  1. Autoregressive CoT: "Plan: ... \nNow: <subgoal>\nAct:" (fp16, single-pass cache)
  │  2. 4-block FiLM-MLP conditional flow head -> 8-step joint/gripper chunk
  │  3. Inference: replan every 4 steps, 5-sample medoid, binary gripper snap
  ▼
Counterfactual Eval & Failure Tracer (EvalTracer, stack_eval.py, stack_failures.py)
```

---

## Quickstart

### Environment Setup

> **Hardware note:** Training (`scripts/cotiny_train.py`) requires a CUDA GPU (`dev = "cuda"`), and was developed and tested on a single 8 GB RTX 2080 Super (`fp16` mixed precision with gradient checkpointing). Data collection and MuJoCo simulation run on CPU/EGL.

```bash
# On NixOS (auto-syncs .venv and configures EGL/GLFW/FFmpeg)
nix-shell

# Or on standard Linux with uv installed
uv sync
source .venv/bin/activate
export PYTHONPATH="$PWD"
```

### CoTinyVLA Workflow

```bash
# 1. Collect 3-cube stacking demos (clean + recovery modes) with Plan/Now reasoning labels
python scripts/stack_collect.py --episodes 400 --workers 8 --out data/cotiny_stack3

# 2. Remove idle dwell frames while keeping gripper transitions
python scripts/cotiny_drop_idle.py --src data/cotiny_stack3 --dst data/cotiny_stack3_noidle

# 3. Train CoTinyPolicy (Qwen3.5-0.8B + LoRA + FlowHead, requires CUDA)
python -u scripts/cotiny_train.py \
  --data data/cotiny_stack3_noidle --head flow --steps 5000 --out outputs/train/cotiny_flow

# 4. Run resumable CoTiny DAgger (with stage-1 expert prefixing for second-cube corrections)
python -u scripts/cotiny_dagger.py \
  --init outputs/train/cotiny_flow/last --rounds 6 --expert-stages 1 --expert-frac 0.7 \
  --n-action-steps 4 --runner-opts "n_samples=5,agg=medoid,single_pass=true"

# 5. Evaluate on validation (seed=50M) or fresh test split (seed=60M) with parallel fp16 workers
python scripts/stack_eval.py \
  --policy outputs/cotiny_dagger/round5_train/last -n 50 --orders 2 --workers 2 \
  --kind stack3 --split test --n-action-steps 4 \
  --runner-opts "n_samples=5,agg=medoid,single_pass=true" --tag test100_medoid
python scripts/stack_failures.py outputs/cotiny_dagger/round5_train/stack_eval_stack3_test100_medoid.json

# 6. Watch live in MuJoCo (with Plan/Now overlay) or record 720p videos
./scripts/stack_view.sh --policy outputs/cotiny_dagger/round5_train/last --device cuda --pairs 5
python scripts/stack_record.py --policy outputs/cotiny_dagger/round5_train/last -n 4 \
  --n-action-steps 4 --runner-opts "n_samples=5,agg=medoid,single_pass=true"
```

---

## Limitations & Next Steps

- **No-reasoning ablation pending:** We have not yet trained a matched `Qwen3.5-0.8B` + LoRA + `FlowHead` baseline without `Plan:` / `Now:` generation on the same dataset. Running that ablation is the top priority to separate how much of the `98.0%` language grounding comes from explicit chain-of-thought generation versus VLM LoRA fine-tuning.
- **Idle-frame filtering timing mismatch:** `scripts/cotiny_drop_idle.py` removes ~42% of frames post-hoc (and copies `stats.json` from the unfiltered dataset). As a result, the `t - HIST` history frame and 8-step action chunk span compressed, uneven real time during training while inference runs at uniform 10 Hz. Regenerating demos directly with `dwell=(0, 0)` on `StackStateExpert` will eliminate this discrepancy cleanly.
- **Closing the Stage 1 -> 2 bottleneck (69% of test failures):**
  - *Inference sweeps on `val`:* Directly compare `agg=median` vs. `agg=medoid`, shorter replanning (`replan=2`) with temporal ensembling, and log generated `Now:` text on `wrong_cube` / `picked_tower_apart` failures to separate VLM subgoal errors from motor-head errors.
  - *Action head & loss:* Match the training chunk to the executed horizon (`CHUNK=4` or early-step weighting), predict joint deltas (`a - s`) instead of absolute targets, and upweight the gripper dimension to target `released_away` and `slipped` failures.
  - *On-policy self-distillation & balanced DAgger:* Collect self-succeeded full-tower trajectories on fresh training seeds (filtered BC) and rebalance DAgger sampling (50/50 full episodes vs. stage-1 prefixing with clean replay) so cube-1 reliability does not drift while improving cube-2 placement.
  - *Higher camera resolution:* Scale inputs from `192x192` to `256x256`+ for sharper wrist-camera alignment cues when placing the third cube onto a 1-cube tower.
- **Real-time kernels & sim-to-real transfer:** Install `causal-conv1d` and `flash-linear-attention` for `Qwen3.5-0.8B` to push steady-state replanning below the `400 ms` 10 Hz chunk budget, calibrate real camera extrinsics in `xmls/scenes/motoman_vla_shelf.xml`, expand visual domain randomization, and serve `CoTinyRunner` over a rate-limited ROS/ZMQ bridge.

---

## References

- **CoTinyVLA:** M. Lee, C. Kim, C. Gu, S. Kim, S. R. Choi, D. Hwang, D. Ryu, and S. Kim, *"CoTinyVLA: Chain-of-Thought Distillation for a Sub-Billion-Parameter Vision-Language-Action Model,"* [arXiv:2607.25487](https://arxiv.org/abs/2607.25487), 2026.

---

## License

Released under the [MIT License](LICENSE).
