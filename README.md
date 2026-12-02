# motoman-vla

A single-arm **Vision-Language-Action (VLA)** policy that writes out its plan before acting, trained for multi-step 3-cube stacking on a **Motoman SDA10F + Robotiq 2F-85** shelf cell in MuJoCo on a single 8 GB GPU (RTX 2080 Super).

![CoTinyVLA single-arm 3-cube tower demo with live Plan/Now chain-of-thought reasoning](media/demo_tower.gif)

Inspired by **CoTinyVLA** ([Lee et al., 2026](#reference)), the policy (`motoman_vla/cotiny.py`) pairs a `Qwen3.5-0.8B` vision-language backbone (with LoRA) and a conditional flow-matching action head. Before moving, the model looks at a side camera and wrist camera and writes out its plan and current step (e.g., `Plan: 1. red onto yellow. 2. green onto red. / Now: reach the green cube / Act:`), then predicts an 8-step joint and gripper trajectory.

Training demos come from a state-conditioned replanner (`motoman_vla/state_expert.py`) that can recover and finish a tower from disturbed states, enabling both recovery demonstrations and automated DAgger (`scripts/cotiny_dagger.py`). On **100 unseen test episodes**, the policy follows the language instruction on **98%** of first grasps and completes **38%** of full 3-cube towers (`86%` place at least one cube).

---

## Demos

![4-stage CoTinyVLA stacking progression showing Plan/Now reasoning transitions](media/stack_storyboard.png)

Watch full 720p clips and raw camera feeds on the **[Video Demos page](docs/demos.md)**.

![Simulated Motoman SDA10F shelf cell and policy camera inputs](media/scene.png)

---

## Results

Training (`10M`), DAgger (`30M`), validation (`50M`), and test (`60M`) use completely separate random seed ranges. Each layout is tested with two different instructions on the exact same starting scene (counterfactual pairs) to verify the robot actually reads the color order. Full JSON logs for every run are in [docs/eval_summaries.json](docs/eval_summaries.json).

### Final Test Set (`100` unseen episodes, `seed=60M+`)

Evaluated once on 50 untouched layouts x 2 instructions using the Round 5 checkpoint (`replan=4`, `5`-sample medoid, single-pass hidden-state cache, `fp16` on CUDA):

| Metric | Score | 95% Wilson CI |
|---|---:|---:|
| **Full 3-cube towers** | **38.0% (38/100)** | `[29.1%, 47.8%]` |
| **Placed at least 1 cube** | **86.0% (86/100)** | `[77.9%, 91.5%]` |
| **Picked correct first cube** | **98.0% (98/100)** | `[93.0%, 99.4%]` |
| **Switched cube on counterfactual instruction** | **97.4% (38/39 pairs)** | `[86.8%, 99.5%]` |
| **Placement accuracy** *(123 successful drops)* | **1.3 cm** median XY error | `+0.0 cm` median height |

**Where failures happen:** Placing the first cube works **86%** of the time, and once the second cube is on top, **88%** (`38/43`) finish cleanly. The bottleneck is stacking the **second cube onto the 1-cube tower** (`43/86 = 50%`), which accounts for **69%** of all failures (mostly off-target releases, missed lifts, wrong-cube grabs after placement, and slips).

### Development Progression (`val` split, `seed=50M+`)

Inference settings (`replan=4`, `5` samples) and checkpoint selection were tuned on `val` (`n=20` early on, `n=40` later). Because a 40-episode eval has a ~+/-15% confidence interval, the 1-episode swings across DAgger Rounds 3-6 (`47.5%-50.0%`) are noise. The two clear breakthroughs were **joint LoRA + head fine-tuning** and **replanning every 4 steps instead of 8**.

| Milestone | Split & n | Full Towers (95% CI) | Mean Stage | Grounded (1st Lift) | Takeaway |
|---|---:|---:|---:|---:|---|
| CoTiny v1 (L1 head) | `val`, 20 | 0.0% `[0.0%, 16.1%]` | 0.10 | 30.0% *(6/6 lifted)* | Right cube when lifted, but hovered |
| + Flow head + idle frames dropped (head FT) | `val`, 20 | 0.0% `[0.0%, 16.1%]` | 0.55 | 100% | Hover gone (42% of raw frames were idle) |
| + Joint fine-tuning (LoRA + flow head) | `val`, 20 | 20.0% `[8.1%, 41.6%]` | 0.80 | 80.0% | First full 3-cube towers |
| DAgger Round 3 (replan every 8 steps) | `val`, 40 | 10.0% `[4.0%, 23.1%]` | 0.75 | 95.0% | Stuck on second cube |
| DAgger Round 3 + **replan every 4 steps** | `val`, 40 | 40.0% `[26.3%, 55.4%]` | 1.28 | 95.0% | Biggest single jump (zero retraining) |
| DAgger Rounds 3-6 + 5-sample chunking *(peak R5)* | `val`, 40 | 50.0% `[35.2%, 64.8%]` | 1.28 | 95.0% | R3/R5/R6 (`47.5%-50.0%`) within noise |
| **Final test eval (Round 5, 5-sample medoid)** | **`test`, 100** | **38.0% `[29.1%, 47.8%]`** | **1.29** | **98.0%** | **Unbiased final benchmark** |

### Speed on an RTX 2080 Super (8 GB VRAM)

Measured over `8,837` replans during the 100-episode test run (`fp16` VLM + `fp32` flow head, single-pass cache, ~2.6 GB VRAM per worker):

| Step | Median | p95 |
|---|---:|---:|
| **Steady-state replan (`Now:` + `Act:` + flow head)** | **750 ms** | **899 ms** |
| **First replan (also writes `Plan:`)** | **1329 ms** | - |
| **Flow head only (5 samples x 10 Euler steps)** | **13.5 ms** | - |

Each 4-step chunk covers `400 ms` at 10 Hz, so steady-state inference is currently ~1.9x slower than real-time (the simulator pauses for the policy). Almost all latency comes from `Qwen3.5` falling back to pure PyTorch without optional `causal-conv1d` and `flash-linear-attention` CUDA kernels.

---

## How It Works

```text
MuJoCo Shelf Cell (side + wrist RGB, 8-D joint/gripper state, 10 Hz)
  │
  ▼
State-Conditioned Expert (StackStateExpert) ──► Clean + Recovery Demos
  │                                               ▲
  │  Expert takeover on DivergenceGate            │ (Stage-1 DAgger)
  ▼                                               │
CoTinyPolicy (Qwen3.5-0.8B + LoRA + FlowHead) ────┘
  1. Writes "Plan: ... / Now: <subgoal> / Act:" (fp16, single-pass cache)
  2. Samples 5 flow chunks -> picks medoid -> executes first 4 steps
```

---

## Quickstart

> **GPU note:** Training (`scripts/cotiny_train.py`) requires a CUDA GPU (tested on an 8 GB RTX 2080 Super). Data collection and MuJoCo simulation run on CPU/EGL.

```bash
# Setup (NixOS or standard Linux with uv)
nix-shell
# or: uv sync && source .venv/bin/activate && export PYTHONPATH="$PWD"

# 1. Collect 3-cube demos (clean + recovery modes) and drop idle dwell frames
python scripts/stack_collect.py --episodes 400 --workers 8 --out data/cotiny_stack3
python scripts/cotiny_drop_idle.py --src data/cotiny_stack3 --dst data/cotiny_stack3_noidle

# 2. Train CoTinyPolicy (LoRA + flow head)
python -u scripts/cotiny_train.py \
  --data data/cotiny_stack3_noidle --head flow --steps 5000 --out outputs/train/cotiny_flow

# 3. Run resumable DAgger focused on second-cube recoveries
python -u scripts/cotiny_dagger.py \
  --init outputs/train/cotiny_flow/last --rounds 6 --expert-stages 1 --expert-frac 0.7 \
  --n-action-steps 4 --runner-opts "n_samples=5,agg=medoid,single_pass=true"

# 4. Evaluate on held-out test layouts (2 parallel fp16 workers fit in 8 GB)
python scripts/stack_eval.py \
  --policy outputs/cotiny_dagger/round5_train/last -n 50 --orders 2 --workers 2 \
  --kind stack3 --split test --n-action-steps 4 \
  --runner-opts "n_samples=5,agg=medoid,single_pass=true" --tag test100_medoid
python scripts/stack_failures.py outputs/cotiny_dagger/round5_train/stack_eval_stack3_test100_medoid.json

# 5. Watch live in MuJoCo or record 720p videos
./scripts/stack_view.sh --policy outputs/cotiny_dagger/round5_train/last --device cuda --pairs 5
python scripts/stack_record.py --policy outputs/cotiny_dagger/round5_train/last -n 4 \
  --n-action-steps 4 --runner-opts "n_samples=5,agg=medoid,single_pass=true"
```

---

## Limitations & Next Steps

- **No-reasoning ablation:** We still need to train the exact same model and data without `Plan:`/`Now:` text to measure how much of the 98% grounding comes from chain-of-thought versus VLM LoRA fine-tuning alone.
- **Idle-frame timing mismatch:** `cotiny_drop_idle.py` removes ~42% of frames after recording (while keeping unfiltered `stats.json`), which compresses training time relative to 10 Hz inference. Regenerating demos with `dwell=(0, 0)` on the expert will fix this cleanly.
- **Improving second-cube stacking:** High-leverage next experiments include comparing `median` vs. `medoid` and shorter replans (`replan=2`) on `val`, training on 4-step delta joint chunks (`a - s`) with higher gripper loss weight, filtered self-distillation on self-succeeded episodes, and bumping camera resolution from `192x192` to `256x256`.
- **Real-time & hardware transfer:** Installing `causal-conv1d` and `flash-linear-attention` to bring replanning under `400 ms`, calibrating physical camera extrinsics, and connecting `CoTinyRunner` to a rate-limited ROS/ZMQ robot bridge.

---

## Reference

- M. Lee et al., *"CoTinyVLA: Chain-of-Thought Distillation for a Sub-Billion-Parameter Vision-Language-Action Model,"* [arXiv:2607.25487](https://arxiv.org/abs/2607.25487), 2026.

## License

Released under the [MIT License](LICENSE).
