# motoman-vla

Single-arm **reasoning-before-acting Vision-Language-Action (CoTinyVLA)** policy for language-conditioned multi-step 3-cube stacking on a **Motoman SDA10F + Robotiq 2F-85** shelf cell in MuJoCo, trained and iterated entirely on a single 8 GB consumer GPU (RTX 2080 Super).

![CoTinyVLA single-arm 3-cube tower rollout with live Plan/Now chain-of-thought reasoning](media/demo_tower.gif)

The policy (`motoman_vla/cotiny.py`) follows a CoTinyVLA-style design built on `Qwen3.5-0.8B` with LoRA and a 4-block FiLM-MLP conditional flow-matching head. Before predicting an 8-step joint and gripper action chunk, the VLM writes out the task plan and current subgoal (e.g., `Plan: 1. red onto yellow. 2. green onto red. / Now: reach the green cube / Act:`), which forces the model to ground the color instruction instead of guessing from motion. Training data comes from an online state-conditioned replanner (`motoman_vla/state_expert.py`, `motoman_vla/ik.py`) that can finish a tower from arbitrary disturbed states, letting `motoman_vla/stack_data.py` record clean runs alongside recovery episodes for noise bursts, missed grasps, wrong-cube grabs, and mid-episode takeovers. Filtering out idle dwell frames, replanning every 4 steps instead of 8, taking the median of 5 flow samples, and running 6 rounds of stage-1-prefixed DAgger (`motoman_vla/dagger.py`, `scripts/cotiny_dagger.py`) brought held-out 3-cube stacking from 0% to 50.0% full towers across 40 counterfactual episodes, with 95% first-lift language grounding, 100% counterfactual differentiation, and 76.5% second-cube completion.

---

## Rollout Demos & Media

![4-stage CoTinyVLA rollout progression showing Plan/Now reasoning transitions](media/rollout_storyboard.png)

| Demo | Description | File |
|---|---|---|
| **Multi-episode tower showcase** | Held-out 3-cube tower completions with side/wrist camera insets and live CoT overlay | [media/cotiny_towers_compilation.mp4](media/cotiny_towers_compilation.mp4) |
| **Full tower rollout (Episode 20)** | 720p held-out rollout: *"stack the red cube on the yellow cube, then the green cube on the red cube"* | [media/cotiny_tower_ep20.mp4](media/cotiny_tower_ep20.mp4) |
| **Full tower rollout (Episode 5)** | 720p held-out rollout on a different randomized layout and color ordering | [media/cotiny_tower_ep5.mp4](media/cotiny_tower_ep5.mp4) |
| **DAgger Round 5 policy cameras** | Raw dual-camera policy view (`right_cam` + `wrist_cam`) from Round 5 evaluation | [media/cotiny_dagger_r5_eval.mp4](media/cotiny_dagger_r5_eval.mp4) |

### Simulated Shelf Cell & Camera Views

![Simulated Motoman SDA10F shelf cell and policy camera inputs](media/scene.png)

---

## Results

Evaluated on held-out layouts with paired counterfactual instructions (identical initial scene, different target stacking order, e.g., *"stack the green cube on the yellow cube, then the red cube on the green cube"*).

| Stage / Intervention | Eval Eps | Full Towers | Mean Stage (0–2) | Lifted Any | Grounded (1st Lift) | CF Differs | Key Takeaway |
|---|---:|---:|---:|---:|---:|---:|---|
| **CoTiny v1** (`Qwen3.5-0.8B` + LoRA CoT, L1 head) | 20 | 0.0% (0/20) | 0.10 | 30.0% | **100% (6/6)** | - | Explicit CoT solved language grounding; hovers above target |
| + FlowHead + **idle/dwell frames removed** (head FT) | 20 | 0.0% (0/20) | 0.55 | **100%** | **100%** | - | Hover eliminated (42% of raw demos were idle dwell frames) |
| + Joint FT (LoRA + FlowHead) | 20 | 20.0% (4/20) | 0.80 | 100% | - | - | First full 3-cube towers |
| CoTiny DAgger Round 3 (replan 8, base) | 40 | 10.0% (4/40) | 0.75 | - | - | - | Bottlenecked on second cube (stage 1 → 2) |
| CoTiny DAgger Round 3 + **replan every 4 steps** | 40 | 40.0% (16/40) | 1.28 | 97.5% | 95.0% | 100% | Largest single gain (zero retraining) |
| CoTiny DAgger Round 3 + **replan 4 + 5-sample median** | 40 | 47.5% (19/40) | 1.30 | 100% | 97.5% | 100% | 64.7% (11/17) completion from stage 1 (`expert_stages=1`) |
| **CoTiny DAgger Round 5** *(stage-1 prefixing)* | **40** | **50.0% (20/40)** | **1.28** | **95.0%** | **95.0%** | **100%** | Best full-tower rate; 0.58 empty closes/ep |
| **CoTiny DAgger Round 6** *(stage-1 prefixing)* | **40** | **47.5% (19/40)** | **1.30** | **97.5%** | **95.0%** | **100%** | **76.5% (13/17)** from stage 1 (100% grounded) |

---

## Architecture

```text
MuJoCo Shelf Cell (Motoman SDA10F right arm + Robotiq 2F-85, 10 Hz)
  │  2× RGB (right_cam, wrist_cam) + 8-D joint/gripper state
  ▼
State-Conditioned Expert (StackStateExpert) ──► Clean + Recovery Demos
  │                                               ▲
  │  Expert takeover on DivergenceGate trigger    │ (Stage-1 Targeted DAgger)
  ▼                                               │
CoTinyPolicy (Qwen3.5-0.8B + LoRA + FlowHead) ────┘
  │  1. Autoregressive CoT: "Plan: ... \nNow: <subgoal>\nAct:"
  │  2. 4-block FiLM-MLP conditional flow head -> 8-step joint/gripper chunk
  │  3. Inference: replan every 4 steps, 5-sample median, binary gripper snap
  ▼
Counterfactual Eval & Failure Tracer (EvalTracer, stack_eval.py, stack_failures.py)
```

---

## Quickstart

### Environment Setup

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

# 3. Train CoTinyPolicy (Qwen3.5-0.8B + LoRA + FlowHead)
python -u scripts/cotiny_train.py \
  --data data/cotiny_stack3_noidle --head flow --steps 5000 --out outputs/train/cotiny_flow

# 4. Run resumable CoTiny DAgger (with stage-1 expert prefixing for second-cube corrections)
python -u scripts/cotiny_dagger.py \
  --init outputs/train/cotiny_flow/last --rounds 6 --expert-stages 1 --expert-frac 0.7 \
  --n-action-steps 4 --runner-opts "n_samples=5"

# 5. Evaluate on held-out counterfactual layouts and inspect failure modes
python scripts/stack_eval.py \
  --policy outputs/cotiny_dagger/round5_train/last -n 20 --kind stack3 \
  --n-action-steps 4 --runner-opts "n_samples=5" --tag eval_r5
python scripts/stack_failures.py outputs/cotiny_dagger/round5_train/stack_eval_stack3_eval_r5.json

# 6. Watch live in MuJoCo (with Plan/Now overlay) or record 720p videos
./scripts/stack_view.sh --policy outputs/cotiny_dagger/round5_train/last --device cuda --pairs 5
python scripts/stack_record.py --policy outputs/cotiny_dagger/round5_train/last -n 4 \
  --n-action-steps 4 --runner-opts "n_samples=5"
```

---

## Future Work

- **Shorter training chunks & delta actions:** The flow head currently trains on 8-step absolute joint chunks even though inference only executes the first 4 steps. Matching training to a 4-step horizon (or weighting early steps) and predicting delta actions (`a - s`) should sharpen fine placement motions and further discourage stalling.
- **Higher-resolution camera inputs:** Input frames were kept at `192x192` to fit within 8 GB of VRAM. Scaling up to `256x256`+ on a larger GPU would give the wrist camera cleaner alignment cues when setting the third cube onto a stacked tower.
- **RL fine-tuning over the flow head:** Now that imitation + DAgger reaches 50% full-tower completion, the checkpoint is a strong starting point for RL post-training (such as residual RL or flow-policy RL over cached VLM features) to directly penalize slips, off-tower releases, and knocked towers.
- **Sim-to-real transfer:** Calibrating real camera extrinsics into `xmls/scenes/motoman_vla_shelf.xml`, expanding visual domain randomization (lighting, textures, distractors), and serving `CoTinyRunner` over a rate-limited ROS/ZMQ bridge for physical hardware rollouts.
- **Broader multi-step task vocabulary:** Generalizing the `Plan` / `Now` subgoal schema beyond color-ordered cube stacking to more varied shelf rearrangement and pick-and-place tasks.

---

## License

Released under the [MIT License](LICENSE).
