from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

BASE = "Qwen/Qwen3.5-0.8B"
CAMS = ["right_cam", "wrist_cam"]
CHUNK = 8
HIST = 4
SIZE = 192
SYSTEM = ("You are a robot manipulation policy. Given observation images (older, then current) from a "
          "side camera and a wrist camera and a task instruction, write the plan and the current subgoal, "
          "then act.")
LORA_TARGETS = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj|in_proj_qkv|in_proj_z|out_proj)"


def messages(images: list, instruction: str) -> list[dict]:
    labels = ["side camera, 0.4 s ago", "wrist camera, 0.4 s ago", "side camera, now", "wrist camera, now"]
    content = []
    for lab, im in zip(labels, images):
        content += [{"type": "text", "text": f"[{lab}]"}, {"type": "image", "image": im}]
    content.append({"type": "text", "text": f"\nInstruction: {instruction}"})
    return [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]}, {"role": "user", "content": content}]


def reasoning(plan: str, think: str) -> str:
    return f"Plan: {plan}\nNow: {think}\nAct:"


def make_processor(path: str = BASE):
    from transformers import AutoProcessor

    p = AutoProcessor.from_pretrained(path)
    px = SIZE * SIZE
    p.image_processor.size = {"shortest_edge": px, "longest_edge": px}
    return p


class Heads(nn.Module):
    kind = "reg"

    def __init__(self, hidden: int, state_dim: int = 8, action_dim: int = 8, chunk: int = CHUNK):
        super().__init__()
        self.chunk, self.action_dim = chunk, action_dim
        self.proprio = nn.Sequential(nn.Linear(state_dim, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.action = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden // 2), nn.ReLU(),
            nn.Linear(hidden // 2, hidden // 4), nn.ReLU(), nn.Linear(hidden // 4, chunk * action_dim))

    def forward(self, h: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        f = torch.cat([h, self.proprio(state.to(h.dtype))], -1)
        return self.action(f).view(-1, self.chunk, self.action_dim)

    def loss(self, h, state, actions):
        return nn.functional.l1_loss(self(h, state).float(), actions)

    def sample(self, h, state):
        return self(h, state)


def _time_emb(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    f = torch.exp(-math.log(10_000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    a = t.float()[:, None] * 1000.0 * f[None]
    return torch.cat([a.sin(), a.cos()], -1)


class _Block(nn.Module):
    def __init__(self, w: int):
        super().__init__()
        self.norm = nn.LayerNorm(w, elementwise_affine=False)
        self.film = nn.Linear(w, 2 * w)
        self.mlp = nn.Sequential(nn.Linear(w, 2 * w), nn.GELU(), nn.Linear(2 * w, w))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x, c):
        scale, shift = self.film(c).chunk(2, -1)
        return x + self.mlp(self.norm(x) * (1 + scale) + shift)


class FlowHead(nn.Module):
    kind = "flow"

    def __init__(self, hidden: int, state_dim: int = 8, action_dim: int = 8, chunk: int = CHUNK,
                 width: int = 1024, depth: int = 4, n_noise: int = 8, steps: int = 10):
        super().__init__()
        self.chunk, self.action_dim, self.width = chunk, action_dim, width
        self.n_noise, self.steps = n_noise, steps
        self.proprio = nn.Sequential(nn.Linear(state_dim, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.cond = nn.Sequential(nn.Linear(2 * hidden, width), nn.GELU(), nn.Linear(width, width))
        self.time = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, width))
        self.inp = nn.Linear(chunk * action_dim, width)
        self.blocks = nn.ModuleList(_Block(width) for _ in range(depth))
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, chunk * action_dim))

    def _c(self, h, state):
        return self.cond(torch.cat([h.float(), self.proprio(state.float())], -1))

    def velocity(self, x, t, c):
        z = self.inp(x.flatten(1))
        c = c + self.time(_time_emb(t, self.width))
        for b in self.blocks:
            z = b(z, c)
        return self.out(z).view(-1, self.chunk, self.action_dim)

    def loss(self, h, state, actions):
        k = self.n_noise
        c = self._c(h, state).repeat_interleave(k, 0)
        x1 = actions.float().repeat_interleave(k, 0)
        x0 = torch.randn_like(x1)
        t = torch.rand(x1.shape[0], device=x1.device)
        xt = t[:, None, None] * x1 + (1 - t[:, None, None]) * x0
        return nn.functional.mse_loss(self.velocity(xt, t, c), x1 - x0)

    @torch.no_grad()
    def sample(self, h, state):
        c = self._c(h, state)
        x = torch.randn(c.shape[0], self.chunk, self.action_dim, device=c.device)
        dt = 1.0 / self.steps
        for i in range(self.steps):
            t = torch.full((c.shape[0],), i * dt, device=c.device)
            x = x + dt * self.velocity(x, t, c)
        return x


HEADS = {"reg": Heads, "flow": FlowHead}


class CoTinyPolicy(nn.Module):
    def __init__(self, base: str = BASE, lora_r: int = 32, grad_ckpt: bool = True, dtype=torch.float32,
                 head: str = "flow", init_lora: str | None = None):

        super().__init__()
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import AutoModelForImageTextToText

        vlm = AutoModelForImageTextToText.from_pretrained(base, dtype=dtype)
        for q in vlm.parameters():
            q.requires_grad = False
        if grad_ckpt:
            vlm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            vlm.enable_input_require_grads()
        if init_lora:
            self.vlm = PeftModel.from_pretrained(vlm, Path(init_lora) / "lora", is_trainable=True)
        else:
            self.vlm = get_peft_model(vlm, LoraConfig(r=lora_r, lora_alpha=2 * lora_r, lora_dropout=0.0,
                                                      target_modules=LORA_TARGETS))
        hidden = vlm.config.text_config.hidden_size
        self.heads = HEADS[head](hidden)

    def lm_head(self):
        return self.vlm.get_base_model().lm_head

    def features(self, batch: dict, vlm_grad: bool = True):
        vlm_in = {k: batch[k] for k in ("input_ids", "attention_mask", "pixel_values", "image_grid_thw", "mm_token_type_ids")
                  if k in batch}
        with torch.set_grad_enabled(vlm_grad and torch.is_grad_enabled()):
            out = self.vlm(**vlm_in, output_hidden_states=True, return_dict=True, logits_to_keep=1)
        hs = out.hidden_states[-1]
        b = torch.arange(hs.shape[0], device=hs.device)
        return hs, hs[b, batch["act_pos"]]

    def forward(self, batch: dict, lm_weight: float = 0.1, vlm_grad: bool = True) -> dict:
        hs, h = self.features(batch, vlm_grad)
        if "actions" not in batch:
            return {"pred": self.heads.sample(h, batch["state"])}
        res = {"action_loss": self.heads.loss(h if vlm_grad else h.detach(), batch["state"], batch["actions"])}
        lab = batch["labels"][:, 1:]
        sup = lab != -100
        with torch.set_grad_enabled(vlm_grad and torch.is_grad_enabled()):
            logits = self.lm_head()(hs[:, :-1][sup])
            res["lm_loss"] = nn.functional.cross_entropy(logits.float(), lab[sup])
        res["loss"] = res["action_loss"] + (lm_weight * res["lm_loss"] if vlm_grad else 0.0)
        return res

    def save(self, d: Path, stats: dict, extra: dict | None = None):
        d.mkdir(parents=True, exist_ok=True)
        self.vlm.save_pretrained(d / "lora")
        torch.save(self.heads.state_dict(), d / "heads.pt")
        (d / "cotiny_config.json").write_text(json.dumps({"base": BASE, "chunk": CHUNK, "hist": HIST, "size": SIZE,
                                                          "head": self.heads.kind, "stats": stats, **(extra or {})}, indent=1))

    @classmethod
    def load(cls, d: Path, device="cuda", dtype=None):
        from peft import PeftModel
        from transformers import AutoModelForImageTextToText

        if dtype is None:
            dtype = torch.float16 if device == "cuda" else torch.float32
        cfg = json.loads((d / "cotiny_config.json").read_text())
        self = cls.__new__(cls)
        nn.Module.__init__(self)
        vlm = AutoModelForImageTextToText.from_pretrained(cfg["base"], dtype=dtype)
        self.vlm = PeftModel.from_pretrained(vlm, d / "lora").merge_and_unload().to(device=device, dtype=dtype)
        self.heads = HEADS[cfg.get("head", "reg")](vlm.config.text_config.hidden_size)
        self.heads.load_state_dict(torch.load(d / "heads.pt", map_location="cpu", weights_only=True))
        self.heads = self.heads.to(device=device, dtype=torch.float32)
        self.lm_head = lambda: self.vlm.lm_head
        self.cfg = cfg
        return self.eval()


def encode(processor, batch_images: list[list], instructions: list[str], plans: list[str] | None = None,
           thinks: list[str] | None = None, prefix: list[str] | None = None) -> dict:

    tok = processor.tokenizer
    tok.padding_side = "right"
    prompts = [processor.apply_chat_template(messages(im, ins), tokenize=False, add_generation_prompt=True)
               for im, ins in zip(batch_images, instructions)]
    if plans is not None:
        tails = [reasoning(p, t) for p, t in zip(plans, thinks)]
    else:
        tails = prefix or [""] * len(prompts)
    texts = [p + t for p, t in zip(prompts, tails)]
    enc = dict(processor(text=texts, images=batch_images, return_tensors="pt", padding=True))
    n = enc["attention_mask"].sum(1)
    enc["act_pos"] = n - 1
    if plans is not None:
        lab = torch.full_like(enc["input_ids"], -100)
        for i, (p, t) in enumerate(zip(prompts, texts)):
            L = len(tok(t, add_special_tokens=False)["input_ids"]) - len(tok(p, add_special_tokens=False)["input_ids"])
            lab[i, n[i] - L:n[i]] = enc["input_ids"][i, n[i] - L:n[i]]
        enc["labels"] = lab
    return enc


class Normalizer:
    def __init__(self, stats: dict):
        self.sm, self.ss = np.array(stats["state_mean"], np.float32), np.array(stats["state_std"], np.float32)
        self.am, self.as_ = np.array(stats["action_mean"], np.float32), np.array(stats["action_std"], np.float32)
        self.as_[7] = max(self.as_[7], 1e-6)

    def state(self, s):
        return (s - self.sm) / self.ss

    def action(self, a):
        return (a - self.am) / self.as_

    def unaction(self, a):
        return a * self.as_ + self.am


def summarize_latencies(latencies_ms: list[tuple[bool, float, float, float]]) -> dict | None:
    if not latencies_ms:
        return None
    vlm = np.array([x[1] for x in latencies_ms], dtype=np.float64)
    head = np.array([x[2] for x in latencies_ms], dtype=np.float64)
    tot = np.array([x[3] for x in latencies_ms], dtype=np.float64)
    first = np.array([x[3] for x in latencies_ms if x[0]], dtype=np.float64)
    steady = np.array([x[3] for x in latencies_ms if not x[0]], dtype=np.float64)
    return {
        "replans": len(latencies_ms),
        "total_median_ms": round(float(np.median(tot)), 1),
        "total_p95_ms": round(float(np.percentile(tot, 95)), 1),
        "vlm_median_ms": round(float(np.median(vlm)), 1),
        "head_median_ms": round(float(np.median(head)), 1),
        "first_replan_median_ms": round(float(np.median(first)), 1) if len(first) else None,
        "steady_replan_median_ms": round(float(np.median(steady)), 1) if len(steady) else None,
    }


def parse_runner_opts(spec: str) -> dict:
    opts = {}
    for kv in spec.split(","):
        kv = kv.strip()
        if not kv:
            continue
        k, v = kv.split("=", 1)
        if v.lower() in ("true", "false"):
            opts[k] = v.lower() == "true"
        else:
            try:
                opts[k] = int(v)
            except ValueError:
                opts[k] = v
    return opts


class CoTinyRunner:
    def __init__(self, path: str, device: str = "cuda", n_action_steps: int = CHUNK, max_new_tokens: int = 48,
                 snap_grip: bool = True, n_samples: int = 1, agg: str = "medoid", single_pass: bool = True):
        from collections import deque

        if agg not in ("medoid", "median"):
            raise ValueError(f"unknown agg: {agg}")
        self.device, self.n = device, min(n_action_steps, CHUNK)
        self.model = CoTinyPolicy.load(Path(path), device=device)
        self.processor = make_processor()
        self.norm = Normalizer(self.model.cfg["stats"])
        self.max_new = max_new_tokens
        self.snap_grip = snap_grip
        self.n_samples = max(1, n_samples)
        self.agg = agg
        self.single_pass = single_pass
        self.hist = deque(maxlen=HIST + 1)
        self.latencies_ms: list[tuple[bool, float, float, float]] = []
        self.reset()

    def reset(self):
        self.hist.clear()
        self.queue, self.plan, self.last_text = [], None, ""
        self._h, self._since_vlm = None, 0

    def reset_stats(self):
        self.latencies_ms.clear()

    def latency_summary(self) -> dict | None:
        return summarize_latencies(self.latencies_ms)

    def _sync(self):
        if self.device == "cuda":
            torch.cuda.synchronize()

    @staticmethod
    def _prep(img: np.ndarray):
        import io

        from PIL import Image

        im = Image.fromarray(img).resize((SIZE, SIZE), Image.BILINEAR)
        b = io.BytesIO()
        im.save(b, format="JPEG", quality=90)
        return Image.open(io.BytesIO(b.getvalue())).convert("RGB")

    @torch.no_grad()
    def _infer(self, obs: dict, instruction: str) -> np.ndarray:
        import time

        is_first = self.plan is None
        old, cur = self.hist[0], self.hist[-1]
        images = [old[c] for c in CAMS] + [cur[c] for c in CAMS]
        prefix = f"Plan: {self.plan}\nNow:" if self.plan else "Plan:"
        self._sync()
        t0 = time.perf_counter()
        enc = encode(self.processor, [images], [instruction], prefix=[prefix])
        gen_in = {k: v.to(self.device) for k, v in enc.items() if k != "act_pos"}
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.device == "cuda"):
            out = self.model.vlm.generate(
                **gen_in, max_new_tokens=self.max_new, do_sample=False,
                stop_strings=["Act:"], tokenizer=self.processor.tokenizer,
                return_dict_in_generate=True, use_cache=True,
            )
        ids = out.sequences
        gen = self.processor.tokenizer.decode(ids[0, gen_in["input_ids"].shape[1]:], skip_special_tokens=True)
        raw_text = prefix + gen
        exact_stop = raw_text.endswith("Act:")
        if "Act:" in raw_text:
            text = raw_text[: raw_text.index("Act:") + len("Act:")]
        else:
            text = raw_text.rstrip() + "\nAct:"
        if self.plan is None and "\nNow:" in text:
            self.plan = text[len("Plan:"): text.index("\nNow:")].strip()
        self.last_text = text

        if self.single_pass and exact_stop and out.past_key_values is not None:
            mask = torch.ones((1, ids.shape[1]), dtype=torch.long, device=self.device)
            cache_pos = torch.tensor([ids.shape[1] - 1], dtype=torch.long, device=self.device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=self.device == "cuda"):
                step_in = self.model.vlm.prepare_inputs_for_generation(
                    ids, past_key_values=out.past_key_values, attention_mask=mask,
                    cache_position=cache_pos, use_cache=True,
                )
                f1 = self.model.vlm(**step_in, output_hidden_states=True)
                self._h = f1.hidden_states[-1][:, -1, :]
        else:
            enc2 = encode(self.processor, [images], [instruction], prefix=[text])
            batch = {k: v.to(self.device) for k, v in enc2.items()}
            with torch.autocast("cuda", dtype=torch.float16, enabled=self.device == "cuda"):
                _, self._h = self.model.features(batch, vlm_grad=False)

        self._sync()
        t1 = time.perf_counter()
        chunk = self._head(obs)
        self._sync()
        t2 = time.perf_counter()
        self.latencies_ms.append((is_first, (t1 - t0) * 1000.0, (t2 - t1) * 1000.0, (t2 - t0) * 1000.0))
        return chunk

    @torch.no_grad()
    def _head(self, obs: dict) -> np.ndarray:
        k = self.n_samples
        state = torch.tensor(self.norm.state(obs["state"])[None], device=self.device).repeat(k, 1)
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.device == "cuda"):
            pred = self.model.heads.sample(self._h.repeat(k, 1), state).float().cpu().numpy()
        a = self.norm.unaction(pred)
        if self.snap_grip:
            a[..., 7] = (a[..., 7] > 0.5).astype(a.dtype)
        if k == 1:
            return a[0]
        if self.agg == "medoid":
            d = np.linalg.norm(a[:, None, :, :7] - a[None, :, :, :7], axis=(-2, -1)).sum(axis=1)
            return a[int(np.argmin(d))]
        out = np.median(a, axis=0)
        out[:, 7] = (a[..., 7].mean(0) > 0.5).astype(a.dtype) if self.snap_grip else a[..., 7].mean(0)
        return out

    def act(self, obs: dict, instruction: str) -> np.ndarray:
        self.hist.append({c: self._prep(obs["images"][c]) for c in CAMS})
        if self._h is not None and self._since_vlm >= self.n:
            self.queue = []
        if not self.queue:
            self.queue = list(self._infer(obs, instruction)[: self.n])
            self._since_vlm = 0
        a = self.queue.pop(0).astype(np.float32)
        self._since_vlm += 1
        return a
