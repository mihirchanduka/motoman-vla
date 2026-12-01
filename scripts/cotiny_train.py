from __future__ import annotations

import argparse
import io
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from motoman_vla.cotiny import CAMS, CHUNK, HIST, CoTinyPolicy, Normalizer, encode, make_processor


class Data(torch.utils.data.Dataset):
    def __init__(self, root: Path, norm: Normalizer, dagger_weight: float = 3.0):
        self.root, self.norm = root, norm
        self.eps = json.loads((root / "index.json").read_text())
        self.items = [(i, t) for i, e in enumerate(self.eps) for t in range(e["frames"])]
        w = [dagger_weight if self.eps[i]["mode"].startswith("dagger") else 1.0 for i, _ in self.items]
        self.weights = torch.tensor(w, dtype=torch.double)
        self._cache: dict = {}

    def __len__(self):
        return len(self.items)

    def _ep(self, i):
        if i not in self._cache:
            if len(self._cache) > 64:
                self._cache.pop(next(iter(self._cache)))
            z = np.load(self.root / self.eps[i]["file"])
            self._cache[i] = {k: z[k] for k in z.files}
        return self._cache[i]

    @staticmethod
    def _img(z, cam, t):
        off = z[f"{cam}_off"]
        return Image.open(io.BytesIO(z[f"{cam}_jpg"][off[t]:off[t + 1]].tobytes())).convert("RGB")

    def __getitem__(self, k):
        i, t = self.items[k]
        e, z = self.eps[i], self._ep(i)
        T = e["frames"]
        tp = max(0, t - HIST)
        images = [self._img(z, c, tp) for c in CAMS] + [self._img(z, c, t) for c in CAMS]
        idx = np.minimum(np.arange(t, t + CHUNK), T - 1)
        return {"images": images, "instruction": e["instruction"], "plan": e["plan"], "think": e["think"][t],
                "state": self.norm.state(z["state"][t]), "actions": self.norm.action(z["action"][idx])}


def collate(processor):
    def f(samples):
        enc = encode(processor, [s["images"] for s in samples], [s["instruction"] for s in samples],
                     [s["plan"] for s in samples], [s["think"] for s in samples])
        enc["state"] = torch.tensor(np.stack([s["state"] for s in samples]))
        enc["actions"] = torch.tensor(np.stack([s["actions"] for s in samples]))
        return enc
    return f


def lr_at(step, total, warmup, peak):
    if step < warmup:
        return peak * (step + 1) / warmup
    return peak * 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total - warmup))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/cotiny_stack3")
    ap.add_argument("--out", default="outputs/train/cotiny_stack3")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4, help="LoRA lr; heads get --head-lr-mult x")
    ap.add_argument("--head-lr-mult", type=float, default=5.0)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lm-weight", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--save-every", type=int, default=1500)
    ap.add_argument("--dagger-weight", type=float, default=3.0)
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--head", default="flow", choices=["flow", "reg"])
    ap.add_argument("--init-lora", default=None, help="continue the LoRA (reasoning/grounding) from this checkpoint dir")
    ap.add_argument("--init-head", default=None, help="also continue the action head (heads.pt) from this checkpoint dir")
    ap.add_argument("--head-only-steps", type=int, default=0,
                    help="first N steps train only the (new) action head on frozen VLM features (no VLM backward)")
    args = ap.parse_args()
    torch.manual_seed(0)
    random.seed(0)
    dev = "cuda"
    root = Path(args.data)
    stats = json.loads((root / "stats.json").read_text())
    norm = Normalizer(stats)
    processor = make_processor()
    ds = Data(root, norm, args.dagger_weight)
    model = CoTinyPolicy(lora_r=args.lora_r, head=args.head, init_lora=args.init_lora).to(dev)
    if args.init_head:
        model.heads.load_state_dict(torch.load(Path(args.init_head) / "heads.pt", map_location=dev, weights_only=True))
    model.vlm.print_trainable_parameters()
    lora = [q for q in model.vlm.parameters() if q.requires_grad]
    heads = list(model.heads.parameters())
    opt = torch.optim.AdamW([{"params": lora, "lr": args.lr}, {"params": heads, "lr": args.lr * args.head_lr_mult}],
                            weight_decay=0.0)
    peaks = [args.lr, args.lr * args.head_lr_mult]
    scaler = torch.amp.GradScaler("cuda")
    model.train()

    def step_once(batch, vlm_grad=True):
        batch = {k: v.to(dev) if hasattr(v, "to") else v for k, v in batch.items()}
        with torch.autocast("cuda", dtype=torch.float16):
            res = model(batch, args.lm_weight, vlm_grad=vlm_grad)
        scaler.scale(res["loss"] / args.accum).backward()
        return res

    if args.probe:
        for b in (2, 4, 8):
            dl = torch.utils.data.DataLoader(ds, batch_size=b, shuffle=True, num_workers=2, collate_fn=collate(processor))
            it = iter(dl)
            torch.cuda.reset_peak_memory_stats()
            try:
                t0 = None
                for k in range(4):
                    batch = next(it)
                    if k == 1:
                        torch.cuda.synchronize()
                        t0 = time.time()
                    res = step_once(batch)
                    scaler.unscale_(opt)
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                print(f"PROBE batch {b}: peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB, "
                      f"{(time.time() - t0) / 3:.2f} s/step, seq {batch['input_ids'].shape[1]}, "
                      f"loss {res['action_loss'].item():.3f}/{res['lm_loss'].item():.3f}", flush=True)
            except torch.OutOfMemoryError:
                print(f"PROBE batch {b}: OOM", flush=True)
                break
            finally:
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
        return

    sampler = torch.utils.data.WeightedRandomSampler(ds.weights, num_samples=args.steps * args.batch * args.accum,
                                                     replacement=True)
    dl = torch.utils.data.DataLoader(ds, batch_size=args.batch, sampler=sampler, num_workers=args.workers,
                                     collate_fn=collate(processor), persistent_workers=True, prefetch_factor=4)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "train_log.jsonl", "a")
    it, t0, acc = iter(dl), time.time(), {"action_loss": 0.0, "lm_loss": 0.0, "n": 0}
    print(f"training {args.steps} steps x batch {args.batch} x accum {args.accum} on {len(ds)} frames "
          f"({sum(e['mode'].startswith('dagger') for e in ds.eps)} DAgger episodes x{args.dagger_weight})", flush=True)
    for step in range(args.steps):
        for g, pk in zip(opt.param_groups, peaks):
            g["lr"] = lr_at(step, args.steps, args.warmup, pk)
        vlm_grad = step >= args.head_only_steps
        if step == args.head_only_steps and step > 0:
            print(f"step {step}: head-only phase done, now training LoRA + head", flush=True)
        for _ in range(args.accum):
            res = step_once(next(it), vlm_grad)
            acc["action_loss"] += res["action_loss"].item()
            acc["lm_loss"] += res["lm_loss"].item()
            acc["n"] += 1
        scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(lora + heads, 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        if (step + 1) % 25 == 0:
            r = {"step": step + 1, "action_l1": acc["action_loss"] / acc["n"], "lm": acc["lm_loss"] / acc["n"],
                 "grad_norm": float(gn), "lr": opt.param_groups[0]["lr"], "s_per_step": (time.time() - t0) / (step + 1),
                 "mem_gib": torch.cuda.max_memory_allocated() / 2**30}
            log.write(json.dumps(r) + "\n")
            log.flush()
            print(" ".join(f"{k}:{v:.4g}" if isinstance(v, float) else f"{k}:{v}" for k, v in r.items()), flush=True)
            acc = {"action_loss": 0.0, "lm_loss": 0.0, "n": 0}
        if (step + 1) % args.save_every == 0 or step + 1 == args.steps:
            model.save(out / f"step_{step + 1:06d}", stats, {"steps": step + 1, "args": vars(args)})
            (out / "last").unlink(missing_ok=True)
            (out / "last").symlink_to(f"step_{step + 1:06d}")
    print("done", flush=True)


if __name__ == "__main__":
    main()
