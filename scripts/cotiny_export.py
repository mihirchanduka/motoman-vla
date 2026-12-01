from __future__ import annotations

import argparse
import io
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image

CAMS = ["right_cam", "wrist_cam"]
INSTR = re.compile(r"stack the (\w+) cube on the (\w+) cube(?:, then the (\w+) cube on the \w+ cube)?")
MIN_HOLD = 15


def colors_of(instr: str) -> list[str]:
    m = INSTR.fullmatch(instr.strip())
    if not m:
        raise ValueError(instr)
    c1, c0, c2 = m.groups()
    return [c0, c1] + ([c2] if c2 else [])


def plan_text(c: list[str]) -> str:
    return " ".join(f"{i + 1}. {c[i + 1]} onto {c[i]}." for i in range(len(c) - 1))


def think_labels(grip_cmd: np.ndarray, c: list[str], stage0: int, holding_wrong: str | None = None) -> list[str]:
    closed = grip_cmd > 0.5
    n_f = len(closed)
    span_len = np.zeros(n_f, int)
    span_released = np.zeros(n_f, bool)
    i = 0
    while i < n_f:
        if closed[i]:
            j = i
            while j < n_f and closed[j]:
                j += 1
            span_len[i:j], span_released[i:j] = j - i, j < n_f
            i = j
        else:
            i += 1
    n, s, closed_for, out = len(c), stage0, 0, []
    wrong = holding_wrong if holding_wrong and closed[0] else None
    for f, g in enumerate(closed):
        if g:
            closed_for += 1
        elif closed_for:
            if closed_for >= MIN_HOLD and not wrong:
                s = min(s + 1, n - 1)
            closed_for, wrong = 0, None
        if wrong:
            out.append(f"put down the {wrong} cube")
        elif s >= n - 1:
            out.append("done")
        elif g and span_len[f] < MIN_HOLD and span_released[f]:
            out.append(f"missed the {c[s + 1]} cube, reopen")
        elif g:
            out.append(f"carry the {c[s + 1]} cube onto the {c[s]} cube")
        else:
            out.append(f"reach the {c[s + 1]} cube")
    return out


def decode(path: Path, size: int) -> list[bytes]:
    import av

    out = []
    with av.open(str(path)) as f:
        for fr in f.decode(video=0):
            im = fr.to_image().resize((size, size), Image.BILINEAR)
            b = io.BytesIO()
            im.save(b, format="JPEG", quality=90)
            out.append(b.getvalue())
    return out


def main():
    import pyarrow.parquet as pq

    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/motoman_stack3_dagger")
    ap.add_argument("--dst", default="data/cotiny_stack3")
    ap.add_argument("--size", type=int, default=192)
    ap.add_argument("--rollouts", default="outputs/dagger_stack3")
    args = ap.parse_args()
    src, dst = Path(args.src), Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)
    info = json.loads((src / "meta" / "info.json").read_text())
    meta = {json.loads(l)["episode_index"]: json.loads(l) for l in (src / "meta" / "stack_episodes.jsonl").read_text().splitlines()}
    stage_at = {}
    for f in sorted(Path(args.rollouts).glob("round*_rollouts.json")):
        for e in json.loads(f.read_text())["episodes"]:
            stage_at[(e["seed"], tuple(e["order"]))] = e.get("stage_at_trigger") or 0
    chunks = info["chunks_size"]
    index, all_s, all_a = [], [], []
    for ep in range(info["total_episodes"]):
        out = dst / f"ep_{ep:06d}.npz"
        m = meta.get(ep, {})
        t = pq.read_table(src / "data" / f"chunk-{ep // chunks:03d}" / f"episode_{ep:06d}.parquet").to_pydict()
        state = np.array(t["observation.state"], np.float32)
        action = np.array(t["action"], np.float32)
        instr = m.get("instruction") or json.loads((src / "meta" / "tasks.jsonl").read_text().splitlines()[t["task_index"][0]])["task"]
        c = colors_of(instr)
        stage0 = stage_at.get((m.get("seed"), tuple(m.get("order", []))), 0) if str(m.get("mode", "")).startswith("dagger") else 0
        wrong = None
        if m.get("mode") == "wrong" and m.get("wrong_cube") is not None:
            o = m.get("order", [])
            wrong = c[o.index(m["wrong_cube"])] if m["wrong_cube"] in o else "wrong"
        think = think_labels(action[:, 7], c, stage0, wrong)
        if not out.exists():
            imgs = {cam: decode(src / "videos" / f"chunk-{ep // chunks:03d}" / f"observation.images.{cam}" / f"episode_{ep:06d}.mp4",
                                args.size) for cam in CAMS}
            T = min(len(state), *(len(v) for v in imgs.values()))
            arrs = {}
            for cam, frames in imgs.items():
                frames = frames[:T]
                arrs[f"{cam}_off"] = np.cumsum([0] + [len(b) for b in frames]).astype(np.int64)
                arrs[f"{cam}_jpg"] = np.frombuffer(b"".join(frames), np.uint8)
            np.savez(out, state=state[:T], action=action[:T], **arrs)
        else:
            T = len(np.load(out)["state"])
        index.append({"episode": ep, "file": out.name, "frames": T, "instruction": instr, "colors": c,
                      "plan": plan_text(c), "think": think[:T], "mode": m.get("mode", "?")})
        all_s.append(state)
        all_a.append(action)
        if ep % 25 == 0:
            print(f"{ep}/{info['total_episodes']} {instr!r} think[0]={think[0]!r} T={T}", flush=True)
    S, A = np.concatenate(all_s), np.concatenate(all_a)
    stats = {"state_mean": S.mean(0).tolist(), "state_std": (S.std(0) + 1e-6).tolist(),
             "action_mean": A.mean(0).tolist(), "action_std": (A.std(0) + 1e-6).tolist()}
    (dst / "stats.json").write_text(json.dumps(stats))
    (dst / "index.json").write_text(json.dumps(index))
    print(f"done: {len(index)} episodes, {sum(e['frames'] for e in index)} frames -> {dst}")


if __name__ == "__main__":
    main()
