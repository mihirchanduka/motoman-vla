from __future__ import annotations

import argparse
import subprocess
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from motoman_vla import config as C
from motoman_vla.env import MotomanShelfEnv
from motoman_vla.state_expert import StackStateExpert

W, H, FPS = 1280, 720, 30
INSET = 240


def font(size):
    import glob

    for p in glob.glob("/run/current-system/sw/share/X11/fonts/DejaVuSans.ttf") + glob.glob("/nix/store/*dejavu-fonts*/share/fonts/truetype/DejaVuSans.ttf") + ["/usr/share/fonts/TTF/DejaVuSans.ttf", "/usr/share/fonts/TTF/DejaVuSans.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    try:
        return ImageFont.load_default(size)
    except TypeError:
        return ImageFont.load_default()


F_BIG, F_SMALL = font(26), font(20)


def eval_episodes(env, n, seed0=50_000_000, orders_per=2, kind="stack3"):
    rng, seed, out = np.random.default_rng(seed0), seed0, []
    while len(out) < n:
        env.reset(seed=seed, task_kind=kind)
        pl = StackStateExpert(env, rng=np.random.default_rng(0)).make_plan()
        if pl is None or not pl.complete:
            seed += 1
            continue
        orders = []
        while len(orders) < orders_per:
            o = [int(c) for c in rng.permutation(C.N_CUBES)[:int(kind[-1])]]
            if o not in orders:
                orders.append(o)
        out += [(seed, o) for o in orders]
        seed += 1
    return out[:n]


def compose(view, insets, lines, badge):
    im = Image.fromarray(view)
    x = W - INSET - 12
    for k, ins in enumerate(insets):
        y = 12 + k * (INSET + 10)
        im.paste(Image.fromarray(ins).resize((INSET, INSET)), (x, y))
    d = ImageDraw.Draw(im, "RGBA")
    for k, label in enumerate(["side cam", "wrist cam"]):
        d.text((x + 6, 14 + k * (INSET + 10)), label, font=F_SMALL, fill=(255, 255, 255, 230))
    h = 18 + 30 * len(lines)
    d.rectangle([0, H - h, W, H], fill=(0, 0, 0, 165))
    for k, (txt, big) in enumerate(lines):
        d.text((16, H - h + 8 + 30 * k), txt, font=F_BIG if big else F_SMALL, fill=(255, 255, 255, 255))
    if badge:
        txt, col = badge
        bw = d.textlength(txt, font=F_BIG) + 28
        d.rounded_rectangle([12, 12, 12 + bw, 56], 10, fill=col)
        d.text((26, 18), txt, font=F_BIG, fill=(255, 255, 255, 255))
    return np.asarray(im)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True, help="CoTinyVLA checkpoint directory")
    ap.add_argument("-n", type=int, default=4, help="record the first n eval episodes")
    ap.add_argument("--episodes", default="", help="instead of -n: 1-based eval episode numbers, e.g. 8,9,16,20")
    ap.add_argument("--retries", type=int, default=1,
                    help="attempts per episode; keep the first one that builds the tower (the policy samples, so "
                         "replaying a layout does not replay the outcome). If none succeeds, keep the best.")
    ap.add_argument("--want", choices=["success", "fail"], default="success",
                    help="with --retries: stop at the first success (default) or the first failure (keeps the worst)")
    ap.add_argument("--seconds", type=float, default=45.0)
    ap.add_argument("--camera", default="overview")
    ap.add_argument("--out", default="outputs/videos")
    ap.add_argument("--name", default="")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n-action-steps", type=int, default=8, help="chunk steps executed per re-plan (4 = best so far)")
    ap.add_argument("--runner-opts", default="", help="CoTinyRunner options, e.g. n_samples=5")
    args = ap.parse_args()
    env = MotomanShelfEnv()
    from motoman_vla.cotiny import CoTinyRunner
    path = args.policy[len("cotiny:"):] if args.policy.startswith("cotiny:") else args.policy
    opts = {k: int(v) for k, v in (kv.split("=") for kv in args.runner_opts.split(",") if kv)}
    runner = CoTinyRunner(path, device=args.device, n_action_steps=args.n_action_steps, **opts)
    name = args.name or Path(path).parent.name
    out = Path(args.out) / name
    out.mkdir(parents=True, exist_ok=True)
    big = mujoco.Renderer(env.m, H, W)
    every = max(1, env.n_substeps * C.FPS // FPS)
    if args.episodes:
        nums = [int(x) for x in args.episodes.split(",")]
        eps = eval_episodes(env, max(nums))
        todo = [(k, *eps[k - 1]) for k in nums]
    else:
        todo = [(k + 1, *e) for k, e in enumerate(eval_episodes(env, args.n))]

    def writer(p):
        return imageio.get_writer(p, fps=FPS, codec="libx264", quality=7, pixelformat="yuv420p", macro_block_size=8)

    def attempt(seed, order, p):
        obs, info = env.reset(seed=seed, task_kind="stack3", target=order)
        runner.reset()
        w, sub, last = writer(p), [0], [None]
        st = {"lines": [], "badge": None, "insets": [obs["images"][c] for c in C.POLICY_CAMERAS]}

        def capture(env_):
            sub[0] += 1
            if sub[0] % every == 0:
                big.update_scene(env_.d, camera=args.camera)
                last[0] = compose(big.render(), st["insets"], st["lines"], st["badge"])
                w.append_data(last[0])

        env.substep_callback = capture
        stage, lifted, ok, tail = 0, None, False, None
        for k in range(int(args.seconds * C.FPS)):
            a = runner.act(obs, info["instruction"])
            text = getattr(runner, "last_text", "").replace("\nAct:", "").strip()
            st["lines"] = [(info["instruction"], True)] + [(ln, False) for ln in text.splitlines() if ln.strip()]
            st["lines"].append((f"t = {k / C.FPS:4.1f} s    cubes placed: {stage}/{len(order) - 1}"
                                + (f"    first lift: {info['task'].cube_colors[lifted]} cube" if lifted is not None else ""), False))
            obs, si = env.step(a)
            st["insets"] = [obs["images"][c] for c in C.POLICY_CAMERAS]
            stage = max(stage, env.stack_stage())
            if lifted is None:
                for i in range(C.N_CUBES):
                    if env.cube_grasped(i) and env.cube_pos(i)[2] > C.SHELF_FLOOR_Z + C.CUBE_HALF + 0.03:
                        lifted = i
            if si["success"] and tail is None:
                ok, tail = True, k
            if ok:
                st["badge"] = ("TOWER BUILT", (30, 130, 60, 230))
            elif stage >= 1:
                st["badge"] = (f"placed {stage} cube{'s' if stage > 1 else ''}", (30, 90, 170, 220))
            elif lifted is not None:
                st["badge"] = ("lifted the right cube" if lifted == order[1] else "lifted the WRONG cube",
                               (30, 130, 60, 220) if lifted == order[1] else (170, 40, 40, 220))
            if tail is not None and k - tail > 2 * C.FPS:
                break
        env.substep_callback = None
        if last[0] is not None:
            for _ in range(int(1.5 * FPS)):
                w.append_data(last[0])
        w.close()
        return ok, stage, lifted, info["instruction"]

    kept = []
    for num, seed, order in todo:
        best = None
        for t in range(args.retries):
            tmp = out / f".try_ep{num}_{t}.mp4"
            ok, stage, lifted, instr = attempt(seed, order, tmp)
            print(f"  ep{num} attempt {t + 1}: success={ok} stage={stage} lifted={lifted}", flush=True)
            better = (ok, stage) > best[0] if best is not None and args.want == "success" else \
                (ok, stage) < best[0] if best is not None else True
            if better:
                if best is not None:
                    best[1].unlink(missing_ok=True)
                best = ((ok, stage), tmp)
            else:
                tmp.unlink(missing_ok=True)
            if ok == (args.want == "success"):
                break
        (ok, stage), tmp = best
        p = out / f"ep{num}_seed{seed}{'_tower' if ok else ''}.mp4"
        tmp.rename(p)
        kept.append(p)
        print(f"[ep{num}] {instr!r}: success={ok} stage={stage} -> {p}", flush=True)

    import imageio_ffmpeg
    lst = out / ".concat.txt"
    lst.write_text("".join(f"file '{p.resolve()}'\n" for p in kept))
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst),
                    "-c", "copy", "-movflags", "+faststart", str(out / "all.mp4")], check=True)
    lst.unlink()
    print(f"all episodes -> {out / 'all.mp4'}")


if __name__ == "__main__":
    main()
