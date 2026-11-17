from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

CLDICE_ALPHA = 0.5
AUX_WEIGHT = 0.3
MODULE_WEIGHT_DECAY = 0.01
MODULE_CLIP = 1.0
SAM3_CLIP = 0.1


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="End-to-end training of AmoStem")
    p.add_argument("--data", nargs="+", required=True, help="folders of images and annotation files")
    p.add_argument("--out", default="runs/amostem")
    p.add_argument("--sam3-checkpoint", default=None,
                   help="local SAM3 checkpoint, downloaded from Hugging Face when omitted")
    p.add_argument("--freeze-sam3", action="store_true",
                   help="keep SAM3 frozen and train only the AmoStem modules")
    p.add_argument("--iters", type=int, default=7000)
    p.add_argument("--schedule-iters", type=int, default=0,
                   help="length of the learning rate schedule, --iters when 0")
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lr-end", type=float, default=5e-5)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--save-every", type=int, default=2000)
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


def _save(path: Path, payload: dict) -> None:
    import torch

    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def main() -> None:
    args = parse_args()
    import cv2
    import torch
    from fvcore.common.param_scheduler import LinearParamScheduler

    from amostem.data import amodal_items, categories, decode_rle, load_records
    from amostem.losses import seg_loss
    from amostem.model import AmoStem
    from amostem.sam3_setup import (build_visible_loss, download_sam3, install_training_fixes,
                                    sam3_param_groups)
    from amostem.visible import visible_step

    schedule_iters = args.schedule_iters or args.iters
    if schedule_iters < args.iters:
        raise ValueError("--schedule-iters must not be smaller than --iters")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "checkpoint.pt"

    records = load_records(args.data)
    items = amodal_items(records)
    if not items:
        raise RuntimeError("no instance with an amodal mask")
    cats = categories(records)
    print(f"images {len(records)}  amodal instances {len(items)}  categories {', '.join(cats)}",
          flush=True)

    sam3_ckpt = args.sam3_checkpoint or download_sam3()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    net = AmoStem(sam3_checkpoint=sam3_ckpt, pretrained_hrr=True, device="cuda")
    vis_loss = None
    if not args.freeze_sam3:
        install_training_fixes()
        vis_loss = build_visible_loss()
    net.checkpoint_blocks()

    mod_params = net.module_parameters()
    if args.freeze_sam3:
        net.sam3.requires_grad_(False)
        for q in mod_params:
            q.requires_grad_(True)
        sam3_groups = []
    else:
        sam3_groups = sam3_param_groups(net.sam3)
    sam3_params = [q for g in sam3_groups for q in g["params"]]
    opt = torch.optim.AdamW([{"params": mod_params, "weight_decay": MODULE_WEIGHT_DECAY}] + sam3_groups,
                            lr=args.lr)
    sched = LinearParamScheduler(start_value=args.lr, end_value=args.lr_end)
    sam3_info = "frozen" if args.freeze_sam3 else f"{sum(q.numel() for q in sam3_params) / 1e6:.1f}M"
    print(f"parameters  modules {sum(q.numel() for q in mod_params) / 1e6:.2f}M  SAM3 {sam3_info}",
          flush=True)

    start, cursor = 1, 0
    order = rng.permutation(len(items))
    if args.resume and ckpt_path.exists():
        blob = torch.load(ckpt_path, map_location="cpu", mmap=True, weights_only=False)
        if bool(blob["args"].get("freeze_sam3", False)) != args.freeze_sam3:
            raise ValueError("--freeze-sam3 must match the run being resumed")
        net.load_state_dict(blob["model"], strict=True)
        opt.load_state_dict(blob["optimizer"])
        start = int(blob["step"]) + 1
        rng.bit_generator.state = blob["sampler"]["rng"]
        order = np.asarray(blob["sampler"]["order"])
        cursor = int(blob["sampler"]["cursor"])
        del blob
        print(f"resumed at step {start}", flush=True)

    run_avg = {"amodal": None, "visible": None}
    bad_loss = bad_vis = bad_grad = 0
    t0 = time.time()
    net.train()
    for step in range(start, args.iters + 1):
        lr = sched(min(step / schedule_iters, 1.0))
        if args.warmup and step <= args.warmup:
            lr = lr * step / args.warmup
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * lr / args.lr if "base_lr" in g else lr

        opt.zero_grad(set_to_none=True)
        tot = {"amodal": 0.0, "visible": 0.0}
        for _ in range(args.batch):
            if cursor >= len(order):
                order = rng.permutation(len(items))
                cursor = 0
            ri, oi = items[int(order[cursor])]
            cursor += 1
            rec = records[ri]
            img = cv2.imread(str(rec.image))
            if img is None:
                continue
            inst = rec.instances[oi]
            prompt = inst["category"]
            ga, gv = decode_rle(inst["amodal"]), decode_rle(inst["visible"])
            if not gv.any():
                continue
            if rec.complete and vis_loss is not None:
                visibles = [decode_rle(o["visible"]) for o in rec.instances if o["category"] == prompt]
                v, finite = visible_step(net, vis_loss, img, visibles, prompt, 1.0 / args.batch)
                if finite:
                    tot["visible"] += v
                    bad_vis = 0
                else:
                    print(f"non-finite visible loss at step {step}: {rec.image}", flush=True)
                    bad_vis += 1
                    if bad_vis >= 20:
                        raise RuntimeError("20 consecutive non-finite visible losses")
            out = net(img, gv, prompt)
            target = torch.from_numpy(ga)[None, None].cuda().float()
            loss = seg_loss(out["logits"], target, cldice_alpha=CLDICE_ALPHA)
            for a in out["aux_logits"]:
                loss = loss + AUX_WEIGHT * seg_loss(a, target)
            tot["amodal"] += float(loss.detach())
            if not bool(torch.isfinite(loss)):
                print(f"non-finite amodal loss at step {step}: {rec.image}", flush=True)
                bad_loss += 1
                if bad_loss >= 20:
                    raise RuntimeError("20 consecutive non-finite amodal losses")
                continue
            bad_loss = 0
            (loss / args.batch).backward()

        gn = torch.nn.utils.clip_grad_norm_(mod_params, MODULE_CLIP)
        if sam3_params:
            gn_s = torch.nn.utils.clip_grad_norm_(sam3_params, SAM3_CLIP)
            if not bool(torch.isfinite(gn_s)):
                gn = gn_s
        if not bool(torch.isfinite(gn)):
            print(f"non-finite gradient at step {step}", flush=True)
            opt.zero_grad(set_to_none=True)
            bad_grad += 1
            if bad_grad >= 30:
                raise RuntimeError("30 consecutive non-finite gradients")
            continue
        bad_grad = 0
        opt.step()

        for k, v in tot.items():
            run_avg[k] = v / args.batch if run_avg[k] is None else 0.98 * run_avg[k] + 0.02 * v / args.batch
        if step % args.log_every == 0:
            msg = f"step {step:6d}  amodal {run_avg['amodal']:.4f}"
            if vis_loss is not None:
                msg += f"  visible {run_avg['visible']:.4f}"
            print(f"{msg}  lr {lr:.2e}  {(time.time() - t0) / 60:.1f} min", flush=True)
        if step % args.save_every == 0 or step == args.iters:
            sampler = {"rng": rng.bit_generator.state, "order": order.tolist(), "cursor": cursor}
            _save(ckpt_path, {"model": net.state_dict(), "optimizer": opt.state_dict(), "step": step,
                              "sampler": sampler, "args": vars(args)})

    _save(out_dir / "amostem.pt", {"model": net.state_dict(), "categories": cats})
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {out_dir / 'amostem.pt'}", flush=True)


if __name__ == "__main__":
    main()
