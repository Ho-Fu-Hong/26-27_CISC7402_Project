"""End-to-end smoke test with tiny budgets: data split, judge classifier, DDPM, signals, cloning, metrics.

The numbers it produces only show that the pipeline runs and how long each part takes.
They are not experimental results (the models are deliberately undertrained).

Run from the project root in PowerShell:
    . .\\env.ps1
    python -m scripts.smoke_test
"""
import argparse

import numpy as np
import torch

from src.config import RESULTS_DIR, DiffusionConfig, SignalConfig
from src.data import make_split
from src.metrics import auc_pooled, auc_within, removal_retention, spearman_within
from src.train import train_classifier, train_ddpm
from src.utils import Timer, device, gpu_lock, run_info, seed_everything, write_json

OUT = RESULTS_DIR / "smoke"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--classifier-steps", type=int, default=200)
    ap.add_argument("--ddpm-steps", type=int, default=300)
    ap.add_argument("--classes", type=int, nargs="+", default=[0, 7])
    ap.add_argument("--seeds-per-class", type=int, default=4)
    ap.add_argument("--clones", type=int, default=2)
    ap.add_argument("--tau", type=float, default=0.9)
    args = ap.parse_args()

    seed_everything(args.seed)
    dev = device()
    summary = run_info({"args": vars(args), "device": str(dev)})

    with gpu_lock("smoke_test"):
        with Timer() as tm:
            split = make_split()
        summary["split"] = {"train": len(split["train"]), "val": len(split["val"]), "seconds": tm.seconds}

        judge, cls_metrics = train_classifier("lenet5", dev, epochs=1, max_steps=args.classifier_steps, seed=args.seed)
        summary["classifier"] = cls_metrics

        dcfg, scfg = DiffusionConfig(), SignalConfig()
        model, diffusion, ddpm_metrics = train_ddpm(dcfg, dev, steps=args.ddpm_steps, seed=args.seed, log_every=50)
        ddpm_metrics["seconds_per_step"] = ddpm_metrics["train_seconds"] / args.ddpm_steps
        summary["ddpm"] = ddpm_metrics

        y = torch.tensor([c for c in args.classes for _ in range(args.seeds_per_class)], device=dev)
        gen = torch.Generator(device=dev).manual_seed(args.seed + 1)
        pgen = torch.Generator(device=dev).manual_seed(args.seed + 2)
        with Timer() as tm:
            out = diffusion.sample(model, y, gen, guidance=0.0, sig=scfg, judge=judge, keep_xt=True,
                                   perturb_generator=pgen)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        summary["sampling"] = {"batch": int(y.numel()), "seconds": tm.seconds,
                               "checkpoints": int(len(out["step"])),
                               "shapes": {k: list(v.shape) for k, v in out.items() if hasattr(v, "shape")}}

        # Final labels from the judge: bad = wrong class or low confidence.
        with torch.no_grad():
            probs = judge(out["x0"]).softmax(dim=1)
        p_c = probs.gather(1, y[:, None]).squeeze(1).cpu().numpy()
        bad = (probs.argmax(dim=1) != y).cpu().numpy() | (p_c < args.tau)
        labels = y.cpu().numpy()
        summary["labels"] = {"bad_count": int(bad.sum()), "total": int(bad.size), "tau": args.tau}

        # Cloning ceiling at the middle checkpoint: continue copies from the same x_t with fresh noise.
        mid = len(out["step"]) // 2
        t_mid = int(out["step"][mid])
        x_t = out["x_t"][mid].float()
        clone_bad = []
        cgen = torch.Generator(device=dev).manual_seed(args.seed + 3)
        with Timer() as tm:
            for _ in range(args.clones):
                # x_t was recorded before the update at step t_mid, so the continuation redoes that step.
                cont = diffusion.sample(model, y, cgen, x_start=x_t, t_start=t_mid)
                with torch.no_grad():
                    cp = judge(cont["x0"]).softmax(dim=1)
                cpc = cp.gather(1, y[:, None]).squeeze(1)
                clone_bad.append(((cp.argmax(dim=1) != y) | (cpc < args.tau)).float().cpu().numpy())
        p_bad_ceiling = np.mean(clone_bad, axis=0)
        summary["cloning"] = {"t": t_mid, "clones": args.clones, "seconds": tm.seconds}

        # Metrics per checkpoint; with untrained models many values are NaN, which is expected here.
        per_step = []
        for i, t in enumerate(out["step"]):
            row = {"t": int(t)}
            for name in ("hal", "cond", "pert"):
                s = out[name][i].float().cpu().numpy()
                if name == "cond":
                    s = -s  # weaker conditioning is read as more likely bad
                row[f"auc_pooled_{name}"] = auc_pooled(np.nan_to_num(s), bad)
                row[f"auc_within_{name}"] = auc_within(np.nan_to_num(s), bad, labels)[0]
                row[f"spearman_within_{name}"] = spearman_within(np.nan_to_num(s), -p_c, labels)[0]
            jx = -out["judge_x0"][i].cpu().numpy()
            row["auc_pooled_judge_x0hat"] = auc_pooled(jx, bad)
            per_step.append(row)
        summary["per_step"] = per_step
        summary["ceiling_auc_pooled_at_t"] = auc_pooled(p_bad_ceiling, bad)
        summary["removal_retention_hal_last"] = removal_retention(
            np.nan_to_num(out["hal"][-1].float().cpu().numpy()), bad,
            float(np.nanmedian(out["hal"][-1].float().cpu().numpy())))

        OUT.mkdir(parents=True, exist_ok=True)
        save_grid(out["x0"].cpu(), labels, bad, OUT / "samples.png")
    write_json(OUT / "summary.json", summary)
    print(f"smoke test finished; summary at {OUT / 'summary.json'}")
    print(f"classifier val_acc={cls_metrics['val_acc']:.4f}  ddpm s/step={ddpm_metrics['seconds_per_step']:.4f}  "
          f"sampling {summary['sampling']['seconds']:.1f}s for {y.numel()} samples  bad={int(bad.sum())}/{bad.size}")


def save_grid(x, labels, bad, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = x.shape[0]
    fig, axes = plt.subplots(1, n, figsize=(1.4 * n, 1.8))
    for i, ax in enumerate(np.atleast_1d(axes)):
        ax.imshow(((x[i, 0] + 1) / 2).numpy(), cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"c={labels[i]}{' bad' if bad[i] else ''}", fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
