"""UM-C2-P (corrected): OOM-safe synthetic-loss profiling on the L4 for C3-C6 cost estimates.

Fix for the failed UM-C2-P run (CUDA OOM in the GRU forward at 16 origins x 1,200 stations = 19,200 sequences):
  * all 1,200 stations kept; micro-batches of 1, 2, 4, ... origins, increased only while the measured peak stays
    below MEM_FRACTION of total VRAM; effective batch of 16 origins by gradient accumulation;
  * fp16 autocast + GradScaler (cuDNN GRU), forward-only timing for inference;
  * every configuration and micro-batch is isolated: OOM or other errors are recorded, memory released
    (del, gc, empty_cache), and profiling continues; partial results are saved after each configuration.
Synthetic loss only (sum of squared outputs): no target information is used and no model is evaluated or kept.
Timing uses the cached (training-period) normalisation; values do not affect timing.
"""

import gc
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..contract import spec
from . import folds as F

MICRO = (1, 2, 4, 8, 16, 32)
EFFECTIVE_BATCH = 16
MEM_FRACTION = 0.80
EPOCHS_UPPER, EPOCHS_TYPICAL, OVERHEAD = 15, 8, 1.15
SUBSAMPLE = 0.125            # alternative scenario: 1/8 of training origins drawn per epoch (C3 design decision, not adopted)
# (name, encoder, lookback, n_graphs, n_heads)
CONFIGS = [("gru_L96_G0_heads3", "gru", 96, 0, 3), ("gru_L96_G0_head1", "gru", 96, 0, 1), ("gru_L96_G1_heads3", "gru", 96, 1, 3),
           ("gru_L96_G4_heads3", "gru", 96, 2, 3), ("gru_L192_G0_heads3", "gru", 192, 0, 3), ("patch16_L672_G0_heads3", "patch", 672, 0, 3),
           ("patch16_L672_G4_heads3", "patch", 672, 2, 3)]


def _is_oom(e):
    import torch
    return isinstance(e, getattr(torch.cuda, "OutOfMemoryError", ())) or "out of memory" in str(e).lower()


def _models():
    import torch
    import torch.nn as nn

    class Enc(nn.Module):
        def __init__(s, fin, kind, hid=64, patch=16):
            super().__init__()
            s.kind, s.patch = kind, patch
            s.proj = nn.Linear(fin * patch, hid) if kind == "patch" else None
            s.gru = nn.GRU(hid if kind == "patch" else fin, hid, batch_first=True)

        def forward(s, x):                                             # (B, L, N, F) -> (B, N, hid)
            B, L, N, Fi = x.shape
            z = x.permute(0, 2, 1, 3)
            if s.kind == "patch":
                z = s.proj(z.reshape(B, N, L // s.patch, s.patch * Fi))
                z = z.reshape(B * N, L // s.patch, -1)
            else:
                z = z.reshape(B * N, L, Fi)
            _, h = s.gru(z)
            return h[-1].reshape(B, N, -1)

    class Net(nn.Module):
        def __init__(s, fin, kind, graphs, heads, hid=64):
            super().__init__()
            s.enc = Enc(fin, kind, hid)
            s.g = nn.ModuleList([nn.Linear(hid, hid) for _ in range(graphs)])
            s.heads = nn.ModuleList([nn.Linear(hid, 4 * (3 if k == 2 else 1)) for k in range(heads)])

        def forward(s, x, adjs):
            h = s.enc(x)
            for lin, A in zip(s.g, adjs):
                h = h + torch.relu(lin(torch.einsum("ij,bjh->bih", A, h.to(A.dtype)).to(h.dtype)))
            return [hd(h) for hd in s.heads]
    return Net


def feats(b):
    import torch
    return torch.cat([b["x_flow"], b["x_status"], b["x_age"][..., None], b["m_status_in"][..., None].float()], -1)


def profile(dc, adjs_all, device, log=print, configs=CONFIGS, micro=MICRO, cycles=2, save_cb=None, simulate_oom_above=None):
    """dc: DeviceContract; adjs_all: [geo, od] dense tensors on device. Returns a DataFrame (one row per config x micro-batch)."""
    import torch
    Net = _models()
    dev = torch.device(device)
    cuda = dev.type == "cuda"
    total = torch.cuda.get_device_properties(0).total_memory if cuda else None
    tr = F.FOLDS["F4"]["train"]
    rows = []
    for name, kind, L, ng, nh in configs:
        w = spec.WindowSpec(lookback=L)
        for mb in micro:
            accum = max(1, EFFECTIVE_BATCH // mb)
            rec = dict(config=name, encoder=kind, lookback=L, graphs=ng, heads=nh, micro_batch=mb, accum_steps=accum,
                       effective_batch=mb * accum, amp="fp16+GradScaler" if cuda else "none(cpu)", status="ok")
            net = opt = scaler = None
            try:
                if simulate_oom_above is not None and mb > simulate_oom_above:
                    raise RuntimeError("CUDA out of memory (simulated for testing)")
                torch.manual_seed(0)
                net = Net(9, kind, ng, nh).to(dev)
                opt = torch.optim.Adam(net.parameters(), 1e-3)
                scaler = torch.amp.GradScaler("cuda", enabled=cuda)
                adjs = adjs_all[:ng]
                gen = torch.Generator().manual_seed(0)
                n_micro = accum * (cycles + 1)
                o = torch.randint(tr[0] + 672, tr[1] - 16, (n_micro, mb), generator=gen)
                if cuda:
                    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
                tl = tm = 0.0
                for k in range(n_micro):
                    t0 = time.time()
                    b = dc.batch(o[k], "train", w, splits=F.FOLDS["F4"])
                    x = feats(b); del b
                    if cuda:
                        torch.cuda.synchronize()
                    t1 = time.time()
                    with torch.autocast(dev.type, dtype=torch.float16, enabled=cuda):
                        out = net(x, adjs)
                        loss = sum((y.float() ** 2).mean() for y in out) / accum      # synthetic loss: no targets
                    scaler.scale(loss).backward()
                    if (k + 1) % accum == 0:
                        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
                    del out, loss, x
                    if cuda:
                        torch.cuda.synchronize()
                    if k >= accum:                                     # first cycle = warm-up
                        tl += t1 - t0; tm += time.time() - t1
                n_meas = (n_micro - accum) * mb
                rec.update(load_s_per_origin=tl / n_meas, train_s_per_origin=(tl + tm) / n_meas,
                           params=sum(p.numel() for p in net.parameters()))
                if cuda:
                    rec.update(peak_alloc_gb=torch.cuda.max_memory_allocated() / 2 ** 30, peak_reserved_gb=torch.cuda.max_memory_reserved() / 2 ** 30,
                               total_gb=total / 2 ** 30)
                # forward-only (inference) timing
                net.eval()
                with torch.no_grad(), torch.autocast(dev.type, dtype=torch.float16, enabled=cuda):
                    ti = time.time()
                    for k in range(min(4, n_micro)):
                        _ = net(feats(dc.batch(o[k], "train", w, splits=F.FOLDS["F4"])), adjs)
                    if cuda:
                        torch.cuda.synchronize()
                    rec["infer_s_per_origin"] = (time.time() - ti) / (min(4, n_micro) * mb)
                log(f"  P: {name} mb={mb} accum={accum}: {rec['train_s_per_origin'] * 1000:.1f} ms/origin train, "
                    f"peak {rec.get('peak_alloc_gb', float('nan')):.2f} GB")
            except Exception as e:
                rec["status"] = "oom" if _is_oom(e) else "error"
                rec["error"] = repr(e)[:300]
                log(f"  P: {name} mb={mb}: {rec['status'].upper()} ({rec['error'][:80]})")
            finally:
                del net, opt, scaler
                gc.collect()
                if cuda:
                    torch.cuda.empty_cache()
            rows.append(rec)
            if save_cb:
                save_cb(pd.DataFrame(rows))
            if rec["status"] != "ok" or (cuda and rec.get("peak_reserved_gb", 0) * 2 ** 30 > MEM_FRACTION * total / 2):
                break                                                  # next size would likely exceed the safe fraction
    return pd.DataFrame(rows)


def best_per_config(df):
    ok = df[df.status == "ok"]
    return ok.sort_values("train_s_per_origin").groupby("config").head(1).set_index("config")


def cost_model(df, rate=None):
    """GPU-hours for the registered C3-C6 plan from measured per-origin times (upper bound: every origin each epoch)."""
    best = best_per_config(df)
    n_or = {f: sp["train"][1] - 672 for f, sp in F.FOLDS.items()}
    n_off, n_trval = spec.SPLITS["train"][1] - 672, spec.SPLITS["validation"][1] - 672
    n_val_folds = sum(sp["validation"][1] - sp["validation"][0] for sp in F.FOLDS.values())
    n_off_val = spec.SPLITS["validation"][1] - spec.SPLITS["validation"][0]
    folds_origins = sum(n_or.values())
    def g(c, k="train_s_per_origin"):
        """Measured time, or (conservative) the slowest successful configuration when c was not profiled successfully."""
        if c in best.index:
            return float(best.loc[c, k])
        return float(best[k].max()) if len(best) else np.nan
    plan = [  # stage, item, profiled config, multiplier (models per item), trainings: origins per epoch summed over runs
        ("C3", "temporal GRU L96 (3 heads), 4 folds x 1 seed", "gru_L96_G0_heads3", 1, folds_origins),
        ("C3", "patch encoder L672 (multi-resolution proxy), 4 folds x 1 seed", "patch16_L672_G0_heads3", 1, folds_origins),
        ("C3", "single-task references M0 (3 models), 4 folds x 1 seed", "gru_L96_G0_head1", 3, folds_origins),
        ("C5", "MTL screening M1 (~2 models) + M2, 4 folds x 1 seed", "gru_L96_G0_heads3", 3, folds_origins),
        ("C5", "GRAPH screening G1, G2, G3, 2 random controls (1 graph), 4 folds x 1 seed", "gru_L96_G1_heads3", 5, folds_origins),
        ("C5", "GRAPH screening G4 (2 graphs), 4 folds x 1 seed", "gru_L96_G4_heads3", 1, folds_origins),
        ("C5", "REGIME R0, R1, 4 folds x 1 seed", "gru_L96_G0_heads3", 2, folds_origins),
        ("C5", "promoted configs: 6 x 3 seeds x 4 folds", "gru_L96_G4_heads3", 18, folds_origins),
        ("C6", "confirmation: 6 contenders x 3 seeds on official train", "gru_L96_G4_heads3", 18, n_off),
        ("C6", "final: 3 candidates x 3 seeds on train+validation", "gru_L96_G4_heads3", 9, n_trval),
        ("C6", "ablations: 6 x 1 seed on official train", "gru_L96_G4_heads3", 6, n_off),
    ]
    rows = []
    for stage, item, cfg, mult, origins in plan:
        s = g(cfg)
        for ep, lab, frac in ((EPOCHS_UPPER, "upper", 1.0), (EPOCHS_TYPICAL, "typical", 1.0), (EPOCHS_TYPICAL, "subsampled_1_8", SUBSAMPLE)):
            rows.append(dict(stage=stage, item=item, profiled_config=cfg, measured=cfg in best.index, models=mult, epochs=ep, origin_fraction=frac, scenario=lab,
                             gpu_hours=s * origins * frac * ep * mult * OVERHEAD / 3600))
    inf = [("C4", "residual inference: 3 baselines on fold validation", "gru_L96_G0_heads3", 3, n_val_folds),
           ("C6", "robustness inference: 6 models x 13 corruption scenarios on official validation", "gru_L96_G4_heads3", 78, n_off_val)]
    for stage, item, cfg, mult, origins in inf:
        for lab in ("upper", "typical", "subsampled_1_8"):
            rows.append(dict(stage=stage, item=item, profiled_config=cfg, measured=cfg in best.index, models=mult, epochs=1, scenario=lab,
                             gpu_hours=g(cfg, "infer_s_per_origin") * origins * mult * OVERHEAD / 3600))
    c = pd.DataFrame(rows)
    if rate:
        c["units"] = c.gpu_hours * rate
    return c


def figure(df, figdir):
    import matplotlib.pyplot as plt
    from ..research import figs as G
    G.setup()
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 3.8))
    ok = df[df.status == "ok"]
    for k, (c, s) in enumerate(ok.groupby("config", sort=False)):
        col = (G.CAT + ["#191919"])[k % 8]
        if "peak_alloc_gb" in s:
            axs[0].plot(s.micro_batch, s.peak_alloc_gb, marker="o", color=col, label=c)
        axs[1].plot(s.micro_batch, s.train_s_per_origin * 1000, marker="o", color=col, label=c)
    bad = df[df.status != "ok"]
    for _, r in bad.iterrows():
        axs[1].scatter([r.micro_batch], [axs[1].get_ylim()[1] * 0.95], marker="x", color="#ec4647", s=30)
    if "total_gb" in df and df.total_gb.notna().any():
        axs[0].axhline(MEM_FRACTION * df.total_gb.dropna().iloc[0], color="#7f7f7f", ls="--", lw=1)
        axs[0].text(1, MEM_FRACTION * df.total_gb.dropna().iloc[0], f" {int(MEM_FRACTION * 100)}% of VRAM", va="bottom", fontsize=6.5)
    for ax in axs:
        ax.set_xscale("log", base=2); ax.set_xlabel("Micro-batch (origins x 1,200 stations)")
    axs[0].set_ylabel("Peak allocated GPU memory (GB)"); axs[0].set_title("Memory")
    axs[1].set_ylabel("Training time per origin (ms)"); axs[1].set_title("Throughput (x = OOM / error)")
    axs[1].legend(fontsize=6, loc="upper right")
    return G.save(fig, Path(figdir), "c2_12_profile_memory_throughput",
                  "UM-C2-P · synthetic loss, fp16 autocast, effective batch 16 origins by accumulation; timing only, no model kept.")


def run_and_archive(drive_out, cache, root, rate=None, units_before=None, log=print, stations=None, configs=CONFIGS, micro=MICRO, simulate_oom_above=None):
    """Colab entry point: profile on the L4, save into MyDrive/UM-C2/results/UM-C2-P, update status/dashboard/archive.
    A, B, D, E outputs are not touched (only re-zipped); the failed P output is kept in a timestamped backup folder."""
    import torch
    from ..contract.gpu_loader import DeviceContract
    from ..research.common import jdump, require_l4
    from . import run_c2
    device, gpu = require_l4()
    out = Path(drive_out) / "results"
    P = out / "UM-C2-P"
    ts = time.strftime("%Y%m%d_%H%M%S")
    if P.exists():
        shutil.copytree(P, out / f"UM-C2-P_failed_backup_{ts}")
        for f in P.iterdir():
            if f.is_file():
                f.unlink()
    P.mkdir(parents=True, exist_ok=True)
    sp = out / "status.json"
    status = json.loads(sp.read_text(encoding="utf-8"))
    shutil.copy(sp, out / f"status_before_P_fix_{ts}.json")
    arch = Path(drive_out) / "UM-C2_review.zip"
    if arch.exists():
        shutil.copy(arch, Path(drive_out) / f"UM-C2_review_before_P_fix_{ts}.zip")
    t0 = time.time()
    cuda = device == "cuda"
    tot0 = None
    if cuda:
        torch.cuda.empty_cache()
        free0, tot0 = torch.cuda.mem_get_info()
        log(f"{gpu}: {free0 / 2 ** 30:.1f} GB free of {tot0 / 2 ** 30:.1f} GB before profiling")
    geo_np = np.load(Path(cache) / "static/adjacency_distance.npy")
    z = np.load(Path(__file__).resolve().parents[2] / "experiments/UM-C2/fold_od.npz")
    od = z["od"][3].astype(np.float64)                                # F4 fold-local OD
    if stations is None:
        dc = DeviceContract.from_cache(cache, device)
    else:                                                              # local CPU code test only
        from ..contract.loader import ContractData
        from ..contract.populations import Populations
        d = ContractData(cache)
        sub, _ = run_c2._subset(d, Populations(cache, d), np.asarray(stations))
        dc = DeviceContract.from_data(sub, device)
        geo_np, od = geo_np[np.ix_(stations, stations)], od[np.ix_(stations, stations)]
    np.fill_diagonal(od, 0)
    geo = torch.as_tensor(geo_np, device=device); geo = geo / geo.sum(1, keepdim=True).clamp(min=1e-9)
    od = torch.as_tensor(od / np.maximum(od.sum(1, keepdims=True), 1), dtype=torch.float32, device=device)
    log(f"device contract: {dc.nbytes() / 2 ** 30:.2f} GB on {device}")
    df = profile(dc, [geo, od], device, log, configs=configs, micro=micro, simulate_oom_above=simulate_oom_above,
                 save_cb=lambda d: d.to_csv(P / "profile.csv", index=False))
    df.to_csv(P / "profile.csv", index=False)
    del dc, geo, od
    gc.collect()
    if cuda:
        torch.cuda.empty_cache()
    cm = cost_model(df, rate)
    cm.to_csv(P / "cost_model.csv", index=False)
    by_stage = cm.groupby(["scenario", "stage"]).gpu_hours.sum().unstack(0)
    by_stage.to_csv(P / "cost_by_stage.csv")
    best = best_per_config(df)
    tot = {s: float(cm[cm.scenario == s].gpu_hours.sum()) for s in ("upper", "typical", "subsampled_1_8")}
    res = dict(experiment_id="UM-C2-P", fix="OOM-safe micro-batching + fp16 + accumulation; per-config isolation", gpu=gpu,
               vram_total_gb=(tot0 / 2 ** 30) if tot0 else None, stations=(len(stations) if stations is not None else 1200), n_rows=len(df), ok=int((df.status == "ok").sum()), oom=int((df.status == "oom").sum()),
               errors=int((df.status == "error").sum()), configs_without_success=sorted(set(df.config) - set(best.index)),
               best_micro_batch=best.micro_batch.astype(int).to_dict(), train_ms_per_origin=(best.train_s_per_origin * 1000).round(2).to_dict(),
               peak_alloc_gb=best.get("peak_alloc_gb", pd.Series(dtype=float)).round(2).to_dict(),
               epoch_minutes_F4={c: float(best.loc[c, "train_s_per_origin"] * (F.FOLDS["F4"]["train"][1] - 672) / 60) for c in best.index},
               total_gpu_hours_C3_C6=tot, units_per_hour=rate,
               total_units_C3_C6={k: (v * rate if rate else None) for k, v in tot.items()},
               units_before=units_before, assumptions=dict(effective_batch=EFFECTIVE_BATCH, epochs_upper=EPOCHS_UPPER, epochs_typical=EPOCHS_TYPICAL,
                                                           overhead=OVERHEAD, every_origin_each_epoch=True, synthetic_loss=True, hidden=64),
               cost_hours=[dict(config=c, lookback=int(best.loc[c, "lookback"]), micro_batch=int(best.loc[c, "micro_batch"]),
                                h_per_epoch_F4=float(best.loc[c, "train_s_per_origin"] * (F.FOLDS["F4"]["train"][1] - 672) / 3600)) for c in best.index],
               elapsed_s=round(time.time() - t0, 1))
    jdump(res, P / "result.json")
    try:
        figure(df, out / "figures")
    except Exception as e:
        log(f"profile figure failed: {e!r}")
    status["UM-C2-P"] = dict(state="done" if res["ok"] else "failed", elapsed_s=res["elapsed_s"], fixed_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                             note="corrected OOM-safe profiling (profile_c2.py); previous failed output in UM-C2-P_failed_backup_" + ts)
    jdump(status, sp)
    code_dir = Path(drive_out) / "code"; code_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(Path(__file__), code_dir / "profile_c2.py")
    shutil.copy(Path(__file__), P / "profile_c2.py")
    run_c2.dashboard(out)
    import zipfile
    with zipfile.ZipFile(arch, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(out.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(out.parent).as_posix())
        zf.write(code_dir / "profile_c2.py", "code/profile_c2.py")
    log(f"UM-C2-P done: {res['ok']} ok / {res['oom']} OOM / {res['errors']} errors; archive {arch}")
    return res, df, cm


def run_in_ctx(ctx):
    """Adapter used by run_c2 (UM-C2-P entry) for future full C2 runs; same profiling as run_and_archive."""
    import torch
    from ..contract.gpu_loader import DeviceContract
    from ..research.common import jdump
    out = ctx.expdir("UM-C2-P")
    dc = DeviceContract.from_data(ctx.cd, ctx.device)
    geo = torch.as_tensor(ctx.adj_distance, device=ctx.device); geo = geo / geo.sum(1, keepdim=True).clamp(min=1e-9)
    od = torch.as_tensor(ctx.fold_states["F4"]["adjacency_od"], device=ctx.device)
    df = profile(dc, [geo, od], ctx.device, ctx.log, save_cb=lambda d: d.to_csv(out / "profile.csv", index=False))
    del dc
    cm = cost_model(df)
    cm.to_csv(out / "cost_model.csv", index=False)
    best = best_per_config(df)
    res = dict(ok=int((df.status == "ok").sum()), oom=int((df.status == "oom").sum()),
               cost_hours=[dict(config=c, micro_batch=int(best.loc[c, "micro_batch"]),
                                h_per_epoch_F4=float(best.loc[c, "train_s_per_origin"] * (F.FOLDS["F4"]["train"][1] - 672) / 3600)) for c in best.index])
    jdump(res, out / "result.json")
    figure(df, ctx.figdir)
    if not res["ok"]:
        raise RuntimeError("no profiling configuration succeeded")
    return res
