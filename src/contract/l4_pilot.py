"""C1 environment and data-loading pilot on Colab L4 (no scientific training).

Steps: environment -> rebuild cache from the package and verify against the local manifest -> device loader ->
CPU/GPU equivalence on train/validation origins -> sanitisation checks -> loader throughput -> synthetic-loss model
timing (real inputs, loss = mean(output^2); targets never used) with GPU utilisation sampling.
Test-split outcomes are not read: equivalence and throughput use train/validation origins only.

    import sys; sys.path.insert(0, "/content/proj"); from src.contract import l4_pilot; l4_pilot.main()
"""

import hashlib
import json
import os
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from . import spec
from .build_cache import build
from .gpu_loader import DeviceContract, compare
from .loader import ContractData, ForecastDataset

OUT = Path(os.environ.get("PILOT_OUT", "/content/pilot_out"))
LOG = []


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True); LOG.append(line)


def sha16(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()[:16]


def env():
    q = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    mem = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    return dict(python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda, gpu=q,
                device_name=torch.cuda.get_device_name(0), cpu_count=os.cpu_count(), host_ram_gb=round(mem, 1), numpy=np.__version__)


def verify_cache(cache, ref_manifest):
    new = json.loads((cache / "manifest.json").read_text())
    ref = json.loads(Path(ref_manifest).read_text())
    keys = sorted(set(new["outputs"]) | set(ref["outputs"]))
    mism = [k for k in keys if new["outputs"].get(k) != ref["outputs"].get(k)]
    src_m = [k for k in ref["sources"] if new["sources"].get(k) != ref["sources"][k]]
    return dict(outputs_compared=len(keys), outputs_matching=len(keys) - len(mism), output_mismatches=mism,
                source_mismatches=src_m, checks_equal=new["checks"] == ref["checks"], remote_build_seconds=new["elapsed_seconds"])


def numeric_compare(cache, ref_static):
    """For float statistics whose bytes may differ across CPUs: max abs difference vs the local files."""
    res = {}
    for f in sorted(Path(ref_static).glob("*.npy")):
        a, b = np.load(f), np.load(cache / "static" / f.name)
        res[f.name] = float(np.abs(a.astype(np.float64) - b.astype(np.float64)).max())
    ja = json.loads((Path(ref_static) / "norm_stats.json").read_text()); jb = json.loads((cache / "static/norm_stats.json").read_text())
    res["norm_stats.flow_mean"] = float(np.abs(np.array(ja["flow_mean"]) - np.array(jb["flow_mean"])).max())
    res["norm_stats.flow_std"] = float(np.abs(np.array(ja["flow_std"]) - np.array(jb["flow_std"])).max())
    return res


def equivalence(d, dev):
    rng = np.random.default_rng(0)
    sets = {"train": np.unique(np.concatenate([[0, 1, 60, 61, 95, 671, 29172, 29182, 29183], rng.integers(0, 29184, 120)])),
            "validation": np.unique(np.concatenate([[29184, 29185, 29195, 29855, 35027, 35038, 35039], rng.integers(29184, 35040, 120)]))}
    out, ok_all = [], True
    for L in (1, 12, 96):
        for ft in ("bin", "cumulative"):
            w = spec.WindowSpec(lookback=L, flow_target=ft)
            for split, o in sets.items():
                worst = {}
                for s in range(0, len(o), 16):
                    oo = o[s:s + 16]
                    cb = next(ForecastDataset(d, split, w, origins=oo).batches(len(oo)))
                    ok, res = compare(cb, dev.batch(oo, split, w))
                    ok_all &= ok
                    for k, v in res.items():
                        worst[k] = max(worst.get(k, 0.0), v["max_abs_diff"], v.get("sanitise_violation", 0.0))
                out.append(dict(lookback=L, flow_target=ft, split=split, origins=len(o), max_diff=max(worst.values()),
                                worst_key=max(worst, key=worst.get)))
                log(f"equivalence L={L} {ft} {split}: max diff {out[-1]['max_diff']:.2e}")
    return ok_all, out


def sanitisation(dev):
    w = spec.WindowSpec(lookback=4)
    b = dev.batch(torch.tensor([29183, 29180]), "train", w)
    y, m = b["y_departures"], b["m_departures"]
    return dict(cross_split_targets_masked=int((~m).sum()), masked_nonzero=int((y[~m] != 0).sum()),
                status_masked_not_minus1=int((b["y_status"][~b["m_status"]] != -1).sum()),
                train_origin_29183_h1_valid=bool(m[0, 0].all()), train_origin_29183_h_ge2_masked=bool((~m[0, 1:]).all()))


def throughput(dev, d):
    res = []
    for L, B in ((12, 64), (96, 32), (96, 64), (96, 128), (672, 8), (672, 16)):
        w = spec.WindowSpec(lookback=L)
        o = torch.randint(0, 29184, (B * 25,), generator=torch.Generator().manual_seed(1))
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        for i in range(2):
            dev.batch(o[i * B:(i + 1) * B], "train", w)
        torch.cuda.synchronize(); t0 = time.time()
        for i in range(2, 25):
            bt = dev.batch(o[i * B:(i + 1) * B], "train", w)
        torch.cuda.synchronize(); dt = (time.time() - t0) / 23
        mb = sum(v.numel() * v.element_size() for v in bt.values()) / 2**20
        res.append(dict(loader="gpu", lookback=L, batch=B, ms_per_batch=round(1000 * dt, 2), origins_per_s=round(B / dt, 1),
                        batch_mb=round(mb, 1), peak_gpu_mem_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2)))
        log(f"gpu loader L={L} B={B}: {res[-1]['origins_per_s']} origins/s")
    ds = ForecastDataset(d, "train", spec.WindowSpec(lookback=96))
    t0 = time.time(); n = 0
    for k, b in enumerate(ds.batches(32, shuffle=True, seed=0)):
        n += 32
        if k == 4:
            break
    dt = time.time() - t0
    res.append(dict(loader="cpu_memmap", lookback=96, batch=32, ms_per_batch=round(1000 * dt / 5, 1), origins_per_s=round(n / dt, 1)))
    log(f"cpu loader on Colab L=96 B=32: {res[-1]['origins_per_s']} origins/s")
    return res


class NodeGRU(torch.nn.Module):
    def __init__(self, f_in, hid=64, out=12, graph=False):
        super().__init__()
        self.inp = torch.nn.Linear(f_in, hid); self.gru = torch.nn.GRU(hid, hid, batch_first=True)
        self.graph = graph
        if graph:
            self.g1 = torch.nn.Linear(2 * hid, hid); self.g2 = torch.nn.Linear(2 * hid, hid)
        self.head = torch.nn.Linear(hid, out)

    def forward(self, x, A=None):                       # x: (B, L, N, F)
        B, L, N, F = x.shape
        h = self.inp(x).permute(0, 2, 1, 3).reshape(B * N, L, -1)
        _, hT = self.gru(h)
        z = hT[-1].reshape(B, N, -1)
        if self.graph:
            for g in (self.g1, self.g2):
                z = torch.relu(g(torch.cat([z, torch.einsum("ij,bjh->bih", A, z)], -1)))
        return self.head(z)                              # (B, N, out)


def features(dev, b):
    Bb, L, N = b["x_age"].shape
    cal = b["x_time"][:, :, None, :].expand(-1, -1, N, -1)
    return torch.cat([b["x_flow"], b["x_status"], b["x_age"][..., None], dev.unpack_reliability(b["x_rel"]),
                      b["x_trips_since"][..., None], cal], -1)


def gpu_sampler_start(path):
    return subprocess.Popen(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits", "-lms", "200"],
                            stdout=open(path, "w"), stderr=subprocess.DEVNULL)


def model_timing(dev, cache):
    A = torch.as_tensor(0.5 * np.load(cache / "static/adjacency_distance.npy") + 0.5 * np.load(cache / "static/adjacency_od.npy"), device="cuda")
    A = A / A.sum(1, keepdim=True).clamp(min=1e-6)
    res = []
    for name, graph, L, B in (("node_gru", False, 96, 16), ("graph_gru", True, 96, 16), ("node_gru", False, 12, 64)):
        w = spec.WindowSpec(lookback=L)
        b0 = dev.batch(torch.arange(B) + 1000, "train", w)
        f_in = features(dev, b0).shape[-1]
        torch.manual_seed(0)
        m = NodeGRU(f_in, graph=graph).cuda(); opt = torch.optim.AdamW(m.parameters(), 1e-3)
        o = torch.randint(0, 29184, (B * 33,), generator=torch.Generator().manual_seed(2))
        samp = OUT / f"nvsmi_{name}_L{L}.csv"
        def step(i):
            b = dev.batch(o[i * B:(i + 1) * B], "train", w)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y = m(features(dev, b), A if graph else None)
                loss = y.float().pow(2).mean()                       # synthetic loss: no targets used
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        for i in range(3):
            step(i)
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        p = gpu_sampler_start(samp); time.sleep(0.5)
        t0 = time.time()
        for i in range(3, 33):
            step(i)
        torch.cuda.synchronize(); dt = (time.time() - t0) / 30
        time.sleep(0.3); p.terminate(); p.wait()
        u = np.loadtxt(samp, delimiter=",", ndmin=2)
        util = u[2:-1, 0] if len(u) > 3 else u[:, 0]
        r = dict(model=name, lookback=L, batch=B, params=sum(q.numel() for q in m.parameters()), s_per_step=round(dt, 4),
                 origins_per_s=round(B / dt, 1), epoch_minutes_29184_origins=round(29184 / (B / dt) / 60, 2),
                 gpu_util_mean=round(float(util.mean()), 1), gpu_util_p10=float(np.percentile(util, 10)),
                 peak_alloc_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2), nvsmi_mem_used_mb_max=float(u[:, 1].max()))
        res.append(r); log(f"model {name} L={L} B={B}: {r['s_per_step']} s/step, util {r['gpu_util_mean']}%")
        del m, opt; torch.cuda.empty_cache()
    return res


def main(root="/content/data", cache="/content/cache", ref_manifest="/content/proj/ref/manifest.json", ref_static="/content/proj/ref/static"):
    OUT.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    rep = dict(experiment_id="UM-C1-001", component="l4_environment_loader_pilot", env=env())
    log(json.dumps(rep["env"]))
    t0 = time.time(); build(Path(root), Path(cache)); rep["cache_build_seconds"] = round(time.time() - t0, 1)
    rep["cache_verification"] = verify_cache(Path(cache), ref_manifest)
    rep["cache_numeric_static_diff"] = numeric_compare(Path(cache), ref_static)
    log(json.dumps(rep["cache_verification"]))
    t0 = time.time(); dev = DeviceContract.from_cache(cache, "cuda"); torch.cuda.synchronize()
    rep["device_load"] = dict(seconds=round(time.time() - t0, 1), resident_gb=round(dev.nbytes() / 2**30, 2),
                              allocated_gb=round(torch.cuda.memory_allocated() / 2**30, 2))
    log(json.dumps(rep["device_load"]))
    d = ContractData(cache)
    ok, eq = equivalence(d, dev); rep["equivalence"] = dict(all_pass=bool(ok), cases=eq)
    rep["sanitisation"] = sanitisation(dev)
    rep["throughput"] = throughput(dev, d)
    rep["synthetic_model_timing"] = model_timing(dev, Path(cache))
    rep["pilot_seconds"] = round(time.time() - t_all, 1)
    (OUT / "l4_pilot.json").write_text(json.dumps(rep, indent=1, default=str))
    (OUT / "l4_pilot.log").write_text("\n".join(LOG))
    log(f"done in {rep['pilot_seconds']} s")
    return rep
