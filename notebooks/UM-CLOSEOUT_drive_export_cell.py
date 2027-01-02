# ==== UM-CLOSEOUT-01 (v2): READ-ONLY Drive export -> Colab /content -> direct download to your PC =========================
# Run in a NEW Colab runtime with NO accelerator (Runtime > Change runtime type > CPU), signed in to the Google account that owns
# MyDrive/UM-FINAL and MyDrive/UM-C5. Google Drive is only READ (mounted read-only when Colab allows it; this code never writes
# there). Archives are built in /content/closeout_export (temporary Colab disk) and downloaded by the browser to your PC.
# No GPU, no training, no tuning, no official validation/test evaluation: the app bundle runs the frozen A3 checkpoints on CPU over
# the F4 DEVELOPMENT month (August 2025) and validates them against the saved C5 development predictions.
# Keep this tab open until every download has finished; /content is erased when the runtime ends.
BACKUP_SCOPE = "essential"   # "essential": everything except per-job prediction/target arrays and intermediate ckpt/ folders
                             #  (A3 F4 predictions kept) | "full": every file
PART_GB = 1.0                # maximum size of one backup ZIP part (smaller parts download more reliably)
REPLAY_DAYS = 7              # app replay window from 2025-08-01 00:00 UTC, origins every 15 min (<= 30)
DOWNLOAD = True              # browser downloads (set False only to inspect sizes first)
SEAL = "c535dad31ad54c24531c70d130af60b9ef75406fe03d528c158a6bcd08818f43"     # C7 selection-manifest SHA-256 (reviewed)
PACKAGE_SHA = "8518b604169a042bc8a25de5433f0771e87c59bd8b6f3b8899b6c49a59f9915d"  # UM-FINAL package 2 (frozen src/)
APP_SHA = {'app/__init__.py': 'd3875ad8252d7bcecb801665350bc0de3e94b97007ccd7efabb48c4fdeb5a71d', 'app/replay.py': 'f84c5618eabd4932fdd73ffc18605d528967cc9014cafc1eae023b9bfdec4e5b', 'app/prepare.py': '1b0e37eec8590d9cc68e6e1be50195f35d9f2a934c0d3c057aab3c5eb33091aa'}
APP_FILES = {'app/__init__.py': '"""Historical-replay application package (UM-CLOSEOUT-01)."""\n', 'app/replay.py': '"""Historical-replay CPU inference with the frozen A3 RASP-Net checkpoints (UM-CLOSEOUT-01).\n\nReuses the frozen research code without modification: ContractData -> baselines.data.truncate/DevData -> validation.preprocess\n.fit_fold_state(F4 end) -> architectures.features.make_banks / c5_inputs -> architectures.models.build -> baselines.train.to_output.\nThis is exactly the path of architectures.train.predict (used for the saved C5 development predictions), restricted to an explicit\norigin list and run on CPU in float32 (the C5 run used CUDA fp16 autocast; see TOLERANCE).\n\nReplay window: origins inside the F4 development validation month [26208, 29184) (August 2025). The profile/normalisation state is\nfrozen at the F4 training end 26208, as in the C5 F4 jobs and the C7 frozen portfolio. Rows >= 29184 (official validation/test) are\nnever loaded: the contract is truncated to the last row a replay target needs, and every origin is checked.\n"""\n\nimport hashlib\nimport json\nfrom pathlib import Path\n\nimport numpy as np\nimport torch\n\nfrom src.architectures import config as AC\nfrom src.architectures import features as FT\nfrom src.architectures import models as M\nfrom src.baselines import config as BC\nfrom src.baselines.data import DevData, truncate\nfrom src.baselines.train import to_output\nfrom src.contract import spec\nfrom src.contract.loader import ContractData\nfrom src.validation import folds as F\nfrom src.validation.preprocess import fit_fold_state\n\nFIT_END = F.FOLDS["F4"]["train"][1]                  # 26208\nPERIOD = tuple(F.FOLDS["F4"]["validation"])          # (26208, 29184): F4 development validation month\nDEV_END = BC.DEV_END                                 # 29184: official validation starts here\nTASKS = ("departures", "arrivals", "status")\nH = tuple(BC.H)                                      # (1, 2, 4, 12) steps of 15 min\n# CPU float32 vs saved predictions (CUDA fp16 autocast, values stored as float16 for counts; status stored float32/float16):\n# counts |cpu - ref| <= ATOL + RTOL * |ref|; status probabilities |cpu - ref| <= PROB_ATOL. Declared before any comparison.\nTOLERANCE = dict(count_atol=2e-2, count_rtol=2e-2, prob_atol=2e-2, min_pass_fraction=0.999)\nARCH_FIELDS = ("arch", "width", "local", "anchor", "attenuation", "graph", "lookback")\n\n\ndef sha256(p):\n    h = hashlib.sha256()\n    with open(p, "rb") as f:\n        for b in iter(lambda: f.read(1 << 22), b""):\n            h.update(b)\n    return h.hexdigest()\n\n\ndef registered_config(task):\n    """The registered A3 reduced-capacity configuration (C5 principal run)."""\n    return AC.arch_config("A3", "reduced")\n\n\ndef check_checkpoint_config(cfg_saved, task):\n    """The job\'s saved config.json must describe the registered A3 architecture (fails closed on any difference)."""\n    reg = registered_config(task)\n    diff = {k: (cfg_saved.get(k), reg.get(k)) for k in ARCH_FIELDS if cfg_saved.get(k) != reg.get(k)}\n    if diff or cfg_saved.get("id") != "A3" or cfg_saved.get("fold") != "F4" or cfg_saved.get("task") != task:\n        raise SystemExit(f"STOP: checkpoint config is not the registered A3/F4/{task} model: {diff or cfg_saved.get(\'job\')}")\n    return reg\n\n\ndef checkpoint_paths(ck_root, task):\n    d = Path(ck_root) / "A3" / task / "F4_s0"\n    return d / "final_model.pt", d / "config.json"\n\n\ndef load_model(ck_root, task, N):\n    """Frozen A3 checkpoint -> model in eval mode (strict state-dict load; no fallback of any kind)."""\n    ck, cj = checkpoint_paths(ck_root, task)\n    if not ck.exists() or not cj.exists():\n        raise SystemExit(f"STOP: frozen checkpoint missing: {ck} (synthetic substitutes are not allowed)")\n    cfg = json.loads(cj.read_text(encoding="utf-8"))\n    check_checkpoint_config(cfg, task)\n    model = M.build(registered_config(task), task, N)\n    state = torch.load(ck, map_location="cpu", weights_only=True)\n    model.load_state_dict(state, strict=True)\n    model.eval()\n    return model, dict(task=task, checkpoint=str(ck), sha256=sha256(ck), n_params=M.n_params(model), job=cfg.get("job"),\n                       job_key=cfg.get("key"), code_hash=cfg.get("code_hash"), data_hash=cfg.get("data_hash"))\n\n\ndef replay_origins(start=FIT_END, days=7, step=1):\n    o = np.arange(start, start + days * 96, step, dtype=np.int64)\n    if o.size == 0 or o[0] < PERIOD[0] or o[-1] >= PERIOD[1] or o[-1] + max(H) > DEV_END:\n        raise SystemExit(f"STOP: replay origins must lie in the F4 development month {PERIOD} (no official validation/test rows)")\n    return o\n\n\nclass Replay:\n    """Frozen-pipeline context for one contract cache (CPU)."""\n\n    def __init__(s, cache, origins, device="cpu", log=print):\n        s.log = log\n        full = ContractData(cache)\n        s.N = full.N\n        s.origins = np.asarray(origins, np.int64)\n        end = int(s.origins.max()) + max(H) + 1                         # last row any replay target needs (< DEV_END)\n        assert end <= DEV_END\n        s.cal_full = np.asarray(full.calendar, np.float32)\n        s.cd = truncate(full, end)\n        s.ts = np.asarray(np.load(Path(cache) / "inputs" / "timestamps_utc.npy"))[:end]\n        s.dd = DevData(s.cd, device, cal_full=s.cal_full)\n        s.st = fit_fold_state(s.cd, FIT_END)\n        s.v = s.dd.view(s.st)\n        s.banks = {}\n\n    def banks_for(s, task):\n        """Same banks as architectures.features.make_banks (flow always; status for the status task), built once."""\n        if "flow" not in s.banks:\n            s.banks["flow"] = FT.ProfileBank(s.dd, "flow")\n        if task == "status" and "status" not in s.banks:\n            s.banks["status"] = FT.ProfileBank(s.dd, "status")\n        return dict(s.banks)\n\n    @torch.no_grad()\n    def predict(s, model, task, batch=8):\n        """Same steps as architectures.train.predict (period = F4 validation month, freeze = F4 training end), explicit origins."""\n        banks = s.banks_for(task)\n        P, Y, Mk = [], [], []\n        for i in range(0, len(s.origins), batch):\n            o = torch.as_tensor(s.origins[i:i + batch], device=s.dd.device)\n            b, y, m = FT.c5_inputs(s.v, s.dd, banks, o, PERIOD, task, FIT_END)\n            P.append(to_output(model(b), task).cpu().numpy()); Y.append(y.cpu().numpy()); Mk.append(m.cpu().numpy())\n        return np.concatenate(P), np.concatenate(Y), np.concatenate(Mk)\n\n    def indicators(s):\n        """Input-availability indicators known at each origin t (no future information):\n        net_flow_avail_q: network flow-feed availability over the last 16 bins (the RASP-Net attenuation q, network-wide);\n        net_flow_last: flow bin t-1 available; st_observed: status observed at t (class known, \'missing\' bit off);\n        st_stale / st_closed: reliability bits at t; st_age_min: minutes since the last status report."""\n        o = s.origins\n        ftv = np.asarray(s.cd.flow_time_valid, bool)\n        q = np.stack([ftv[t - AC.LOCAL_BINS:t].mean() for t in o]).astype(np.float32)\n        rel = np.asarray(s.cd.reliability[o]).astype(np.uint8)\n        bit = lambda name: ((rel >> spec.REL_BITS[name]) & 1).astype(bool)\n        cls = np.asarray(s.cd.status_class[o])\n        age = np.asarray(s.cd.age_min[o], np.float32)\n        return dict(net_flow_avail_q=q, net_flow_last=ftv[o - 1], st_observed=(cls >= 0) & ~bit("missing"), st_stale=bit("stale"),\n                    st_closed=bit("reported_closed") | bit("reported_partial"), st_age_min=age.astype(np.float16), st_class_now=cls.astype(np.int8))\n\n\ndef load_reference(ref_root, task, origins):\n    """Saved C5 development predictions (predictions/A3/F4_<task>_s0.npz) restricted to the replay origins, or None."""\n    p = Path(ref_root) / "predictions" / "A3" / f"F4_{task}_s0.npz"\n    if not p.exists():\n        return None, None\n    z = np.load(p, allow_pickle=False)\n    pos = {int(t): i for i, t in enumerate(z["origins"])}\n    missing = [int(t) for t in origins if int(t) not in pos]\n    if missing:\n        raise SystemExit(f"STOP: reference predictions lack {len(missing)} replay origins (first {missing[:3]})")\n    return np.asarray(z["values"], np.float32)[[pos[int(t)] for t in origins]], dict(path=str(p), sha256=sha256(p))\n\n\ndef compare(pred, ref, task, tol=TOLERANCE):\n    d = np.abs(pred.astype(np.float64) - ref.astype(np.float64))\n    if task == "status":\n        ok = d <= tol["prob_atol"]\n    else:\n        ok = d <= tol["count_atol"] + tol["count_rtol"] * np.abs(ref)\n    frac = float(ok.mean())\n    return dict(task=task, cells=int(d.size), max_abs_diff=float(d.max()), mean_abs_diff=float(d.mean()),\n                p999_abs_diff=float(np.quantile(d, 0.999)), within_tolerance_fraction=frac, passed=bool(frac >= tol["min_pass_fraction"]))\n', 'app/prepare.py': '"""Prepare the historical-replay assets (command 2 of the README).\n\n    python -m app.prepare --source <DIR>\n\n<DIR> is an authorised local copy of the project artifacts (never committed to Git). Recognised contents, in priority order:\n\n  app_bundle.zip                         a bundle produced by notebooks/UM-CLOSEOUT_drive_export_cell.py (CPU inference already\n                                         run and validated in Colab): verified (SHA-256 of every member) and installed as is.\n  cache/manifest.json                    the processed contract cache (src/contract/build_cache.py output), or\n  urban_mobility_1200.zip                the processed dataset package (the cache is then built under data/, gitignored)\n  selected_stations_1200.csv             station identities (read from the package ZIP when absent)\n  checkpoints/A3/<task>/F4_s0/           frozen A3 RASP-Net checkpoints: final_model.pt + config.json (from MyDrive/UM-C5/jobs)\n  reference/predictions/A3/F4_<task>_s0.npz   saved C5 development predictions (from MyDrive/UM-C5/predictions) for validation\n  freeze_manifest.json                   optional: C7 frozen portfolio (checkpoint SHA-256 cross-check)\n\nOutputs app/assets/: replay.npz (forecasts, actuals, availability indicators), stations.csv, model_info.json. Without checkpoints\nthe assets contain observations only and the application states that forecasts are unavailable: no synthetic predictions.\nForecasts are written only when the CPU predictions agree with the saved development predictions within replay.TOLERANCE\n(or, with --allow-unvalidated, explicitly labelled \'not validated\').\n"""\n\nimport argparse\nimport hashlib\nimport io\nimport json\nimport shutil\nimport sys\nimport time\nimport zipfile\nfrom datetime import datetime, timezone\nfrom pathlib import Path\n\nimport numpy as np\nimport pandas as pd\n\nROOT = Path(__file__).resolve().parents[1]\nASSETS = ROOT / "app" / "assets"\nBUNDLE_FILES = ("replay.npz", "stations.csv", "model_info.json")\n\n\ndef utc():\n    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")\n\n\ndef sha256(p):\n    h = hashlib.sha256()\n    with open(p, "rb") as f:\n        for b in iter(lambda: f.read(1 << 22), b""):\n            h.update(b)\n    return h.hexdigest()\n\n\n# ---------------------------------------------------------------------------------------------------------------- stations\ndef load_stations(src, cache):\n    for c in (src / "selected_stations_1200.csv", Path(cache) / "selected_stations_1200.csv"):\n        if c.exists():\n            d = pd.read_csv(c); break\n    else:\n        z = src / "urban_mobility_1200.zip"\n        if not z.exists():\n            raise SystemExit("STOP: station identities not found (selected_stations_1200.csv or urban_mobility_1200.zip in --source)")\n        d = pd.read_csv(io.BytesIO(zipfile.ZipFile(z).read("selected_stations_1200.csv")))\n    d = d.sort_values("node_index").reset_index(drop=True)\n    return d[["node_index", "id", "name", "latitude", "longitude", "total_activity"]]\n\n\ndef check_stations(st, N):\n    if len(st) != N or not np.array_equal(st.node_index.to_numpy(), np.arange(N)):\n        raise SystemExit(f"STOP: station table ({len(st)} rows) does not match the frozen node order 0..{N - 1}")\n\n\n# ---------------------------------------------------------------------------------------------------------------- cache\ndef find_cache(src):\n    if (src / "cache" / "manifest.json").exists():\n        return src / "cache"\n    built = ROOT / "data" / "cache"\n    if (built / "manifest.json").exists():\n        return built\n    z = src / "urban_mobility_1200.zip"\n    if not z.exists():\n        raise SystemExit("STOP: no processed data: put cache/ or urban_mobility_1200.zip in --source")\n    root = ROOT / "data" / "processed" / "urban_mobility_1200"\n    if not (root / "dataset_manifest.json").exists():\n        print(f"extracting {z.name} -> {root}")\n        zipfile.ZipFile(z).extractall(root)\n    from src.contract import build_cache\n    print(f"building the contract cache -> {built} (one-time)")\n    build_cache.build(root, built)\n    return built\n\n\n# ---------------------------------------------------------------------------------------------------------------- actuals\ndef actuals(cache, origins, period_end):\n    """Targets exactly as src.baselines.data.targets (asserted equal in tests): flows y[t,h] = flows[t+h-1] valid iff\n    flow_time_valid[t+h-1] and t+h-1 < period_end; status y[t,h] = status_class[t+h] valid iff cls_valid & class >= 0 & t+h < end."""\n    from src.contract.loader import ContractData\n    from src.baselines.config import H\n    cd = ContractData(cache)\n    o = np.asarray(origins)[:, None]\n    k = o + np.asarray(H)[None] - 1\n    ftv = np.asarray(cd.flow_time_valid)[k] & (k < period_end)\n    fl = np.asarray(cd.flows[k.ravel()]).reshape(k.shape + (cd.N, 2))\n    out = {}\n    for j, task in enumerate(("departures", "arrivals")):\n        m = np.broadcast_to(ftv[..., None], k.shape + (cd.N,))\n        out[f"y_{task}"] = np.where(m, fl[..., j], -1).astype(np.int16)\n    i = o + np.asarray(H)[None]\n    cls = np.asarray(cd.status_class[i.ravel()]).reshape(i.shape + (cd.N,)).astype(np.int16)\n    cv = np.asarray(cd.cls_valid[i.ravel()]).reshape(i.shape + (cd.N,)).astype(bool)\n    m = cv & (cls >= 0) & (i < period_end)[..., None]\n    out["y_status"] = np.where(m, cls, -1).astype(np.int8)\n    return out\n\n\n# ---------------------------------------------------------------------------------------------------------------- bundle\ndef install_bundle(z):\n    with zipfile.ZipFile(z) as f:\n        bad = f.testzip()\n        if bad:\n            raise SystemExit(f"STOP: bundle CRC failure in {bad}")\n        sums = json.loads(f.read("SHA256SUMS.json"))\n        for name in BUNDLE_FILES:\n            if name not in sums or hashlib.sha256(f.read(name)).hexdigest() != sums[name]:\n                raise SystemExit(f"STOP: bundle member {name} missing or SHA-256 mismatch")\n        info = json.loads(f.read("model_info.json"))\n        if info.get("forecasts_available") and not (info.get("validation", {}).get("all_passed") or info.get("allow_unvalidated")):\n            raise SystemExit("STOP: bundle forecasts are not validated against the saved development predictions")\n        ASSETS.mkdir(parents=True, exist_ok=True)\n        for name in BUNDLE_FILES:\n            (ASSETS / name).write_bytes(f.read(name))\n    info["installed_from_bundle"] = dict(path=str(z), sha256=sha256(z), utc=utc())\n    (ASSETS / "model_info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")\n    print(f"installed verified bundle {z.name} -> {ASSETS}")\n    return info\n\n\ndef write_bundle(out_zip):\n    sums = {n: sha256(ASSETS / n) for n in BUNDLE_FILES}\n    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as f:\n        for n in BUNDLE_FILES:\n            f.write(ASSETS / n, n)\n        f.writestr("SHA256SUMS.json", json.dumps(sums, indent=1))\n    with zipfile.ZipFile(out_zip) as f:\n        assert f.testzip() is None\n    return sha256(out_zip)\n\n\n# ---------------------------------------------------------------------------------------------------------------- main\ndef prepare(src, days=7, start=None, allow_unvalidated=False, bundle_out=None, threads=None):\n    import torch\n    from app import replay as RP\n    src = Path(src)\n    if threads:\n        torch.set_num_threads(threads)\n    if (src / "app_bundle.zip").exists():\n        return install_bundle(src / "app_bundle.zip")\n    t0 = time.time()\n    cache = find_cache(src)\n    origins = RP.replay_origins(RP.FIT_END if start is None else start, days)\n    ck_root, ref_root = src / "checkpoints", src / "reference"\n    have_ck = all(RP.checkpoint_paths(ck_root, t)[0].exists() for t in RP.TASKS)\n    info = dict(created_utc=utc(), kind="historical replay (not real time)", window=[int(origins[0]), int(origins[-1]) + 1],\n                period=list(RP.PERIOD), fit_end=RP.FIT_END, horizons_steps=list(RP.H), horizons_minutes=[15 * h for h in RP.H],\n                device="cpu", tolerance=RP.TOLERANCE, forecasts_available=False, allow_unvalidated=bool(allow_unvalidated),\n                cache_manifest_sha256=sha256(Path(cache) / "manifest.json"), python=sys.version.split()[0], torch=torch.__version__)\n    from src.contract.loader import ContractData\n    N = ContractData(cache).N\n    st = load_stations(src, cache)\n    check_stations(st, N)\n    arrays = actuals(cache, origins, RP.PERIOD[1])\n    ts = np.asarray(np.load(Path(cache) / "inputs" / "timestamps_utc.npy"))\n    arrays.update(origins=origins, origin_ts=ts[origins], h=np.asarray(RP.H))\n    rp = None\n    if have_ck:\n        rp = RP.Replay(cache, origins)\n        arrays.update({k: v for k, v in rp.indicators().items()})\n        models, val = [], []\n        for task in RP.TASKS:\n            model, meta = RP.load_model(ck_root, task, rp.N)\n            ts0 = time.time()\n            P, Y, Mk = rp.predict(model, task)\n            meta["cpu_seconds"] = round(time.time() - ts0, 1)\n            yref = arrays[f"y_{task}"]\n            if not (np.array_equal(Mk, yref >= 0) and np.array_equal(np.where(Mk, Y, -1).astype(yref.dtype), yref)):\n                raise SystemExit(f"STOP: actuals differ from the frozen target function ({task})")\n            ref, rmeta = RP.load_reference(ref_root, task, origins)\n            if ref is None:\n                v = dict(task=task, passed=False, reason="reference predictions absent")\n            else:\n                v = dict(RP.compare(P, ref, task), reference=rmeta)\n            val.append(v)\n            models.append(meta)\n            arrays[f"pred_{task}"] = P.astype(np.float16)\n            print(f"  {task}: {len(origins)} origins on CPU in {meta[\'cpu_seconds\']} s; validation {v.get(\'passed\')} "\n                  f"(max |diff| {v.get(\'max_abs_diff\', float(\'nan\')):.2e})")\n            del model\n        info["models"] = models\n        info["validation"] = dict(rows=val, all_passed=all(v["passed"] for v in val))\n        fm = src / "freeze_manifest.json"\n        if fm.exists():\n            man = json.loads(fm.read_text(encoding="utf-8"))\n            frozen = {e["task"]: e.get("sha256") for e in man["entries"] if e["model"] == "A3"}\n            info["freeze_manifest"] = dict(sha256=sha256(fm), matches={m["task"]: frozen.get(m["task"]) == m["sha256"] for m in models})\n            if not all(info["freeze_manifest"]["matches"].values()):\n                raise SystemExit(f"STOP: checkpoint SHA-256 differs from the C7 frozen portfolio: {info[\'freeze_manifest\'][\'matches\']}")\n        if info["validation"]["all_passed"] or allow_unvalidated:\n            info["forecasts_available"] = True\n        else:\n            for t in RP.TASKS:\n                arrays.pop(f"pred_{t}", None)\n            print("Forecasts NOT installed: CPU inference was not validated against the saved development predictions "\n                  "(add reference/ or rerun with --allow-unvalidated to install them labelled \'not validated\').")\n    else:\n        print("No frozen checkpoints in --source/checkpoints: observations-only assets (the app shows no forecasts).")\n        arrays.update(_obs_indicators(cache, origins))\n    ASSETS.mkdir(parents=True, exist_ok=True)\n    np.savez_compressed(ASSETS / "replay.npz", **arrays)\n    st.to_csv(ASSETS / "stations.csv", index=False)\n    info["seconds"] = round(time.time() - t0, 1)\n    info["files"] = {n: sha256(ASSETS / n) for n in ("replay.npz", "stations.csv")}\n    (ASSETS / "model_info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")\n    if bundle_out:\n        info["bundle_sha256"] = write_bundle(bundle_out)\n        print(f"bundle {bundle_out} sha256 {info[\'bundle_sha256\']}")\n    print(f"assets written to {ASSETS} ({info[\'seconds\']} s); forecasts_available={info[\'forecasts_available\']}")\n    return info\n\n\ndef _obs_indicators(cache, origins):\n    """Indicators without the model pipeline (identical definitions to replay.Replay.indicators)."""\n    from src.architectures import config as AC\n    from src.contract import spec\n    from src.contract.loader import ContractData\n    cd = ContractData(cache)\n    o = np.asarray(origins)\n    ftv = np.asarray(cd.flow_time_valid, bool)\n    rel = np.asarray(cd.reliability[o]).astype(np.uint8)\n    bit = lambda name: ((rel >> spec.REL_BITS[name]) & 1).astype(bool)\n    cls = np.asarray(cd.status_class[o])\n    return dict(net_flow_avail_q=np.stack([ftv[t - AC.LOCAL_BINS:t].mean() for t in o]).astype(np.float32), net_flow_last=ftv[o - 1],\n                st_observed=(cls >= 0) & ~bit("missing"), st_stale=bit("stale"), st_closed=bit("reported_closed") | bit("reported_partial"),\n                st_age_min=np.asarray(cd.age_min[o], np.float32).astype(np.float16), st_class_now=cls.astype(np.int8))\n\n\ndef main(argv=None):\n    ap = argparse.ArgumentParser(description=__doc__.split("\\n")[0])\n    ap.add_argument("--source", required=True, help="directory with app_bundle.zip, or cache/package + checkpoints/ + reference/")\n    ap.add_argument("--days", type=int, default=7, help="replay length in days (origins every 15 min), within August 2025")\n    ap.add_argument("--start", type=int, default=None, help="first origin row (default 26208 = 2025-08-01 00:00 UTC)")\n    ap.add_argument("--allow-unvalidated", action="store_true", help="install forecasts even without a passing validation")\n    ap.add_argument("--bundle-out", default=None, help="also write a verified app_bundle.zip")\n    ap.add_argument("--threads", type=int, default=None)\n    a = ap.parse_args(argv)\n    sys.path.insert(0, str(ROOT))\n    prepare(a.source, a.days, a.start, a.allow_unvalidated, a.bundle_out, a.threads)\n\n\nif __name__ == "__main__":\n    main()\n'}


def closeout_export():
    import csv, hashlib, json, os, shutil, sys, time, zipfile
    from datetime import datetime, timezone
    from pathlib import Path
    os.environ["CUDA_VISIBLE_DEVICES"] = ""                                    # CPU only
    if not os.path.ismount("/content/drive"):
        from google.colab import drive
        try:
            drive.mount("/content/drive", readonly=True)                       # read-only mount where supported
        except TypeError:
            drive.mount("/content/drive")                                      # older Colab: still never written below
    t0 = time.time()
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    MY = Path("/content/drive/MyDrive")
    ROOTS = {"UM-FINAL": MY / "UM-FINAL", "UM-C5": MY / "UM-C5", "UM-C3": MY / "UM-C1-001" / "UM-C3"}
    DRIVE_IN = MY / "UM-C1-001"
    EXP = Path("/content/closeout_export") / ts                                # every output lives here (temporary disk)
    WORK = Path("/content/closeout_work")
    EXP.mkdir(parents=True); WORK.mkdir(exist_ok=True)
    def sha(p):
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for b in iter(lambda: f.read(1 << 24), b""):
                h.update(b)
        return h.hexdigest()
    def free_gb():
        return shutil.disk_usage("/content").free / 2**30
    missing = [k for k, p in ROOTS.items() if not p.is_dir()]
    assert not missing, f"STOP: {missing} not found under {MY}: run this cell in the Google account that ran the campaign"
    for rel, src in APP_FILES.items():
        assert hashlib.sha256(src.encode("utf-8")).hexdigest() == APP_SHA[rel], f"embedded {rel} altered"
    F, C5 = ROOTS["UM-FINAL"], ROOTS["UM-C5"]

    # ---- 1. frozen selection seal (read-only) ------------------------------------------------------------------------------
    sm, fm, smh = F / "c7/selection_manifest.json", F / "c7/freeze_manifest.json", F / "c7/selection_manifest.sha256"
    seal = sha(sm)
    assert seal == SEAL == smh.read_text().strip(), f"STOP: selection seal {seal} != reviewed {SEAL}"
    sel, frz = json.loads(sm.read_text()), json.loads(fm.read_text())
    assert sel.get("freeze_manifest_sha256") == sha(fm), "STOP: freeze manifest does not match the selection manifest"
    print(f"selection seal verified {seal[:16]}...; freeze manifest {sel['freeze_manifest_sha256'][:16]}...")

    # ---- 2. SHA-256 inventory of every file (read-only walk) ----------------------------------------------------------------
    def category(rel):
        r = "/" + rel
        if r.endswith("/final_model.pt"): return "checkpoint"
        if "/ckpt/" in r or r.endswith(("_last.pt", "_best.pt")): return "intermediate_checkpoint"
        if "/predictions/" in r: return "prediction_array"
        if "/targets/" in r: return "target_array"
        if r.startswith("/c7/"): return "c7"
        if r.startswith(("/units/", "/jobs/")): return "unit_or_job"
        if r.endswith((".md", ".csv", ".json", ".txt", ".png", ".pdf", ".ipynb", ".log")): return "record"
        return "other"
    keep = {f"predictions/A3/F4_{t}_s0.npz" for t in ("departures", "arrivals", "status")}
    rows = []
    for name, root in ROOTS.items():
        files = sorted(p for p in root.rglob("*") if p.is_file())
        if name == "UM-C3":
            files = [p for p in files if "/jobs/B09/" in p.as_posix() and "/F4_s0/" in p.as_posix() and p.name == "final_model.pt"]
        for p in files:
            rel = p.relative_to(root).as_posix(); cat = category(rel)
            if name == "UM-FINAL" and rel == "UM-FINAL_package.zip":
                inb, why = False, "package 2 already on the PC (SHA-256 checked below)"
            elif BACKUP_SCOPE == "full" or cat not in ("prediction_array", "target_array", "intermediate_checkpoint") or rel in keep:
                inb, why = True, ""
            else:
                inb, why = False, f"{cat} excluded by scope '{BACKUP_SCOPE}'"
            rows.append(dict(root=name, path=rel, bytes=p.stat().st_size, sha256=sha(p), category=cat, in_backup=inb, excluded_reason=why))
        n = [r for r in rows if r["root"] == name]
        print(f"inventory {name}: {len(n)} files, {sum(r['bytes'] for r in n) / 2**30:.2f} GB "
              f"({sum(r['bytes'] for r in n if r['in_backup']) / 2**30:.2f} GB in backup)")
    have = {(r["root"], r["path"]): r for r in rows}
    need = [("UM-C5", f"jobs/A3/{t}/F4_s0/{n}") for t in ("departures", "arrivals", "status") for n in ("final_model.pt", "config.json", "done.json")]
    need += [("UM-C5", p) for p in sorted(keep)] + [("UM-FINAL", p) for p in ("c7/freeze_manifest.json", "c7/selection_manifest.json",
             "c7/selection_manifest.sha256", "c7/test/TEST_DONE.json")]
    absent = [f"{a}/{b}" for a, b in need if (a, b) not in have]
    stages = {s: sum(1 for r in rows if r["root"] == "UM-FINAL" and r["path"].startswith(("units/" + s, "jobs/" + s, s.lower())))
              for s in ("C5G", "C5R", "C6", "C7")}
    frozen = {e["task"]: e.get("sha256") for e in frz["entries"] if e["model"] == "A3"}
    ck_match = {t: have.get(("UM-C5", f"jobs/A3/{t}/F4_s0/final_model.pt"), {}).get("sha256") == frozen.get(t) for t in frozen}
    print("required artifacts missing:", absent or "none", "| A3 checkpoints match the C7 frozen portfolio:", ck_match,
          "| UM-FINAL files by stage prefix:", stages)
    pkg = F / "UM-FINAL_package.zip"
    assert sha(pkg) == PACKAGE_SHA, "STOP: unexpected UM-FINAL package"

    # ---- 3. archives on /content (never on Drive), each verified -------------------------------------------------------------
    STORE = (".npz", ".npy", ".pt", ".zip", ".png", ".pdf", ".parquet")
    made = []
    def write_zip(zp, members):                                    # members: [(source Path, arcname, expected sha256)]
        with zipfile.ZipFile(zp, "w", allowZip64=True) as z:
            for src, arc, _ in members:
                z.write(src, arc, compress_type=zipfile.ZIP_STORED if arc.endswith(STORE) else zipfile.ZIP_DEFLATED)
        with zipfile.ZipFile(zp) as z:                             # integrity: CRC of every member + member SHA-256 + count
            assert z.testzip() is None and len(z.namelist()) == len(members), f"STOP: ZIP integrity failure {zp.name}"
            for _, arc, h in members:
                if h:
                    d = hashlib.sha256()
                    with z.open(arc) as f:
                        for b in iter(lambda: f.read(1 << 24), b""):
                            d.update(b)
                    assert d.hexdigest() == h, f"STOP: member SHA-256 mismatch {zp.name}:{arc}"
        made.append(zp)
        print(f"  {zp.name}: {len(members)} files, {zp.stat().st_size / 2**20:.1f} MB, CRC + SHA-256 verified")
    # (a) frozen manifests + every checkpoint named by the C7 freeze manifest + A3 checkpoints/configs (small, downloaded first)
    mem = [(p, f"UM-FINAL/c7/{p.name}", sha(p)) for p in (sm, smh, fm)]
    for e in frz["entries"] + frz.get("comparator_checkpoints", []):
        ck = Path(e.get("checkpoint") or "")
        if ck.is_file():
            mem.append((ck, "freeze_checkpoints/" + ck.as_posix().split("/MyDrive/", 1)[-1], e.get("sha256") or sha(ck)))
    for t in ("departures", "arrivals", "status"):
        for n in ("final_model.pt", "config.json", "done.json"):
            p = C5 / "jobs/A3" / t / "F4_s0" / n
            if p.is_file():
                mem.append((p, f"checkpoints/A3/{t}/F4_s0/{n}", have[("UM-C5", f"jobs/A3/{t}/F4_s0/{n}")]["sha256"]))
    write_zip(EXP / f"UM-CLOSEOUT_frozen_manifests_checkpoints_{ts}.zip", list({a: (s, a, h) for s, a, h in mem}.values()))
    # (b) the app bundle (CPU replay, validated)
    if not absent:
        proj = WORK / "proj"
        shutil.rmtree(proj, ignore_errors=True); zipfile.ZipFile(pkg).extractall(proj)
        for rel, src in APP_FILES.items():
            (proj / rel).parent.mkdir(parents=True, exist_ok=True); (proj / rel).write_text(src, encoding="utf-8")
        cache = Path("/content/cache")
        if not (cache / "manifest.json").exists():
            assert free_gb() > 4, "STOP: not enough /content disk for the cache copy"
            shutil.copytree(DRIVE_IN / "c1_cache", cache, dirs_exist_ok=True)            # read from Drive, written to /content
        srcd = WORK / "src"; shutil.rmtree(srcd, ignore_errors=True); srcd.mkdir()
        (srcd / "cache").symlink_to(cache, target_is_directory=True)
        (srcd / "selected_stations_1200.csv").write_bytes(zipfile.ZipFile(DRIVE_IN / "urban_mobility_1200.zip").read("selected_stations_1200.csv"))
        for t in ("departures", "arrivals", "status"):
            d = srcd / "checkpoints/A3" / t / "F4_s0"; d.mkdir(parents=True)
            for n in ("final_model.pt", "config.json", "done.json"):
                shutil.copy2(C5 / "jobs/A3" / t / "F4_s0" / n, d / n)
            r = srcd / "reference/predictions/A3"; r.mkdir(parents=True, exist_ok=True)
            shutil.copy2(C5 / f"predictions/A3/F4_{t}_s0.npz", r)
        shutil.copy2(fm, srcd / "freeze_manifest.json")
        for m in [m for m in sys.modules if m in ("src", "app") or m.startswith(("src.", "app."))]:
            del sys.modules[m]
        sys.path.insert(0, str(proj))
        from app import prepare as PRP
        info = PRP.prepare(srcd, days=REPLAY_DAYS, bundle_out=EXP / "app_bundle.zip")
        made.append(EXP / "app_bundle.zip")
        print("app bundle:", json.dumps(dict(validation=info.get("validation"), forecasts=info["forecasts_available"],
                                             freeze=info.get("freeze_manifest")), default=str)[:1500])
    # (c) backup parts per root, <= PART_GB each (C5G / C5R / C6 / C7 units, decisions, reports live under UM-FINAL)
    for name, root in ROOTS.items():
        sel_rows = [r for r in rows if r["root"] == name and r["in_backup"]]
        parts, cur, size = [], [], 0
        for r in sel_rows:
            if cur and size + r["bytes"] > PART_GB * 2**30:
                parts.append(cur); cur, size = [], 0
            cur.append(r); size += r["bytes"]
        if cur:
            parts.append(cur)
        need_gb = sum(r["bytes"] for r in sel_rows) / 2**30
        assert free_gb() > need_gb + 1, f"STOP: /content has {free_gb():.1f} GB free, {name} needs {need_gb:.1f} GB (use smaller scope)"
        for i, part in enumerate(parts, 1):
            write_zip(EXP / f"{name}_{BACKUP_SCOPE}_{ts}_part{i:02d}of{len(parts):02d}.zip", [(root / r["path"], r["path"], r["sha256"]) for r in part])

    # ---- 4. records + checksums ----------------------------------------------------------------------------------------------
    with open(EXP / "inventory.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    summ = dict(utc=ts, scope=BACKUP_SCOPE, part_gb=PART_GB, seal=seal, freeze_manifest_sha256=sel["freeze_manifest_sha256"],
                files=len(rows), bytes=sum(r["bytes"] for r in rows), stage_files=stages, missing_required=absent,
                a3_checkpoints_match_freeze=ck_match, archives={p.name: dict(sha256=sha(p), bytes=p.stat().st_size) for p in made},
                drive_written=False, gpu_used=False, seconds=round(time.time() - t0), app_files=APP_SHA,
                note="Drive read-only; development-month replay only; no official validation/test rows read by the app bundle")
    (EXP / "CLOSEOUT_EXPORT.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    files = sorted(p for p in EXP.iterdir() if p.is_file())
    (EXP / "SHA256SUMS.txt").write_text("".join(f"{sha(p)}  {p.name}\n" for p in files), encoding="utf-8")
    print(f"export ready in {summ['seconds']} s: {EXP} ({sum(p.stat().st_size for p in files) / 2**30:.2f} GB)")
    if DOWNLOAD:                                                   # small, critical files first; backups last
        from google.colab import files as colab_files
        order = sorted(EXP.iterdir(), key=lambda p: (p.stat().st_size > 50 * 2**20, p.name))
        for p in order:
            print("downloading", p.name, f"{p.stat().st_size / 2**20:.1f} MB")
            colab_files.download(str(p))
    return summ


SUMMARY = closeout_export()
