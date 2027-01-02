"""UM-C3B registry and frozen diagnostic settings (tasks/UM-C3B.md). Declared before any C3B result exists.

Same contract as C3 (src/baselines/config.py): inputs x (B, N, L=96, F=32) and ctx (B, N, 44) from baselines.data.neural_inputs,
direct four-horizon outputs (h = 1, 2, 4, 12 steps = 15, 30, 60, 180 min), masked Poisson NLL in float32, effective batch 16
origins, Adam 1e-3, gradient clip 1.0, fp16 autocast with GradScaler. Diagnostic protocol (no refit): train on the fold's inner
window [0, E-1344), select the epoch on the purged 14-day inner holdout [E-1344, E), evaluate the selected checkpoint on the
outer month of F1 and F3, all 1,200 stations, full eligible population.
"""

import hashlib
from pathlib import Path

from ..baselines import config as BC

VERSION = "UM-C3B-stgnn-v1"
C3_CODE_HASH = "28ed78a8cd35b7d2"     # UM-C3-package-3: C3B must not change it (completed C3 job keys depend on it)
TASKS = ("arrivals", "departures")
FOLDS = ("F1", "F3")

REFERENCES = {
    "B13": dict(paper="Yu, Yin, Zhu (2018). Spatio-Temporal Graph Convolutional Networks: A Deep Learning Framework for Traffic "
                      "Forecasting. IJCAI 2018, pp. 3634-3640. arXiv:1709.04875",
                code="https://github.com/VeritasYin/STGCN_IJCAI-18 (official TensorFlow)"),
    "B14": dict(paper="Wu, Pan, Long, Jiang, Zhang (2019). Graph WaveNet for Deep Spatial-Temporal Graph Modeling. IJCAI 2019, "
                      "pp. 1907-1913. arXiv:1906.00121",
                code="https://github.com/nnzhan/Graph-WaveNet (official PyTorch)"),
    "B15": dict(paper="Bai, Yao, Li, Wang, Wang (2020). Adaptive Graph Convolutional Recurrent Network for Traffic Forecasting. "
                      "NeurIPS 2020. arXiv:2007.02842",
                code="https://github.com/LeiBAI/AGCRN (official PyTorch)"),
}

TRAIN = dict(BC.TRAIN, max_epochs=5, patience=2)      # effective batch 16, lr 1e-3, clip 1.0, fp16 AMP: identical to C3 B09

MODELS = {
    "B13": dict(name="STGCN (fixed geographic graph, Chebyshev K=3)", arch="stgcn", lookback=96, kt=3, ks=3,
                blocks=((64, 16, 64), (64, 16, 64)), prop="dense", graph="distance"),
    "B14": dict(name="Graph WaveNet (fixed transition + adaptive adjacency)", arch="gwn", lookback=96, residual=32, dilation_ch=32,
                skip=64, end=128, kernel=2, dilations=(1, 2, 4, 8, 16, 32, 32), order=2, emb=10, prop="dense", graph="distance"),
    "B15": dict(name="AGCRN (node-adaptive parameters, adaptive graph, 1 layer)", arch="agcrn", lookback=96, hidden=32, emb=10,
                cheb_k=2),
}

# Deviations from the papers / official code, recorded with every job and in the handoff.
DEVIATIONS = {
    "common": [
        "Input window 96 steps (24 h) and 32 C3 input channels for all three models, identical to the B09 GRU comparator "
        "(papers: 12 steps of speed/flow).",
        "Direct four-horizon output through the C3 head (MLP on the final representation + static and target-calendar context), "
        "identical to B09; the papers use a 1x1 convolution / fully connected output over 12 consecutive horizons.",
        "Masked Poisson NLL on counts (C3 loss contract); the papers use MAE / L1 or L2 on normalised speeds.",
        "Effective batch 16 origins x 1,200 stations, Adam 1e-3, no weight decay, gradient clip 1.0, fp16 autocast: the C3 settings, "
        "not the paper settings (batch 50/64, lr schedules).",
        "No dropout (C3 portfolio has none; keeps gradient accumulation exactly equivalent across micro-batch sizes).",
        "Diagnostic protocol: at most 5 inner epochs, patience 2, no refit, checkpoint selected on the inner holdout only.",
    ],
    "B13": [
        "Two ST-Conv blocks (64, 16, 64) as in the paper; Kt = 3, Ks = 3 Chebyshev on the C0 static distance kNN Gaussian graph "
        "(symmetric, 10-17 neighbours) with exact lambda_max; temporal output layer (kernel 88, GLU) + layer norm, then the C3 head "
        "replaces the paper's sigmoid 1x1 convolution + fully connected layer.",
        "Graph propagation as a dense (N x N) matrix product on tensor cores by default; an exact sparse neighbour-gather "
        "implementation is profiled as the alternative (prop='sparse'). Both compute the same operator.",
    ],
    "B14": [
        "One stack of 7 gated dilated layers, kernel 2, dilations (1, 2, 4, 8, 16, 32, 32): receptive field 96 = window, so the "
        "representation of the last step sees the whole window (paper: 4 blocks x (1, 2), receptive field 13 for 12 inputs).",
        "Residual / dilation 32, skip 64, end 128 channels (paper 32 / 32 / 256 / 512): compact as required by the brief.",
        "The C0 distance graph is symmetric, so the forward and backward transition matrices are identical: one fixed support "
        "D^-1 A plus the adaptive support softmax(relu(E1 E2^T)), diffusion order 2 (paper: two transition supports + adaptive).",
        "The last layer's graph convolution and residual branch are not computed: their output is unused in the official code "
        "(only the skip sum feeds the output), so outputs are identical and the dead parameters are absent.",
        "LayerNorm over channels instead of BatchNorm2d (batch statistics would depend on the memory-dependent micro-batch size).",
        "Node embeddings dimension 10, initialised N(0, 1) as in the official code; dense adaptive adjacency, no top-k sparsification.",
        "Fixed transition support propagated densely by default; prop='sparse' is the exact neighbour-gather alternative (profiled).",
        "Diffusion follows the paper's equation (P x, A x: row i aggregates over j); the official code's einsum aggregates with the "
        "transposed matrices.",
    ],
    "B15": [
        "One AGCRN layer, hidden 32, embedding 10, Chebyshev order 2 (supports I and softmax(relu(E E^T))) (paper: 2 layers, "
        "hidden 64, embedding 10 for PEMS04).",
        "Node-specific weights and the adaptive support are generated once per forward pass and reused at every recurrent step "
        "(mathematically identical to recomputing them per step; never cached across optimizer updates).",
        "Output from the last hidden state through the C3 head (paper: 1x1 convolution over the last hidden state).",
    ],
}

CODE_FILES = ("src/stgnn/*.py",) + BC.CODE_FILES


def model_config(mid, settings=None):
    s = settings or {}
    c = dict(MODELS[mid], id=mid, version=VERSION, family="stgnn", train=dict(TRAIN))
    c["train"].update(max_epochs=s.get("max_epochs", TRAIN["max_epochs"]), patience=s.get("patience", TRAIN["patience"]))
    if mid == "B13" and s.get("stgcn_prop"):
        c["prop"] = s["stgcn_prop"]
    if mid == "B14" and s.get("gwn_prop"):
        c["prop"] = s["gwn_prop"]                    # fixed transition support only; the adaptive support is always dense
    return c


def code_hash(root=None):
    root = Path(root) if root else Path(__file__).resolve().parents[2]
    h = hashlib.sha256()
    for pat in CODE_FILES:
        for p in sorted(root.glob(pat)):
            h.update(p.relative_to(root).as_posix().encode()); h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]
