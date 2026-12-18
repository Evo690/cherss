"""PyTorch-side helpers shared by finetune.py / evaluate.py / export_onnx.py."""
from __future__ import annotations

import contextlib
import glob
import os
from importlib.resources import as_file, files

import numpy as np
import torch
import torch.nn.functional as F

from common import ELO_END, ELO_START, ELO_STEP, N_ELO_CATEGORIES, N_MOVES


# --------------------------------------------------------------------------- #
# Devices: CUDA GPU, TPU (torch_xla), Apple MPS or plain CPU
# --------------------------------------------------------------------------- #
def get_device(name: str = "auto"):
    """-> (torch.device, kind) with kind in {'cuda','xla','mps','cpu'}."""
    kind = name
    if name == "auto":
        if torch.cuda.is_available():
            kind = "cuda"
        elif os.environ.get("PJRT_DEVICE") == "TPU" or glob.glob("/dev/accel*"):
            kind = "xla"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            kind = "mps"
        else:
            kind = "cpu"
    if kind == "xla":
        import torch_xla.core.xla_model as xm  # type: ignore

        return xm.xla_device(), "xla"
    return torch.device(kind), kind


def sync(kind: str) -> None:
    """Flush the lazy XLA graph (no-op elsewhere)."""
    if kind != "xla":
        return
    try:
        import torch_xla  # type: ignore

        torch_xla.sync()
    except Exception:
        import torch_xla.core.xla_model as xm  # type: ignore

        xm.mark_step()


def autocast_ctx(kind: str, enabled: bool = True):
    if not enabled:
        return contextlib.nullcontext(), None
    if kind == "cuda":
        major = torch.cuda.get_device_capability()[0]
        if major >= 8:  # Ampere+: native bf16, no loss scaling needed
            return torch.autocast("cuda", dtype=torch.bfloat16), None
        return torch.autocast("cuda", dtype=torch.float16), torch.amp.GradScaler("cuda")  # T4 etc.
    if kind == "xla":
        return torch.autocast("xla", dtype=torch.bfloat16), None
    return contextlib.nullcontext(), None


# --------------------------------------------------------------------------- #
# Maia-2 model construction / loading
# --------------------------------------------------------------------------- #
def build_maia2():
    """Empty Maia-2 network with the official architecture config."""
    from maia2.main import MAIA2Model
    from maia2.utils import create_elo_dict, parse_args

    with as_file(files("maia2.configs").joinpath("maia2-training.yaml")) as p:
        cfg = parse_args(p)
    return MAIA2Model(N_MOVES, create_elo_dict(), cfg)


def _strip_module(sd):
    return {k.removeprefix("module."): v for k, v in sd.items()}


def load_base(base: str = "blitz", base_checkpoint: str | None = None, save_root: str = "models"):
    """Official pretrained Maia-2 ('blitz' or 'rapid'), or a local .pt file."""
    if base_checkpoint:
        model = build_maia2()
        ck = torch.load(base_checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(_strip_module(ck.get("model_state_dict", ck)))
        return model
    from maia2 import model as maia_model

    return maia_model.from_pretrained(type=base, device="cpu", save_root=save_root)


def load_finetuned(path: str):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = build_maia2()
    model.load_state_dict(_strip_module(ck["model_state_dict"]))
    return model, ck


def n_params(model) -> int:
    return sum(p.numel() for p in model.parameters())


# --------------------------------------------------------------------------- #
# Batches / masking / evaluation
# --------------------------------------------------------------------------- #
def elo_categories(elo: np.ndarray, shift: int) -> np.ndarray:
    e = elo.astype(np.int64) + shift
    cat = 1 + (e - ELO_START) // ELO_STEP
    cat = np.where(e < ELO_START, 0, cat)
    cat = np.where(e >= ELO_END, N_ELO_CATEGORIES - 1, cat)
    return cat.astype(np.int64)


def legal_mask(legal_idx: torch.Tensor) -> torch.Tensor:
    """(B,256) padded move indices (-1 = pad)  ->  (B,N_MOVES) bool."""
    b = legal_idx.shape[0]
    mask = torch.zeros(b, N_MOVES + 1, dtype=torch.bool, device=legal_idx.device)
    idx = torch.where(legal_idx < 0, torch.full_like(legal_idx, N_MOVES), legal_idx)
    mask.scatter_(1, idx, True)
    return mask[:, :N_MOVES]


def to_batch(data: dict, idx, device, elo_shift: int):
    t = lambda a, dt: torch.from_numpy(np.ascontiguousarray(a)).to(device=device, dtype=dt)  # noqa: E731
    return dict(
        boards=t(data["planes"][idx], torch.float32),
        move=t(data["move"][idx], torch.int64),
        elo_self=t(elo_categories(data["elo_self"][idx], elo_shift), torch.int64),
        elo_oppo=t(elo_categories(data["elo_oppo"][idx], elo_shift), torch.int64),
        legal=t(data["legal"][idx], torch.int64),
        value=t(data["value"][idx], torch.float32),
    )


def masked_logits(logits: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
    return logits.float().masked_fill(~legal_mask(legal), -1e9)


@torch.no_grad()
def evaluate_model(model, data: dict, device, kind: str, elo_shift: int, batch_size: int = 256, amp: bool = False,
                   details: bool = False, elo_override: tuple[int, int] | None = None):
    """Move-prediction metrics over a split. `details=True` also returns per-sample arrays."""
    model.eval()
    n = len(data["move"])
    ranks, nlls = [], []
    ctx, _ = autocast_ctx(kind, amp)
    for s in range(0, n, batch_size):
        idx = np.arange(s, min(s + batch_size, n))
        b = to_batch(data, idx, device, elo_shift)
        if elo_override is not None:
            b["elo_self"] = torch.full_like(b["elo_self"], int(elo_override[0]))
            b["elo_oppo"] = torch.full_like(b["elo_oppo"], int(elo_override[1]))
        with ctx:
            logits, _, _ = model(b["boards"], b["elo_self"], b["elo_oppo"])
        lg = masked_logits(logits, b["legal"])
        true_logit = lg.gather(1, b["move"][:, None])
        rank = (lg > true_logit).sum(1) + 1
        nll = -(true_logit.squeeze(1) - torch.logsumexp(lg, dim=1))
        ranks.append(rank.cpu())
        nlls.append(nll.cpu())
        sync(kind)
    rank = torch.cat(ranks).numpy()
    nll = torch.cat(nlls).numpy()
    out = dict(
        n=int(n),
        top1=float((rank <= 1).mean()),
        top3=float((rank <= 3).mean()),
        top5=float((rank <= 5).mean()),
        nll=float(nll.mean()),
        perplexity=float(np.exp(nll.mean())),
    )
    if details:
        out["rank"], out["nll_each"] = rank, nll
    return out


@torch.no_grad()
def policy_probs(model, data: dict, idx, device, elo_shift: int, temperature: float = 1.0):
    """Masked softmax probabilities (B, N_MOVES) as a CPU float32 tensor."""
    model.eval()
    b = to_batch(data, idx, device, elo_shift)
    logits, _, _ = model(b["boards"], b["elo_self"], b["elo_oppo"])
    lg = masked_logits(logits, b["legal"]) / max(temperature, 1e-4)
    return F.softmax(lg, dim=1).cpu()
