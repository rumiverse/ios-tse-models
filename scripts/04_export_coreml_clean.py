"""CoreML conversion v2 — replace asteroid Encoder/Decoder with plain Conv1d/ConvTranspose1d.

The asteroid wrappers use `multishape_conv1d` which has shape-dependent control flow
that confuses coremltools. For FreeFB the pre/post hooks are identity, so a direct
nn.Conv1d / nn.ConvTranspose1d with the same weights is equivalent.
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1] / "speakerbeam"
sys.path.insert(0, str(REPO / "src"))

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
import numpy as np
import coremltools as ct

# --- Patch asteroid norms to remove dynamic-shape control flow before model import. ---
# _glob_norm uses len(x.shape) which becomes an unsupported torchscript len op.
# Our extractor always sees (B, C, T) tensors, so we normalize over dims (1, 2) explicitly.
import asteroid.masknn.norms as _aster_norms


def _glob_norm_static(x, eps: float = 1e-8):
    # x: (B, C, T). Mean/var over (C, T).
    mean = x.mean(dim=(1, 2), keepdim=True)
    var = x.var(dim=(1, 2), keepdim=True, unbiased=False)
    return (x - mean) / torch.sqrt(var + eps)


def _glob_ln_forward(self, x, EPS: float = 1e-8):
    normed = _glob_norm_static(x, eps=EPS)
    return self.apply_gain_and_bias(normed)


_aster_norms.GlobLN.forward = _glob_ln_forward
_aster_norms._glob_norm = _glob_norm_static
# -------------------------------------------------------------------------------

from models.td_speakerbeam import TimeDomainSpeakerBeam

EXAMPLE = REPO / "example"
CFG = yaml.safe_load((EXAMPLE / "conf.yml").read_text())
OUT = Path(__file__).resolve().parents[1] / "exports"
OUT.mkdir(exist_ok=True)


def build_model():
    m = TimeDomainSpeakerBeam(
        i_adapt_layer=CFG["enroll"]["i_adapt_layer"],
        adapt_layer_type=CFG["enroll"]["adapt_layer_type"],
        adapt_enroll_dim=CFG["enroll"]["adapt_enroll_dim"],
        n_blocks=CFG["masknet"]["n_blocks"],
        n_repeats=CFG["masknet"]["n_repeats"],
        bn_chan=CFG["masknet"]["bn_chan"],
        hid_chan=CFG["masknet"]["hid_chan"],
        skip_chan=CFG["masknet"]["skip_chan"],
        mask_act=CFG["masknet"]["mask_act"],
        kernel_size=CFG["filterbank"]["kernel_size"],
        n_filters=CFG["filterbank"]["n_filters"],
        stride=CFG["filterbank"]["stride"],
        sample_rate=CFG["data"]["sample_rate"],
    )
    ckpt = torch.load(EXAMPLE / "model.pth", map_location="cpu", weights_only=False)
    m.load_state_dict(ckpt["state_dict"])
    return m.eval()


class CleanFreeEnc(nn.Module):
    """Direct nn.Conv1d replacement for asteroid Encoder(FreeFB)."""
    def __init__(self, ast_enc):
        super().__init__()
        K = CFG["filterbank"]["kernel_size"]
        N = CFG["filterbank"]["n_filters"]
        S = CFG["filterbank"]["stride"]
        self.conv = nn.Conv1d(1, N, kernel_size=K, stride=S, bias=False)
        with torch.no_grad():
            self.conv.weight.copy_(ast_enc.get_filters())

    def forward(self, x):
        # x: (B, 1, T)
        return self.conv(x)


class CleanFreeDec(nn.Module):
    """Direct nn.ConvTranspose1d replacement for asteroid Decoder(FreeFB)."""
    def __init__(self, ast_dec):
        super().__init__()
        K = CFG["filterbank"]["kernel_size"]
        N = CFG["filterbank"]["n_filters"]
        S = CFG["filterbank"]["stride"]
        self.deconv = nn.ConvTranspose1d(N, 1, kernel_size=K, stride=S, bias=False)
        with torch.no_grad():
            self.deconv.weight.copy_(ast_dec.get_filters())

    def forward(self, x):
        # x: (B, F, frames)
        return self.deconv(x)


class AuxEncoder(nn.Module):
    """Enrollment (B, T) -> embedding (B, 256). Uses clean conv1d, then auxiliary TCN."""
    def __init__(self, base):
        super().__init__()
        # auxiliary = [Lambda(unsqueeze), enc_aux, TDConvNet, Lambda(mean), Lambda(squeeze)]
        self.enc = CleanFreeEnc(base.auxiliary[1])
        self.tcn = base.auxiliary[2]

    def forward(self, enrollment):
        # enrollment: (B, T) -> (B, 1, T) -> (B, 512, T') -> tcn -> (B, 1, 256, T') -> mean -> (B, 256)
        x = enrollment.unsqueeze(1)
        tf = self.enc(x)
        emb_seq = self.tcn(tf)            # (B, 1, 256, T')
        emb_seq = emb_seq.squeeze(1)       # (B, 256, T')
        return emb_seq.mean(dim=-1)        # (B, 256)


class Extractor(nn.Module):
    """(mixture (B, T), embedding (B, 256)) -> cleaned (B, 1, T)."""
    def __init__(self, base):
        super().__init__()
        self.enc = CleanFreeEnc(base.encoder)
        self.masker = base.masker
        self.dec = CleanFreeDec(base.decoder)

    def forward(self, mixture, embedding):
        x = mixture.unsqueeze(1)            # (B, 1, T)
        tf = self.enc(x)                    # (B, 512, frames)
        mask = self.masker(tf, embedding)   # (B, 1, 512, frames)
        masked = mask.squeeze(1) * tf       # (B, 512, frames)
        out = self.dec(masked)              # (B, 1, T_out)
        return out


CHUNK_SEC = 1.0
SR = 8000
CHUNK = int(CHUNK_SEC * SR)
ENROLL_SEC = 3.0
ENROLL = int(ENROLL_SEC * SR)

base = build_model()
aux = AuxEncoder(base).eval()
extractor = Extractor(base).eval()

mix = torch.randn(1, CHUNK)
enroll = torch.randn(1, ENROLL)
with torch.no_grad():
    # Reference output via the ORIGINAL (asteroid-wrapped) full model
    ref_full = base(mix, enroll)
    # Output via the clean replacements
    emb_clean = aux(enroll)
    out_clean = extractor(mix, emb_clean)

print(f"Original full-model output shape: {ref_full.shape}")
print(f"Clean extractor output shape: {out_clean.shape}")
m = min(ref_full.shape[-1], out_clean.shape[-1])
diff = (ref_full[..., :m] - out_clean[..., :m]).abs().max().item()
print(f"Max abs diff (original vs clean): {diff:.4e}")
print(f"Output range: [{ref_full.min():.2f}, {ref_full.max():.2f}]")

print("\nTracing clean modules...")
traced_aux = torch.jit.trace(aux, (enroll,), strict=False)
traced_ext = torch.jit.trace(extractor, (mix, emb_clean), strict=False)

print("\n=== Converting AuxEncoder to CoreML ===")
mlmodel_aux = ct.convert(
    traced_aux,
    inputs=[ct.TensorType(name="enrollment", shape=(1, ENROLL))],
    outputs=[ct.TensorType(name="embedding")],
    convert_to="mlprogram",
    compute_precision=ct.precision.FLOAT32,
    compute_units=ct.ComputeUnit.ALL,
    minimum_deployment_target=ct.target.iOS17,
)
mlmodel_aux.save(str(OUT / "aux_encoder.mlpackage"))
print("OK aux_encoder.mlpackage")

print("\n=== Converting Extractor to CoreML ===")
mlmodel_ext = ct.convert(
    traced_ext,
    inputs=[
        ct.TensorType(name="mixture", shape=(1, CHUNK)),
        ct.TensorType(name="embedding", shape=(1, 256)),
    ],
    outputs=[ct.TensorType(name="cleaned")],
    convert_to="mlprogram",
    compute_precision=ct.precision.FLOAT32,
    compute_units=ct.ComputeUnit.ALL,
    minimum_deployment_target=ct.target.iOS17,
)
mlmodel_ext.save(str(OUT / "extractor.mlpackage"))
print("OK extractor.mlpackage")

print("\n=== CoreML parity check (CPU) ===")
mlmodel_aux_cpu = ct.models.MLModel(str(OUT / "aux_encoder.mlpackage"), compute_units=ct.ComputeUnit.CPU_ONLY)
mlmodel_ext_cpu = ct.models.MLModel(str(OUT / "extractor.mlpackage"), compute_units=ct.ComputeUnit.CPU_ONLY)

emb_cm = list(mlmodel_aux_cpu.predict({"enrollment": enroll.numpy().astype(np.float32)}).values())[0]
out_cm = list(mlmodel_ext_cpu.predict({"mixture": mix.numpy().astype(np.float32), "embedding": emb_cm.astype(np.float32)}).values())[0]

emb_diff = np.abs(emb_clean.numpy() - emb_cm).max()
emb_rel = emb_diff / (np.abs(emb_clean.numpy()).max() + 1e-12)
out_diff = np.abs(out_clean.numpy() - out_cm).max()
out_rel = out_diff / (np.abs(out_clean.numpy()).max() + 1e-12)
print(f"Emb max abs diff:    {emb_diff:.4e}  ({emb_rel*100:.3f}% of peak)")
print(f"Output max abs diff: {out_diff:.4e}  ({out_rel*100:.3f}% of peak)")

import subprocess
print("\n=== File sizes ===")
print(subprocess.check_output(["du", "-sh",
    str(OUT / "aux_encoder.mlpackage"),
    str(OUT / "extractor.mlpackage")]).decode())
