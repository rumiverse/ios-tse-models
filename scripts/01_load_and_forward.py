"""Load TD-SpeakerBeam pretrained model and run a forward pass on bundled example audio.

Verifies that the PyTorch model loads and produces sane output before any export work.
"""
import sys
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1] / "speakerbeam"
sys.path.insert(0, str(REPO / "src"))

import torch
import soundfile as sf
import numpy as np
import yaml

from models.td_speakerbeam import TimeDomainSpeakerBeam

EXAMPLE = REPO / "example"
CFG = yaml.safe_load((EXAMPLE / "conf.yml").read_text())

model_kwargs = dict(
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
print("Building model with config:")
for k, v in model_kwargs.items():
    print(f"  {k}: {v}")

model = TimeDomainSpeakerBeam(**model_kwargs)
ckpt = torch.load(EXAMPLE / "model.pth", map_location="cpu", weights_only=False)
print(f"\nCheckpoint type: {type(ckpt).__name__}")
if isinstance(ckpt, dict):
    print(f"Checkpoint keys: {list(ckpt.keys())[:10]}")

# The example/model.pth is a raw state dict
state = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
missing, unexpected = model.load_state_dict(state, strict=False)
print(f"\nMissing: {len(missing)} / Unexpected: {len(unexpected)}")
if missing:
    print(" first missing:", missing[:3])
if unexpected:
    print(" first unexpected:", unexpected[:3])

model.eval()
n_params = sum(p.numel() for p in model.parameters())
print(f"\nTotal parameters: {n_params:,} ({n_params * 4 / 1e6:.1f} MB FP32)")

# Load example mixture + enrollment audio
mix, sr_mix = sf.read(EXAMPLE / "mixture.wav")
enroll, sr_enr = sf.read(EXAMPLE / "enrollment.wav")
source, sr_src = sf.read(EXAMPLE / "source.wav")
print(f"\nMixture: shape={mix.shape}, sr={sr_mix}, dur={len(mix)/sr_mix:.2f}s")
print(f"Enrollment: shape={enroll.shape}, sr={sr_enr}, dur={len(enroll)/sr_enr:.2f}s")
print(f"Source (truth): shape={source.shape}, sr={sr_src}, dur={len(source)/sr_src:.2f}s")

mix_t = torch.from_numpy(mix.astype(np.float32)).unsqueeze(0)
enroll_t = torch.from_numpy(enroll.astype(np.float32)).unsqueeze(0)
src_t = torch.from_numpy(source.astype(np.float32)).unsqueeze(0)

with torch.no_grad():
    est = model(mix_t, enroll_t)
print(f"\nOutput shape: {est.shape}")
print(f"Output range: [{est.min().item():.4f}, {est.max().item():.4f}]")

# Sanity: compute SI-SDR vs source (higher = better extraction)
def si_sdr(est, ref, eps=1e-8):
    est, ref = est.squeeze(), ref.squeeze()
    s = (est * ref).sum() / (ref.pow(2).sum() + eps) * ref
    n = est - s
    return 10 * torch.log10(s.pow(2).sum() / (n.pow(2).sum() + eps) + eps)

# Trim to min length
m = min(est.shape[-1], src_t.shape[-1])
sisdr = si_sdr(est[..., :m], src_t[..., :m])
print(f"\nSI-SDR (est vs ref source): {sisdr.item():.2f} dB")

# Quick baseline: SI-SDR of the unprocessed mixture vs source
m2 = min(mix_t.shape[-1], src_t.shape[-1])
sisdr_mix = si_sdr(mix_t[..., :m2], src_t[..., :m2])
print(f"SI-SDR (mixture vs ref source, baseline): {sisdr_mix.item():.2f} dB")
print(f"Improvement: {sisdr.item() - sisdr_mix.item():.2f} dB")

# Save the extracted output for ear-test
out = est.squeeze().cpu().numpy()
out_path = Path(__file__).parent.parent / "out_pytorch.wav"
sf.write(out_path, out, sr_mix)
print(f"\nWrote {out_path}")
