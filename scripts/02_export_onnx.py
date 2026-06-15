"""Attempt to export TD-SpeakerBeam to ONNX.

Strategy: split the model into TWO exports.
  1. aux_encoder: enrollment_audio -> 256-dim embedding (run once offline)
  2. extractor:   (mixture_audio, embedding) -> cleaned_audio (run per chunk)

This mirrors the deployment pattern: enroll once, extract per chunk.
For the spike we use fixed shapes (chunk size = 1 s @ 8 kHz, enrollment = 3 s @ 8 kHz).
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1] / "speakerbeam"
sys.path.insert(0, str(REPO / "src"))

import torch
import torch.nn as nn
import yaml
from models.td_speakerbeam import TimeDomainSpeakerBeam

EXAMPLE = REPO / "example"
CFG = yaml.safe_load((EXAMPLE / "conf.yml").read_text())
OUT = Path(__file__).resolve().parents[1] / "exports"
OUT.mkdir(exist_ok=True)

model = TimeDomainSpeakerBeam(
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
model.load_state_dict(ckpt["state_dict"])
model.eval()


class AuxEncoder(nn.Module):
    """Enrollment audio -> 256-dim speaker embedding."""
    def __init__(self, base):
        super().__init__()
        self.auxiliary = base.auxiliary

    def forward(self, enrollment):
        # enrollment: (B, T) -> (B, embed_dim)
        return self.auxiliary(enrollment)


class Extractor(nn.Module):
    """(mixture_audio, precomputed_embedding) -> cleaned audio.

    Avoids the wrapper layers that complicate tracing (squeeze/unsqueeze).
    """
    def __init__(self, base):
        super().__init__()
        self.encoder = base.encoder
        self.masker = base.masker
        self.decoder = base.decoder
        self.encoder_activation = base.encoder_activation

    def forward(self, mixture, embedding):
        # mixture: (B, T) -> (B, 1, T)
        x = mixture.unsqueeze(1)
        tf_rep = self.encoder(x)
        if self.encoder_activation is not None:
            tf_rep = self.encoder_activation(tf_rep)
        est_masks = self.masker(tf_rep, embedding)
        # est_masks: (B, 1, F, frames). Apply: (B, F, frames) * (B, F, frames)
        masked = est_masks.squeeze(1) * tf_rep
        decoded = self.decoder(masked)
        return decoded


CHUNK_SEC = 1.0
SR = 8000
CHUNK = int(CHUNK_SEC * SR)
ENROLL_SEC = 3.0
ENROLL = int(ENROLL_SEC * SR)
EMBED_DIM = CFG["enroll"]["adapt_enroll_dim"] * 2  # 256 for mul + skip

aux = AuxEncoder(model).eval()
extractor = Extractor(model).eval()

# Smoke test
mix = torch.randn(1, CHUNK)
enroll = torch.randn(1, ENROLL)
with torch.no_grad():
    emb = aux(enroll)
    out = extractor(mix, emb)
print(f"Aux: in {tuple(enroll.shape)} -> embedding {tuple(emb.shape)}")
print(f"Extractor: in mix {tuple(mix.shape)} + emb {tuple(emb.shape)} -> {tuple(out.shape)}")

print("\n=== Exporting AuxEncoder to ONNX ===")
try:
    torch.onnx.export(
        aux,
        (enroll,),
        OUT / "aux_encoder.onnx",
        input_names=["enrollment"],
        output_names=["embedding"],
        opset_version=17,
        dynamo=False,
    )
    print("OK aux_encoder.onnx")
except Exception as e:
    print(f"FAIL aux export: {type(e).__name__}: {e}")

print("\n=== Exporting Extractor to ONNX ===")
try:
    torch.onnx.export(
        extractor,
        (mix, emb),
        OUT / "extractor.onnx",
        input_names=["mixture", "embedding"],
        output_names=["cleaned"],
        opset_version=17,
        dynamo=False,
    )
    print("OK extractor.onnx")
except Exception as e:
    print(f"FAIL extractor export: {type(e).__name__}: {e}")

# Numerical parity: ONNX runtime vs PyTorch
print("\n=== Numerical parity check (ONNX vs PyTorch) ===")
import numpy as np
import onnxruntime as ort
sess_aux = ort.InferenceSession(str(OUT / "aux_encoder.onnx"))
sess_ext = ort.InferenceSession(str(OUT / "extractor.onnx"))

emb_onnx = sess_aux.run(None, {"enrollment": enroll.numpy()})[0]
out_onnx = sess_ext.run(None, {"mixture": mix.numpy(), "embedding": emb_onnx})[0]
print(f"PyTorch emb: mean={emb.numpy().mean():.4e}  std={emb.numpy().std():.4e}")
print(f"ONNX    emb: mean={emb_onnx.mean():.4e}  std={emb_onnx.std():.4e}")
print(f"Embedding max abs diff: {np.abs(emb.numpy() - emb_onnx).max():.4e}")
print(f"Output    max abs diff: {np.abs(out.numpy() - out_onnx).max():.4e}")
