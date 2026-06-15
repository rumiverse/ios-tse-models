"""Convert TD-SpeakerBeam to CoreML via coremltools.

Strategy: trace each submodel (aux_encoder, extractor) and pass to ct.convert.
For the spike we use fixed input shapes. Streaming-stateful conversion is later work.
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1] / "speakerbeam"
sys.path.insert(0, str(REPO / "src"))

import torch
import torch.nn as nn
import yaml
import numpy as np
import coremltools as ct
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
    def __init__(self, base):
        super().__init__()
        self.auxiliary = base.auxiliary

    def forward(self, enrollment):
        return self.auxiliary(enrollment)


class Extractor(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.encoder = base.encoder
        self.masker = base.masker
        self.decoder = base.decoder
        self.encoder_activation = base.encoder_activation

    def forward(self, mixture, embedding):
        x = mixture.unsqueeze(1)
        tf_rep = self.encoder(x)
        if self.encoder_activation is not None:
            tf_rep = self.encoder_activation(tf_rep)
        est_masks = self.masker(tf_rep, embedding)
        masked = est_masks.squeeze(1) * tf_rep
        decoded = self.decoder(masked)
        return decoded


CHUNK_SEC = 1.0
SR = 8000
CHUNK = int(CHUNK_SEC * SR)
ENROLL_SEC = 3.0
ENROLL = int(ENROLL_SEC * SR)

aux = AuxEncoder(model).eval()
extractor = Extractor(model).eval()

# Trace
mix = torch.randn(1, CHUNK)
enroll = torch.randn(1, ENROLL)
with torch.no_grad():
    emb_ref = aux(enroll)
    out_ref = extractor(mix, emb_ref)

print("Tracing AuxEncoder...")
traced_aux = torch.jit.trace(aux, (enroll,), strict=False)
print("Tracing Extractor...")
traced_ext = torch.jit.trace(extractor, (mix, emb_ref), strict=False)

# Convert AuxEncoder
print("\n=== Converting AuxEncoder to CoreML ===")
try:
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
    print(f"OK aux_encoder.mlpackage saved")
except Exception as e:
    print(f"FAIL aux convert: {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Convert Extractor
print("\n=== Converting Extractor to CoreML ===")
try:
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
    print(f"OK extractor.mlpackage saved")
except Exception as e:
    print(f"FAIL ext convert: {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Parity check on the saved CoreML model (CPU-only for determinism)
print("\n=== CoreML parity check (CPU compute unit) ===")
mlmodel_aux_cpu = ct.models.MLModel(str(OUT / "aux_encoder.mlpackage"), compute_units=ct.ComputeUnit.CPU_ONLY)
mlmodel_ext_cpu = ct.models.MLModel(str(OUT / "extractor.mlpackage"), compute_units=ct.ComputeUnit.CPU_ONLY)

emb_cm = mlmodel_aux_cpu.predict({"enrollment": enroll.numpy().astype(np.float32)})
emb_cm_np = list(emb_cm.values())[0]
out_cm = mlmodel_ext_cpu.predict({"mixture": mix.numpy().astype(np.float32), "embedding": emb_cm_np.astype(np.float32)})
out_cm_np = list(out_cm.values())[0]

print(f"PyTorch emb std: {emb_ref.numpy().std():.4e}")
print(f"CoreML  emb std: {emb_cm_np.std():.4e}")
print(f"Emb max abs diff:    {np.abs(emb_ref.numpy() - emb_cm_np).max():.4e}")
print(f"Output max abs diff: {np.abs(out_ref.numpy() - out_cm_np).max():.4e}")

print("\n=== File sizes ===")
import subprocess
print(subprocess.check_output(["du", "-sh", str(OUT / "aux_encoder.mlpackage"), str(OUT / "extractor.mlpackage")]).decode())
