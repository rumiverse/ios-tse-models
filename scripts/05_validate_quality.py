"""End-to-end CoreML quality + latency validation on real example audio.

- Reuses example/mixture.wav + example/enrollment.wav.
- Chunks the mixture into 1 s windows, runs through CoreML extractor.
- Computes SI-SDR vs ref source.
- Benchmarks CPU vs ALL (ANE) compute unit.
"""
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1] / "speakerbeam"
sys.path.insert(0, str(REPO / "src"))

import numpy as np
import soundfile as sf
import coremltools as ct

OUT = Path(__file__).resolve().parents[1] / "exports"
EXAMPLE = REPO / "example"

SR = 8000
CHUNK = SR * 1                # 1 s chunks (matches export shape)
ENROLL_LEN = SR * 3           # 3 s enrollment (matches export shape)

mix_full, sr = sf.read(EXAMPLE / "mixture.wav")
enr_full, _ = sf.read(EXAMPLE / "enrollment.wav")
src_full, _ = sf.read(EXAMPLE / "source.wav")
assert sr == SR
print(f"Mixture {len(mix_full)/SR:.2f}s, enrollment {len(enr_full)/SR:.2f}s")

# Pad/trim enrollment to fixed length
if len(enr_full) >= ENROLL_LEN:
    enr = enr_full[:ENROLL_LEN]
else:
    enr = np.pad(enr_full, (0, ENROLL_LEN - len(enr_full)))
enr_in = enr.astype(np.float32)[None, :]

# Chunk the mixture
chunks = []
i = 0
while i + CHUNK <= len(mix_full):
    chunks.append(mix_full[i:i + CHUNK].astype(np.float32))
    i += CHUNK
# Trailing chunk padded with zeros
if i < len(mix_full):
    tail = np.zeros(CHUNK, dtype=np.float32)
    tail[:len(mix_full) - i] = mix_full[i:].astype(np.float32)
    chunks.append(tail)
print(f"Mixture split into {len(chunks)} chunks of {CHUNK} samples (1 s)")


def si_sdr(est, ref, eps=1e-8):
    est, ref = est.flatten(), ref.flatten()
    s = (est * ref).sum() / (ref ** 2).sum() * ref
    n = est - s
    return 10 * np.log10((s ** 2).sum() / (n ** 2).sum() + eps)


def run(compute_unit, label):
    aux = ct.models.MLModel(str(OUT / "aux_encoder.mlpackage"), compute_units=compute_unit)
    ext = ct.models.MLModel(str(OUT / "extractor.mlpackage"), compute_units=compute_unit)

    t0 = time.perf_counter()
    emb = list(aux.predict({"enrollment": enr_in}).values())[0].astype(np.float32)
    t_emb = time.perf_counter() - t0
    print(f"\n[{label}] enrollment encode: {t_emb*1000:.2f} ms")

    # Warmup
    _ = ext.predict({"mixture": chunks[0][None], "embedding": emb})

    outs = []
    latencies = []
    for c in chunks:
        t0 = time.perf_counter()
        o = list(ext.predict({"mixture": c[None], "embedding": emb}).values())[0]
        latencies.append((time.perf_counter() - t0) * 1000)
        outs.append(o.squeeze())
    est = np.concatenate(outs)
    est = est[:len(src_full)]
    src = src_full[:len(est)]
    mix_trim = mix_full[:len(est)]
    sdr = si_sdr(est, src)
    sdr_base = si_sdr(mix_trim, src)
    p50 = float(np.percentile(latencies, 50))
    p95 = float(np.percentile(latencies, 95))
    avg = float(np.mean(latencies))
    print(f"[{label}] per-chunk extract: avg={avg:.2f}ms  p50={p50:.2f}ms  p95={p95:.2f}ms")
    print(f"[{label}] real-time factor (1 s of audio in {avg:.1f} ms): {avg/1000:.4f}x")
    print(f"[{label}] SI-SDR: {sdr:.2f} dB (baseline mixture: {sdr_base:.2f} dB, improvement {sdr-sdr_base:.2f} dB)")
    return est


est_cpu = run(ct.ComputeUnit.CPU_ONLY, "CPU")
est_ane = run(ct.ComputeUnit.ALL, "ALL (CPU+GPU+ANE)")

# Save extracted output
out_path = Path(__file__).resolve().parents[1] / "out_coreml.wav"
peak = max(np.abs(est_ane).max(), 1e-6)
sf.write(out_path, (est_ane / peak * 0.95).astype(np.float32), SR)
print(f"\nSaved normalized CoreML output to {out_path}")
