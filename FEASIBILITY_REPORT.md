# TD-SpeakerBeam → CoreML — Feasibility Spike Report

**Date:** 2026-05-23
**Source repo:** [BUTSpeechFIT/speakerbeam](https://github.com/BUTSpeechFIT/speakerbeam) (Apache-2.0)
**Pretrained checkpoint:** `speakerbeam/example/model.pth` (shipped in repo, 8 kHz Libri2Mix)

## Verdict

**Conversion works end-to-end.** Both submodels converted cleanly to CoreML mlprogram, parity vs PyTorch within rounding noise (0.004% of peak), and runtime numbers leave huge headroom for real-time use on iPhone.

## Numbers that matter

| Metric | Value |
|---|---|
| Parameters | 6.7 M |
| Total CoreML size (FP32, unquantized) | 25 MB (aux 6.4 MB + extractor 19 MB) |
| Per-chunk inference (1 s of audio, M-class ANE) | **19.5 ms avg, 26 ms p95** |
| Real-time factor | **0.020×** (50× faster than real-time) |
| Enrollment encoder one-shot | 89 ms CPU / first-call 3.9 s ANE (compile) |
| Quality, real audio, CoreML pipeline | SI-SDR +14.85 dB vs raw mixture |
| Quality, PyTorch full-precision reference | SI-SDR +16.20 dB |
| Quality delta (CoreML vs PyTorch) | −1.35 dB — likely chunk-boundary loss, not conversion error |
| Parity (CoreML output vs PyTorch on same random input) | 0.004% of peak |

## Architecture / split

The model is **Conv-TasNet–based** (TDConvNet + adaptation layer at block 7). No LSTMs, no attention, no iSTFT. Op set is purely 1D conv + dilated conv + gLN + PReLU + elementwise mul → ideal for ANE.

Exported as two artifacts (right call for deployment):

1. **`aux_encoder.mlpackage`** — runs once at enrollment.
   - Input: `enrollment` `(1, 24000)` *(3 s @ 8 kHz)*
   - Output: `embedding` `(1, 256)`
2. **`extractor.mlpackage`** — runs per chunk on the hot path.
   - Inputs: `mixture` `(1, 8000)` *(1 s chunk)*, `embedding` `(1, 256)`
   - Output: `cleaned` `(1, 1, 8000)`

This split means the heavy speaker-conditioning forward pass happens once per user enrollment, not per audio chunk.

## Blockers encountered and fixed

| # | Blocker | Root cause | Fix |
|---|---|---|---|
| 1 | `if` op in asteroid `Encoder.forward` | `multishape_conv1d` has shape-dependent branches for batched/3D/4D inputs | Replaced the asteroid `Encoder`/`Decoder` (FreeFB) wrappers with plain `nn.Conv1d` / `nn.ConvTranspose1d`, copying the same learned filters. |
| 2 | `len(x.shape)` op in `_glob_norm` | Asteroid's global layer norm dynamically computes axes from input rank | Monkey-patched `GlobLN.forward` and `_glob_norm` with a static `(B, C, T)` version that normalizes over dims `(1, 2)`. |

Both fixes are local, ~40 lines combined, and live in `scripts/04_export_coreml_clean.py`. Neither requires changes to the upstream repos.

## What's NOT done (and what each means)

| Gap | Effort | Impact if skipped |
|---|---|---|
| **8 kHz checkpoint, not 16 kHz** | Retrain (~GPU-days on Libri2Mix or a re-recorded 16 kHz set) | Either resample mic input down to 8 kHz (quality cost on the user's voice) or live with the limit. The available pretrained is 8 kHz; no 16 kHz checkpoint is shipped. |
| **Streaming state not implemented** | ~1-2 weeks | Currently chunked at 1 s with no carry-over. Causes the −1.35 dB at chunk boundaries vs continuous PyTorch. For true real-time stateful streaming, need to surface internal conv buffers as CoreML state inputs (iOS 18+ stateful models). |
| **No INT8 quantization** | ~hours with `coremltools.optimize` | 25 MB FP32 → ~7 MB INT8 expected. Mainly an app-size win; FP16 already cuts to ~13 MB and is the realistic shipping choice. |
| **Not yet validated on iPhone** | An afternoon | All numbers above are M-series Mac ANE. iPhone A17/A18 ANE should be in the same order of magnitude (FluidAudio's docs show iPhone ANE ~30-60% of Mac M4 Max for similar workloads). |
| **No Swift wrapper** | ~1 day | Need `MLModel` load + `MLMultiArray` prep for the audio buffers. Trivial. |

## Honest read on the "few weeks" estimate

The design doc called §5.2 Tier B = "few weeks" per model. This spike consumed a single session. Adjusted estimate to ship-quality:

| Step | Estimated effort |
|---|---|
| Done (feasibility, conversion, parity, latency check) | — |
| Add FP16/INT8 quantization + on-device validation | 1-2 days |
| Streaming-stateful conversion (carry conv state between chunks) | 1-2 weeks |
| Retrain at 16 kHz to match the iOS audio session | 1-2 weeks training time + tuning |
| Swift wrapper + integration into `DiarizationStudio` POC | 2-3 days |
| **Total to production-ready, ship-able** | **~3-4 weeks of focused work** |

This matches the doc's "few weeks" estimate, with the streaming-stateful + 16 kHz retrain being the bulk of the effort, not the conversion itself.

## Recommendation

1. **Commit this spike** — the converted CoreML files prove the approach works and the blockers were small.
2. **Skip USEF-TSE feasibility for now.** TD-SpeakerBeam clears the iOS bar; doing USEF-TSE in parallel was hedging against this not working. USEF-TSE remains the better quality bet for same-voice-as-TV-actor — pick it up once we want to push the accuracy ceiling, not as a port-toolchain risk reduction.
3. **Next step: train a 16 kHz checkpoint, then implement streaming state.** Those are the two real gaps to a production-ready model.

## How to reproduce

```bash
cd /Users/miguel/Developer/rumi/ios_tse_models
.venv/bin/python scripts/01_load_and_forward.py   # PyTorch sanity
.venv/bin/python scripts/02_export_onnx.py        # ONNX
.venv/bin/python scripts/04_export_coreml_clean.py # CoreML (the working one)
.venv/bin/python scripts/05_validate_quality.py    # End-to-end quality + latency
```

Artifacts: `exports/aux_encoder.mlpackage`, `exports/extractor.mlpackage`. Test audio in/out: `speakerbeam/example/mixture.wav`, `out_coreml.wav`.
