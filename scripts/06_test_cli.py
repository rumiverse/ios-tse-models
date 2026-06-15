"""Mac CLI test harness for TD-SpeakerBeam CoreML.

Subcommands:
  enroll              Record 3 s of clean user voice -> embedding.npy + enrollment.wav
  enroll-multi [N]    Record N x 3 s clips (default 5), average embeddings -> embedding.npy
  record-mix [N]      Record N seconds of mixture (user + TV) -> mixture.wav (default 10 s)
  extract             Read mixture.wav + embedding.npy -> cleaned.wav
  run [N]             Full flow: enroll -> record-mix -> extract -> open cleaned.wav
  devices             List audio input devices

Notes:
  - Model runs at 8 kHz. Mic is recorded at 16 kHz then downsampled.
  - 3 s enrollment matches aux_encoder.mlpackage input shape (24,000 samples @ 8 kHz).
  - Mixture is split into 1 s chunks for the extractor (no streaming state).
"""
import argparse
import sys
import time
from pathlib import Path

import subprocess

import numpy as np
import sounddevice as sd
import soundfile as sf
import scipy.signal
import coremltools as ct

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "exports"
DATA = ROOT / "test_data"
DATA.mkdir(exist_ok=True)
TRANSCRIBE_BIN = ROOT / "tools" / "transcribe" / "transcribe"
TRANSCRIBE_SRC = ROOT / "tools" / "transcribe" / "main.swift"


def _ensure_transcribe_binary() -> Path | None:
    """Compile the Swift transcribe tool if missing. Returns path or None if unavailable."""
    if TRANSCRIBE_BIN.exists():
        return TRANSCRIBE_BIN
    if not TRANSCRIBE_SRC.exists():
        return None
    print(f"Compiling transcribe tool ({TRANSCRIBE_SRC})...")
    r = subprocess.run(
        ["xcrun", "swiftc", "-O", "-parse-as-library", str(TRANSCRIBE_SRC), "-o", str(TRANSCRIBE_BIN)],
        capture_output=True, text=True,
    )
    if r.returncode != 0:
        print(f"  build failed:\n{r.stderr}")
        return None
    return TRANSCRIBE_BIN


def transcribe_file(path: Path, locale: str = "en-US") -> str | None:
    """Run the Swift SpeechAnalyzer CLI over a WAV. Returns transcript or None on error."""
    binary = _ensure_transcribe_binary()
    if binary is None:
        return None
    r = subprocess.run([str(binary), str(path), locale], capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        print(f"  transcribe failed: {r.stderr.strip()}")
        return None
    return r.stdout.strip()


def _print_transcripts(original: Path, cleaned: Path):
    print("\n=== SpeechAnalyzer transcripts ===")
    for label, path in [("ORIGINAL (mixed)", original), ("CLEANED (extracted)", cleaned)]:
        print(f"\n[{label}]  {path.name}")
        if not path.exists():
            print("  (file not found)")
            continue
        t = transcribe_file(path)
        if t is None:
            print("  (transcription unavailable)")
        elif not t:
            print("  (empty result — audio may be silent or unintelligible)")
        else:
            # Wrap long lines
            print("  " + t.replace("\n", "\n  "))

SR_MIC = 16_000        # mic record rate (Mac mic supports cleanly)
SR_MODEL = 8_000       # the pretrained model
ENROLL_SEC = 3.0
CHUNK_SEC = 1.0
ENROLL_LEN_MODEL = int(SR_MODEL * ENROLL_SEC)   # 24000
CHUNK_LEN_MODEL = int(SR_MODEL * CHUNK_SEC)     # 8000


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return x.astype(np.float32)
    return scipy.signal.resample_poly(x, sr_out, sr_in).astype(np.float32)


def countdown(prompt: str, secs: int = 3):
    print(prompt)
    for n in range(secs, 0, -1):
        print(f"  {n}...", end="", flush=True)
        time.sleep(1)
    print(" GO")


def record(seconds: float, sr: int = SR_MIC) -> np.ndarray:
    print(f"  Recording {seconds:.1f}s @ {sr} Hz... ", end="", flush=True)
    rec = sd.rec(int(seconds * sr), samplerate=sr, channels=1, dtype="float32")
    sd.wait()
    print("done.")
    audio = rec[:, 0]
    # Peak normalize to -3 dBFS to avoid clipping while keeping reasonable level
    peak = np.max(np.abs(audio))
    if peak > 0:
        audio = audio * (0.7079 / peak)  # -3 dBFS
    return audio


def cmd_devices():
    print(sd.query_devices())


def cmd_enroll():
    print("=== Enrollment ===")
    print("Speak naturally — read this sentence: 'The quick brown fox jumps over the lazy dog.'")
    countdown("Get ready to speak in...", 3)
    audio = record(ENROLL_SEC + 0.2)  # +0.2 s buffer
    audio = audio[:int((ENROLL_SEC + 0.2) * SR_MIC)]

    # Save raw mic
    sf.write(DATA / "enrollment_mic.wav", audio, SR_MIC)

    # Resample to model rate and trim/pad to exact length
    audio_8k = resample(audio, SR_MIC, SR_MODEL)
    if len(audio_8k) >= ENROLL_LEN_MODEL:
        audio_8k = audio_8k[:ENROLL_LEN_MODEL]
    else:
        audio_8k = np.pad(audio_8k, (0, ENROLL_LEN_MODEL - len(audio_8k)))
    sf.write(DATA / "enrollment_8k.wav", audio_8k, SR_MODEL)

    print(f"Saved {DATA/'enrollment_mic.wav'} ({len(audio)/SR_MIC:.2f}s @ {SR_MIC} Hz)")
    print(f"Saved {DATA/'enrollment_8k.wav'} ({len(audio_8k)/SR_MODEL:.2f}s @ {SR_MODEL} Hz)")

    print("Computing embedding via aux_encoder.mlpackage...")
    aux = ct.models.MLModel(str(OUT / "aux_encoder.mlpackage"), compute_units=ct.ComputeUnit.ALL)
    emb = list(aux.predict({"enrollment": audio_8k[None].astype(np.float32)}).values())[0]
    np.save(DATA / "embedding.npy", emb.astype(np.float32))
    print(f"Saved {DATA/'embedding.npy'} (shape={emb.shape}, std={emb.std():.3f})")


ENROLL_PHRASES = [
    "The quick brown fox jumps over the lazy dog.",
    "How are you doing today, is everything alright?",
    "One, two, three, four, five, six, seven, eight.",
    "I'm going to the store later this afternoon.",
    "Hey, can you grab the remote control please?",
    "Yesterday I watched a really interesting documentary.",
    "What time does the show start tonight?",
    "Please pass the salt and the pepper.",
]


def _embed_clip(aux_model, audio_8k: np.ndarray) -> np.ndarray:
    """Run aux_encoder on a single 3 s clip, return 256-d embedding."""
    if len(audio_8k) >= ENROLL_LEN_MODEL:
        audio_8k = audio_8k[:ENROLL_LEN_MODEL]
    else:
        audio_8k = np.pad(audio_8k, (0, ENROLL_LEN_MODEL - len(audio_8k)))
    emb = list(aux_model.predict({"enrollment": audio_8k[None].astype(np.float32)}).values())[0]
    return emb.astype(np.float32).squeeze()


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def cmd_enroll_multi(n_rounds: int = 5):
    print(f"=== Multi-enrollment ({n_rounds} rounds) ===")
    print("Each round records 3 s. Vary your intonation — read the suggested phrase or improvise.")
    print(f"Per-round embeddings will be averaged. Older single-enrollment {DATA/'embedding.npy'} will be overwritten.\n")

    aux = ct.models.MLModel(str(OUT / "aux_encoder.mlpackage"), compute_units=ct.ComputeUnit.ALL)

    embeddings = []
    for k in range(n_rounds):
        phrase = ENROLL_PHRASES[k % len(ENROLL_PHRASES)]
        print(f"--- Round {k+1}/{n_rounds} ---")
        print(f"Suggested phrase: \"{phrase}\"")
        countdown("Get ready in...", 3)
        audio = record(ENROLL_SEC + 0.2)
        audio = audio[:int((ENROLL_SEC + 0.2) * SR_MIC)]
        sf.write(DATA / f"enroll_round_{k+1}_mic.wav", audio, SR_MIC)
        audio_8k = resample(audio, SR_MIC, SR_MODEL)
        sf.write(DATA / f"enroll_round_{k+1}_8k.wav", audio_8k[:ENROLL_LEN_MODEL], SR_MODEL)
        emb = _embed_clip(aux, audio_8k)
        np.save(DATA / f"embedding_round_{k+1}.npy", emb)
        embeddings.append(emb)
        print(f"  saved embedding (std={emb.std():.3f}, norm={np.linalg.norm(emb):.2f})\n")

    embs = np.stack(embeddings)
    mean_emb = embs.mean(axis=0).astype(np.float32)

    print("=== Pairwise cosine similarity between rounds ===")
    print("    " + "  ".join(f"R{j+1:<5}" for j in range(n_rounds)))
    for i in range(n_rounds):
        row = "  ".join(f"{_cos(embs[i], embs[j]):+.3f}" for j in range(n_rounds))
        print(f"R{i+1}  {row}")
    off = [_cos(embs[i], embs[j]) for i in range(n_rounds) for j in range(n_rounds) if i < j]
    print(f"\nOff-diagonal mean: {np.mean(off):.3f}  (closer to 1 = more consistent voice; <0.7 = high session variability)")
    print(f"Cosine of mean embedding to each round: {[round(_cos(mean_emb, embs[i]), 3) for i in range(n_rounds)]}")

    np.save(DATA / "embedding.npy", mean_emb)
    np.save(DATA / "embedding_multi.npy", mean_emb)
    print(f"\nWrote averaged embedding to {DATA/'embedding.npy'} (and {DATA/'embedding_multi.npy'})")
    print("To A/B test against the single-enrollment baseline:")
    print(f"  1. (Earlier) `enroll` + `extract` -> rename {DATA/'cleaned_16k.wav'} to cleaned_single.wav")
    print(f"  2. (Now) `extract` -> produces a new {DATA/'cleaned_16k.wav'} using the multi embedding")


def cmd_record_mix(seconds: float = 10.0):
    print("=== Record mixture ===")
    print("Play TV/music from speakers, then speak naturally over it.")
    countdown(f"Recording {seconds:.0f}s of mixture in...", 3)
    audio = record(seconds)

    sf.write(DATA / "mixture_mic.wav", audio, SR_MIC)
    audio_8k = resample(audio, SR_MIC, SR_MODEL)
    sf.write(DATA / "mixture_8k.wav", audio_8k, SR_MODEL)
    print(f"Saved {DATA/'mixture_mic.wav'}, {DATA/'mixture_8k.wav'}")


def cmd_extract():
    print("=== Extract ===")
    if not (DATA / "embedding.npy").exists():
        print("ERROR: no embedding.npy. Run `enroll` first."); sys.exit(1)
    if not (DATA / "mixture_8k.wav").exists():
        print("ERROR: no mixture_8k.wav. Run `record-mix` first."); sys.exit(1)

    emb = np.load(DATA / "embedding.npy").astype(np.float32)
    if emb.ndim == 1:
        emb = emb[None, :]   # (256,) -> (1, 256) so model accepts rank-2
    mix, sr = sf.read(DATA / "mixture_8k.wav")
    assert sr == SR_MODEL, f"Expected {SR_MODEL} Hz, got {sr}"
    mix = mix.astype(np.float32)
    print(f"Loaded mixture: {len(mix)/SR_MODEL:.2f}s, embedding shape {emb.shape}")

    ext = ct.models.MLModel(str(OUT / "extractor.mlpackage"), compute_units=ct.ComputeUnit.ALL)

    # Chunk
    chunks = []
    i = 0
    while i + CHUNK_LEN_MODEL <= len(mix):
        chunks.append(mix[i:i + CHUNK_LEN_MODEL])
        i += CHUNK_LEN_MODEL
    if i < len(mix):
        tail = np.zeros(CHUNK_LEN_MODEL, dtype=np.float32)
        tail[:len(mix) - i] = mix[i:]
        chunks.append(tail)

    print(f"Processing {len(chunks)} chunks...")
    outs = []
    t0 = time.perf_counter()
    for c in chunks:
        o = list(ext.predict({"mixture": c[None], "embedding": emb}).values())[0]
        outs.append(o.squeeze())
    dur = time.perf_counter() - t0
    print(f"  {dur*1000:.0f} ms total ({dur*1000/len(chunks):.1f} ms/chunk)")

    cleaned = np.concatenate(outs)[:len(mix)]
    # Normalize for listening (model output is unnormalized magnitude)
    peak = max(np.abs(cleaned).max(), 1e-6)
    cleaned_norm = cleaned * (0.7079 / peak)  # -3 dBFS

    sf.write(DATA / "cleaned_8k.wav", cleaned_norm.astype(np.float32), SR_MODEL)
    cleaned_16k = resample(cleaned_norm, SR_MODEL, SR_MIC)
    sf.write(DATA / "cleaned_16k.wav", cleaned_16k.astype(np.float32), SR_MIC)
    print(f"Saved {DATA/'cleaned_8k.wav'}, {DATA/'cleaned_16k.wav'}")

    _print_transcripts(DATA / "mixture_mic.wav", DATA / "cleaned_16k.wav")


def cmd_transcribe():
    _print_transcripts(DATA / "mixture_mic.wav", DATA / "cleaned_16k.wav")


def cmd_run(seconds: float = 10.0):
    cmd_enroll()
    print()
    input("Press Enter when ready to record the mixture (start your TV/music first)...")
    cmd_record_mix(seconds)
    print()
    cmd_extract()
    print()
    # Open the result with QuickTime/Music
    import subprocess
    subprocess.run(["open", str(DATA / "cleaned_16k.wav")])
    print(f"\nOpened {DATA/'cleaned_16k.wav'}. Compare against {DATA/'mixture_mic.wav'} (the raw recording).")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("devices")
    sub.add_parser("enroll")
    em = sub.add_parser("enroll-multi"); em.add_argument("n", type=int, nargs="?", default=5)
    rm = sub.add_parser("record-mix"); rm.add_argument("seconds", type=float, nargs="?", default=10.0)
    sub.add_parser("extract")
    sub.add_parser("transcribe")
    rn = sub.add_parser("run"); rn.add_argument("seconds", type=float, nargs="?", default=10.0)
    a = p.parse_args()
    {"devices": cmd_devices, "enroll": cmd_enroll, "extract": cmd_extract,
     "enroll-multi": lambda: cmd_enroll_multi(a.n),
     "record-mix": lambda: cmd_record_mix(a.seconds),
     "transcribe": cmd_transcribe,
     "run": lambda: cmd_run(a.seconds)}[a.cmd]()


if __name__ == "__main__":
    main()
