"""Peak encoder memory and latency vs. batch size, at a fixed token length.

Answers: now that the tokenizer is capped at 64 tokens, how many fields does a
page need before one batched encoder call is a memory problem -- and would
chunking the call actually buy anything?

Runs each (batch, length) in a FRESH subprocess so ru_maxrss is a real
high-water mark for that configuration and not polluted by earlier runs. The
baseline (session loaded, nothing run) is subtracted, so what is reported is
the activation cost of the call itself.

  python3 data_tools/eval_batch_memory.py            # the sweep
  python3 data_tools/eval_batch_memory.py <B> <L> <chunk>   # one measurement
"""
import os, sys, json, time, resource, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
ENC = os.path.join(ROOT, "onnx/quantization/worldja2-4Ltop2/encoder/onnx/model_quantized.onnx")

MB = 1024 * 1024
# macOS reports ru_maxrss in bytes, Linux in kilobytes.
RSS_SCALE = 1 if sys.platform == "darwin" else 1024


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * RSS_SCALE / MB


def measure(batch, length, chunk):
    """Run one encoder call (optionally chunked) and report peak RSS + wall time."""
    import numpy as np
    import onnxruntime as ort

    sess = ort.InferenceSession(ENC, providers=["CPUExecutionProvider"])
    # Touch the weights once so the baseline includes them, not the call.
    warm = np.ones((1, 8), dtype=np.int64)
    sess.run(["last_hidden_state"], {"input_ids": warm, "attention_mask": warm,
                                     "token_type_ids": np.zeros_like(warm)})
    base = rss_mb()

    ids = np.random.randint(1000, 9000, size=(batch, length)).astype(np.int64)
    am = np.ones_like(ids)
    step = chunk or batch

    t0 = time.perf_counter()
    outs = []
    for i in range(0, batch, step):
        outs.append(sess.run(["last_hidden_state"],
                             {"input_ids": ids[i:i + step],
                              "attention_mask": am[i:i + step],
                              "token_type_ids": np.zeros_like(ids[i:i + step])})[0])
        # Pool immediately, as FormAutofillML does -- holding every chunk's full
        # [B, L, 384] hidden state would defeat the point of chunking.
        outs[-1] = outs[-1].mean(axis=1)
    elapsed = (time.perf_counter() - t0) * 1000
    assert sum(o.shape[0] for o in outs) == batch
    return {"batch": batch, "length": length, "chunk": chunk,
            "peak_mb": round(rss_mb() - base, 1), "ms": round(elapsed, 1)}


def main():
    if len(sys.argv) == 4:
        b, ln, ch = (int(x) for x in sys.argv[1:])
        print(json.dumps(measure(b, ln, ch)))
        return

    BATCHES = [25, 50, 100, 250, 500, 1000, 2000]
    CONFIGS = [(64, 0), (64, 25), (512, 0), (512, 25)]
    rows = []
    for length, chunk in CONFIGS:
        for b in BATCHES:
            r = subprocess.run([sys.executable, os.path.abspath(__file__),
                                str(b), str(length), str(chunk)],
                               capture_output=True, text=True)
            if r.returncode != 0:
                rows.append({"batch": b, "length": length, "chunk": chunk,
                             "peak_mb": None, "ms": None,
                             "error": r.stderr.strip().splitlines()[-1][:90]})
                print(f"  B={b:5d} L={length:4d} chunk={chunk or '-':>3}  FAILED", file=sys.stderr)
            else:
                rows.append(json.loads(r.stdout))
                print(f"  B={b:5d} L={length:4d} chunk={chunk or '-':>3}  "
                      f"{rows[-1]['peak_mb']:9.1f} MB  {rows[-1]['ms']:8.1f} ms",
                      file=sys.stderr, flush=True)

    print("\n=== peak encoder activation (MB) and wall time (ms) ===")
    hdr = f"  {'fields':>7}" + "".join(f"{f'L={l} {c or chr(45)}':>18}" for l, c in CONFIGS)
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for b in BATCHES:
        cells = ""
        for length, chunk in CONFIGS:
            r = next(x for x in rows if x["batch"] == b and x["length"] == length
                     and x["chunk"] == chunk)
            cells += (f"{'FAIL':>18}" if r["peak_mb"] is None
                      else f"{r['peak_mb']:11.1f} /{r['ms']:6.0f}")
        print(f"  {b:>7}{cells}")
    json.dump(rows, open(os.path.join(HERE, "batch_memory.json"), "w"), indent=1)
    print("\nwrote data_tools/batch_memory.json")


main()
