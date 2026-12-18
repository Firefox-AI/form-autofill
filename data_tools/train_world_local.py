"""Train the -world model locally on Apple-silicon MPS (no Metaflow / no cluster GPU).

Mirrors the remote cv7ns run exactly (4L-top2) so the result is comparable; pass
--layers 5 to mirror tb6v8 instead. Use --fraction to benchmark throughput on a
slice before committing to the full run.

Usage:
  .venv/bin/python -I data_tools/train_world_local.py --fraction 0.02 --epochs 1   # benchmark
  .venv/bin/python -I data_tools/train_world_local.py                              # full run
"""
import sys, os, time, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
os.chdir(os.path.join(HERE, ".."))
ap = argparse.ArgumentParser()
ap.add_argument("--base", default="rolf-mozilla/minilm-pruned-world",
                help="base model/path (e.g. output-models/minilm-pruned-world-small)")
ap.add_argument("--layers", type=int, default=4)
ap.add_argument("--keep-top", type=int, default=2,
                help="0 = evenly spaced (fzlng/v0.3.5 policy); 2 = pin the top two layers")
ap.add_argument("--epochs", type=int, default=10)
ap.add_argument("--fraction", type=float, default=1.0)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--suffix", default="")
ap.add_argument("--no-eval", action="store_true")
ap.add_argument("--variant", default="-world",
                help="dataVariant -> training{variant}.txt / testing{variant}.txt")
args = ap.parse_args()

from dotraining import Config, train, evaluate_model, select_device
suffix = args.suffix or (f"-worldlocal{args.layers}L"
                         + ("top2" if args.keep_top else "even")
                         + (f"-f{args.fraction}" if args.fraction < 1 else ""))
cfg = Config(
    modelName=args.base,
    dataVariant=args.variant,
    numEpochs=args.epochs,
    contextFormat="triple",
    headInteractions=True,
    encoderLayers=args.layers,
    keepTopLayers=args.keep_top,
    windowSize=3,
    windowFusion="attention",
    pooling="cls",
    learningRate=5e-5,
    weightDecay=0.05,
    warmupRatio=0.1,
    trainBatchSize=args.batch,
    evalBatchSize=args.batch,
    numFolds=20,
    foldIndex=0,
    foldSeed=20261106,
    trainFraction=args.fraction,
    modelSuffix=suffix,
)
print(f"device={select_device()} layers={args.layers} keep_top={args.keep_top} epochs={args.epochs} "
      f"fraction={args.fraction} batch={args.batch} -> {cfg.saveModelDir}", flush=True)
t0 = time.time()
train(cfg)
dt = time.time() - t0
print(f"\nTRAIN WALL CLOCK {dt/60:.1f} min ({dt:.0f}s)", flush=True)
if args.fraction < 1.0:
    full = dt / max(args.fraction, 1e-9) * (10 / max(args.epochs, 1))
    print(f"EXTRAPOLATED full run (10 ep, 100% data): {full/3600:.2f} h", flush=True)
if not args.no_eval:
    evaluate_model(cfg, "testing")
