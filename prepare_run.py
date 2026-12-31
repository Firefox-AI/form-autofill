#!/usr/bin/env python
"""Stage a minimal working directory for a Metaflow run.

Metaflow packages every file under the flow's directory matching
METAFLOW_DEFAULT_PACKAGE_SUFFIXES (.py,.json,.txt here) and it does NOT read
.gitignore. Submitted from the repo root this repo uploads **1.26 GB** on every
run: the generated `output-models/` (463 MB) and `local-data/` (407 MB) trees
ride along with the code, plus ~28 MB of tokenizer.json files under `onnx/`.

So build a directory holding exactly:

  * every file git tracks -- the actual source, 1.2 MB over 144 files
  * the dataset .txt files you name, copied from local-data/runs

and submit from there. The package becomes a function of the recipe instead of
whatever happens to be lying around, which is the same principle as the base
model's vocabulary fingerprint: state the inputs, don't inherit them.

Usage
-----
    # stage the files v1.0.0 needs, then print the command to run
    python prepare_run.py --data training-world-ja.txt testing-world-ja.txt \
                                 training-world-ja2.txt testing-world-ja2.txt

    cd .runstage && python autofill_flow.py run ...

`docs/retraining.md` lists the exact `--data` set and flow arguments for every
shipped release.
"""
import argparse
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
# Dot-prefixed on purpose: Metaflow's packager skips hidden directories, so a
# stage left inside the repo can never be swept into some other run's package.
DEFAULT_OUT = os.path.join(HERE, ".runstage")
DEFAULT_DATA_DIR = os.path.join(HERE, "local-data", "runs")
# Would shadow the HuggingFace `datasets` package in the remote step exactly as
# it used to locally. Kept out of the stage even if something re-adds it.
SHADOWING_DIRS = {"datasets"}
MB = 1024 * 1024


def tracked_files():
    out = subprocess.run(["git", "-C", HERE, "ls-files", "-z"],
                         capture_output=True, check=True).stdout
    return [p for p in out.decode().split("\0") if p]


def _processes_in(path):
    """Command lines of live processes whose working directory is under `path`."""
    real = os.path.realpath(path)
    try:
        pids = subprocess.run(["pgrep", "-f", "autofill_flow.py"],
                              capture_output=True, text=True).stdout.split()
    except FileNotFoundError:
        return []
    busy = []
    for pid in pids:
        cwd = subprocess.run(["lsof", "-a", "-p", pid, "-d", "cwd", "-Fn"],
                             capture_output=True, text=True).stdout
        if any(line[1:].startswith(real) for line in cwd.splitlines()
               if line.startswith("n")):
            cmd = subprocess.run(["ps", "-o", "command=", "-p", pid],
                                 capture_output=True, text=True).stdout.strip()
            busy.append(f"{pid}  {cmd[:100]}")
    return busy


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="*", default=[],
                    help="Dataset .txt filenames the run reads by bare name "
                         "(training/validation/testing + any prune corpus).")
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR,
                    help="Where to copy --data from (default local-data/runs).")
    ap.add_argument("--out", default=DEFAULT_OUT,
                    help="Stage directory to build (default .runstage).")
    ap.add_argument("--keep", action="store_true",
                    help="Accepted for compatibility; refreshing in place is "
                         "now the default.")
    ap.add_argument("--clean", action="store_true",
                    help="Delete the stage first. Refuses while a process is "
                         "running inside it.")
    args = ap.parse_args()

    # Refresh in place by default. Deleting and recreating the directory pulls
    # it out from under any `autofill_flow.py run` orchestrating from there:
    # the recreated directory is a different inode, so the live process's
    # os.getcwd() raises FileNotFoundError and the run dies between steps with
    # its remote work already done. Overwriting the files it reads at import
    # time is harmless by comparison -- Metaflow uploaded the code package when
    # the run was submitted.
    if args.clean and os.path.isdir(args.out):
        busy = _processes_in(args.out)
        if busy:
            sys.exit(f"--clean refuses: {len(busy)} process(es) are running in "
                     f"{args.out}:\n  " + "\n  ".join(busy) +
                     "\nWipe it after they finish, or re-stage without --clean.")
        shutil.rmtree(args.out)
    os.makedirs(args.out, exist_ok=True)

    src_bytes = n_src = 0
    for rel in tracked_files():
        if rel.split("/", 1)[0] in SHADOWING_DIRS:
            continue
        src = os.path.join(HERE, rel)
        if not os.path.isfile(src):
            continue            # deleted but still in the index
        dst = os.path.join(args.out, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
        src_bytes += os.path.getsize(src)
        n_src += 1

    data_bytes = 0
    missing = []
    for name in args.data:
        src = name if os.path.isabs(name) else os.path.join(args.data_dir, name)
        if not os.path.isfile(src):
            missing.append(src)
            continue
        # Flat at the stage root: dotraining.dataset_path() reads these by
        # bare name from the working directory.
        shutil.copy2(src, os.path.join(args.out, os.path.basename(name)))
        data_bytes += os.path.getsize(src)
    if missing:
        sys.exit("Dataset file(s) not found:\n  " + "\n  ".join(missing) +
                 "\n\nThese are not in git. See docs/retraining.md -- they live in "
                 "local-data/runs/ or the backup mirror.")

    print(f"Staged {args.out}")
    print(f"  source   {n_src:4d} tracked files   {src_bytes/MB:8.2f} MB")
    print(f"  data     {len(args.data):4d} dataset files   {data_bytes/MB:8.2f} MB")
    # Uncompressed; the tarball Metaflow actually uploads is smaller. The
    # point of the comparison is the order of magnitude, not the byte count.
    print(f"  staged   {'':4s}                  {(src_bytes+data_bytes)/MB:8.2f} MB"
          f"   (from the repo root it would be ~1259 MB)")
    print(f"\nNext:\n  cd {os.path.relpath(args.out, os.getcwd())} && "
          "python autofill_flow.py run ...   # see docs/retraining.md")


if __name__ == "__main__":
    main()
