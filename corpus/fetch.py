"""Pull the corpus shards from Hugging Face into corpus/data/.

The raw HTML is no longer in this repo -- the system of record is the dataset
`Mozilla/form-autofill-corpus`. A fresh clone has the code but no data; this
fetches the shards so `corpus.select` / `corpus.materialize` work.

    PYTHONPATH=. python -m corpus.fetch                 # latest on main
    PYTHONPATH=. python -m corpus.fetch --revision v1.0.1

Needs `huggingface-cli login` if the dataset is ever made private again.
"""
from __future__ import annotations

import argparse
import os
import shutil

REPO = "Mozilla/form-autofill-corpus"
HERE = os.path.dirname(os.path.abspath(__file__))
DEST = os.path.join(HERE, "data")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--revision", default="main",
                    help="tag, branch or sha (default: main). Use a tag for reproducibility.")
    ap.add_argument("--repo", default=REPO)
    a = ap.parse_args(argv)

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        raise SystemExit("pip install huggingface_hub")

    path = snapshot_download(repo_id=a.repo, repo_type="dataset",
                             revision=a.revision, allow_patterns=["data/*.parquet"])
    os.makedirs(DEST, exist_ok=True)
    n = 0
    for f in sorted(os.listdir(os.path.join(path, "data"))):
        if not f.endswith(".parquet"):
            continue
        # copy rather than symlink: the HF cache is content-addressed and a
        # later fetch of a different revision would silently repoint the links.
        shutil.copy(os.path.join(path, "data", f), os.path.join(DEST, f))
        n += 1
    print(f"fetched {n} shards from {a.repo}@{a.revision} -> {DEST}")
    print("\nNote: a training build must EXCLUDE qa_test -- six basenames exist in\n"
          "both the qa and qa_test pools. See the dataset card.")


if __name__ == "__main__":
    main()
