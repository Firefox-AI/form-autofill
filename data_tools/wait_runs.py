"""Poll Argo/Metaflow runs until all reach a terminal state, then exit.

Launched in the background so the harness re-invokes the assistant on completion.
NotFound = not yet registered (pod still scheduling) -> treated as pending.

Usage: .venv/bin/python data_tools/wait_runs.py b44w7 9cpvn gjbn6 n6v4v [--interval 120] [--max 7200]
"""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from metaflow import Run, namespace
from metaflow.exception import MetaflowNotFound

namespace("production:autofillflow-0-egrc")
args = [a for a in sys.argv[1:] if not a.startswith("--")]
opts = {a.split("=")[0].lstrip("-"): a.split("=")[1] for a in sys.argv[1:] if "=" in a}
interval = int(opts.get("interval", 120))
deadline = time.time() + int(opts.get("max", 7200))
rids = args

def state(rid):
    try:
        r = Run(f"AutofillFlow/argo-autofillflow-{rid}")
        if r.finished:
            return "DONE-ok" if r.successful else "DONE-FAIL"
        return "running"
    except MetaflowNotFound:
        return "pending"
    except Exception as e:
        return f"err:{type(e).__name__}"

while True:
    st = {rid: state(rid) for rid in rids}
    line = " | ".join(f"{rid}:{st[rid]}" for rid in rids)
    print(f"[{time.strftime('%H:%M:%S')}] {line}", flush=True)
    if all(st[rid].startswith("DONE") for rid in rids):
        print("ALL TERMINAL", flush=True)
        sys.exit(0 if all(st[rid] == "DONE-ok" for rid in rids) else 2)
    if time.time() > deadline:
        print("TIMEOUT waiting for runs", flush=True)
        sys.exit(3)
    time.sleep(interval)
