"""Verify original source fingerprints and Python syntax without executing training code."""
import ast
import hashlib
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    inventory=json.loads((ROOT/"provenance/source_inventory.json").read_text())
    pinned=json.loads((ROOT/"experiments/recorded_hashes.json").read_text())
    ext=set()
    local={Path(n).stem for n in inventory if n.endswith(".py")}
    for name, info in inventory.items():
        p=ROOT/name
        if digest(p)!=info["sha256"]:
            raise ValueError(f"Source changed: {name}")
        if p.suffix==".py":
            tree=ast.parse(p.read_bytes(),filename=name)
            compile(tree,name,"exec")
            imports={a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n,ast.Import) for a in n.names}
            imports|={n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n,ast.ImportFrom) and n.module}
            ext |= imports-local-set(sys.stdlib_module_names)
    for name, ref in pinned.items():
        if digest(ROOT/"experiments"/name)!=ref:
            raise ValueError(f"Recorded production fingerprint changed: {name}")
    print(f"Verified {len(inventory)} original/source files and {len(pinned)} production hashes.")
    print("Detected external import roots:", ", ".join(sorted(ext)))
    print("All inventoried Python source files compile. No original script was executed.")

if __name__=="__main__":
    main()
