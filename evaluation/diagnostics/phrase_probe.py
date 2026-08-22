"""Per-phrase corpus probes for the suspected label bugs (Q8, Q10, Q11, Q12).

Shows how many chunks contain each individual phrase and prints text
snippets so we can see the books' actual terminology.
"""
import re
import sys
from pathlib import Path

ROOT = Path(r"C:\Users\Admin\Downloads\K-STATE")
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from graph import all_chunks

PROBES = {
    8:  ["layer normalization", "layer norm", "layernorm", "batch normalization"],
    10: ["variational autoencoder", "vae", "encoder", "decoder", "autoencoder"],
    11: ["elbo", "evidence lower bound", "variational lower bound", "lower bound"],
    12: ["maximum likelihood", "maximum a posteriori", "map estimation", "mle"],
}

def norm(t: str) -> str:
    return re.sub(r"\s+", " ", t.lower())

chunks_n = [(d, norm(d.page_content)) for d in all_chunks]

for qid, phrases in PROBES.items():
    print(f"\n{'='*90}\nQ{qid}")
    for p in phrases:
        hits = [(d, c) for d, c in chunks_n if p in c]
        print(f"  '{p}': {len(hits)} chunks")
        if hits and p in ("layer normalization", "layer norm", "layernorm", "elbo",
                          "evidence lower bound", "variational lower bound",
                          "maximum a posteriori"):
            d, c = hits[0]
            i = c.find(p)
            src = d.metadata.get("source", "?")
            pg = d.metadata.get("page", "?")
            snippet = c[max(0, i-120):i+180]
            print(f"      e.g. {Path(str(src)).name} p{pg}: ...{snippet}...")
