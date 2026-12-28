# -*- coding: utf-8 -*-
"""Build IJMLC_submission_source.zip from an explicit file whitelist."""
import os
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER = os.path.join(ROOT, "paper")
OUT = os.path.join(PAPER, "IJMLC_submission_source.zip")

FILES = [
    "main.tex",
    "main.bbl",
    "references.bib",
    "sn-jnl.cls",
    "sn-mathphys-num.bst",
    "main.pdf",
    "figures/fig1_forest.pdf",
    "figures/fig2_eta_curves.pdf",
    "figures/fig3_heatmap_delta.pdf",
    "figures/fig4_two_part.pdf",
    "figures/fig5_diagnostics.pdf",
    "figures/figH1_heatmap_absolute.pdf",
]

missing = [f for f in FILES if not os.path.isfile(os.path.join(PAPER, f))]
if missing:
    raise SystemExit("Missing whitelist files: " + ", ".join(missing))

if os.path.exists(OUT):
    os.remove(OUT)
with zipfile.ZipFile(OUT, "w", compression=zipfile.ZIP_DEFLATED) as z:
    for f in FILES:
        # fixed timestamp for reproducible archives
        info = zipfile.ZipInfo(f, date_time=(2026, 12, 28, 0, 0, 0))
        info.compress_type = zipfile.ZIP_DEFLATED
        with open(os.path.join(PAPER, f), "rb") as fh:
            z.writestr(info, fh.read())
print(f"wrote {OUT} with {len(FILES)} files")
