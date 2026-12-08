"""Central path configuration for the Bio-CPD reproduction scripts.

All scripts resolve their data and output paths through the two roots below, so
the code is portable without editing individual files.  The expected workspace
layout is documented in SETUP.md.

Environment variables
---------------------
BIOCPD_ROOT
    Dataset workspace containing ``simulated/``, ``periodontitis/``, ``dfu/``,
    ``crc/``, ``gastric/``, ``aging/`` and the generated ``derived/`` tree.
    Default: ``<repo>/workspace``.
BIOCPD_RESULTS
    Directory for analysis outputs.  Default: ``<repo>/results``.

See SETUP.md for the expected directory tree and data accessions.
"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parent
BASE = Path(os.environ.get("BIOCPD_ROOT", REPO / "workspace"))
RESULTS = Path(os.environ.get("BIOCPD_RESULTS", REPO / "results"))

__all__ = ["REPO", "BASE", "RESULTS"]
