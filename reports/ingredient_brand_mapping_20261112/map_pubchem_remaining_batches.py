"""Resume PubChem structure resolution for remaining 100-record batches."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MAPPER = HERE / "map_pubchem_batch.py"

for batch in range(4, 11):
    print(f"Starting PubChem batch {batch}/10", flush=True)
    subprocess.run([sys.executable, str(MAPPER), "--batch", str(batch), "--batch-size", "100", "--workers", "4"], check=True)
