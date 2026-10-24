from __future__ import annotations

import json
import platform
import sys


def main() -> int:
    result = {"python": platform.python_version(), "executable": sys.executable}
    missing = []
    try:
        import torch

        result.update(torch=torch.__version__, cuda_available=torch.cuda.is_available())
        if torch.cuda.is_available():
            result["gpu"] = torch.cuda.get_device_name(0)
            result["vram_bytes"] = torch.cuda.get_device_properties(0).total_memory
    except ImportError as exc:
        result["torch_error"] = str(exc)
        missing.append("torch")
    try:
        from rdkit import Chem, rdBase
        molecule = Chem.MolFromSmiles("CCO")
        result["rdkit"] = rdBase.rdkitVersion
        result["rdkit_smoke"] = molecule is not None
    except Exception as exc:
        result["rdkit_error"] = f"{type(exc).__name__}: {exc}"
        missing.append("RDKit")
    try:
        import numpy, sklearn, yaml
        result.update(numpy=numpy.__version__, sklearn=sklearn.__version__, pyyaml=yaml.__version__)
    except ImportError as exc:
        result["dependency_error"] = str(exc)
        missing.append("numpy/scikit-learn/PyYAML")
    result["missing_requirements"] = missing
    print(json.dumps(result, indent=2))
    return 0 if not missing and result.get("rdkit_smoke") else 1


if __name__ == "__main__":
    raise SystemExit(main())
