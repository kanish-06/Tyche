#!/usr/bin/env python3
"""Export FastAPI OpenAPI schema to web/openapi.json for type generation.

Run from repo root: python web/scripts/export-openapi.py
"""

import json
import sys
from pathlib import Path

# Add repo root to path so we can import api.main
REPO_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from api.main import create_app  # noqa: E402


def main() -> int:
    app = create_app()
    openapi_schema = app.openapi()

    output_path = REPO_ROOT / "web" / "openapi.json"
    output_path.write_text(json.dumps(openapi_schema, indent=2, sort_keys=True))
    print(f"OpenAPI schema written to {output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
