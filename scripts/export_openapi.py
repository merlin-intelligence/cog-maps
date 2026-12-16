"""Write the API's OpenAPI schema to frontend/openapi.json (or the given path).

The front end's API types are generated from that file (``npm run gen:api``);
CI checks both are up to date with the API.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from cogmaps.api.app import create_app

DEFAULT_OUTPUT = Path(__file__).resolve().parent.parent / "frontend" / "openapi.json"


def main() -> None:
    output = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUTPUT
    schema = create_app().openapi()
    output.write_text(json.dumps(schema, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
