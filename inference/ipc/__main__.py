"""Serve one explicitly configured vLLM backend over a private Unix socket."""

import argparse
import asyncio
import json
from pathlib import Path

from ..models import Model
from .serve import serve


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", required=True, type=Path)
    parser.add_argument("--lease", required=True)
    parser.add_argument("--model", required=True, choices=tuple(m.name.lower() for m in Model))
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--version", required=True)
    parser.add_argument("--profile", required=True, type=Path)
    args = parser.parse_args()
    options = json.loads(args.profile.read_text(encoding="utf-8"))
    await serve(Model[args.model.upper()], args.weights, args.version, args.lease,
                options, path=args.socket)


if __name__ == "__main__":
    asyncio.run(main())
