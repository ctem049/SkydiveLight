"""CPU-only public API fixtures."""

# With "discover -s tests" unittest imports this directory as top-level
# server. Keep the application's subpackages visible under that invocation.
if __name__ == "server":
    from pathlib import Path

    __path__.append(str(Path(__file__).resolve().parents[2] / "server"))
