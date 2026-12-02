"""A real, read-only MCP server over stdio.

The server is intentionally small. It exposes three repository tools and has no
write path, no network client, and no credential. It is launched as a separate
process by ``app.mcp.access`` and speaks MCP over stdin/stdout — the same
protocol an external MCP server would use.

Run it directly for a manual check::

    python -m app.mcp.server --repo-root fixtures/repo
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer

from app.models.errors import PolicyViolation
from app.tools.policy import ALLOWED_EXTENSIONS, PathPolicy

_MAX_TEXT = 12_000
_MAX_FILES = 200


def _relative(repo_root: Path, path: Path) -> str:
    return str(path.resolve().relative_to(repo_root)).replace("\\", "/")


def _head(repo_root: Path) -> str | None:
    try:
        completed = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    value = completed.stdout.strip()
    return value if completed.returncode == 0 and value else None


def build_server(repo_root: Path) -> MCPServer:
    root = repo_root.resolve()
    policy = PathPolicy(root)
    server = MCPServer(
        "warptrace-readonly",
        version="0.2.0",
        instructions=(
            "Read-only tools over the repository under investigation. "
            "Paths are repository-relative. Nothing here can write or execute."
        ),
    )

    @server.tool()
    def read_repository_file(path: str) -> dict[str, Any]:
        """Read a UTF-8 text file inside the approved repository."""
        try:
            resolved = policy.require_existing(path)
            text = resolved.read_text(encoding="utf-8", errors="replace")
        except PolicyViolation as exc:
            return {"status": "error", "reason": str(exc)}
        return {
            "status": "ok",
            "path": _relative(root, resolved),
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "content": text[:_MAX_TEXT],
            "truncated": len(text) > _MAX_TEXT,
        }

    @server.tool()
    def list_repository_files(pattern: str = "**/*.py") -> dict[str, Any]:
        """List repository files matching a glob, limited to text/config types."""
        if not pattern or Path(pattern).is_absolute() or ".." in Path(pattern).parts:
            return {"status": "error", "reason": "pattern must be repository-relative"}

        matches = [
            path
            for path in sorted(root.glob(pattern))
            if path.is_file() and path.suffix.lower() in ALLOWED_EXTENSIONS and ".git" not in path.parts
        ]
        files = [_relative(root, path) for path in matches[:_MAX_FILES]]
        return {
            "status": "ok",
            "files": files,
            "count": len(matches),
            "truncated": len(matches) > _MAX_FILES,
        }

    @server.tool()
    def repository_summary() -> dict[str, Any]:
        """Summarise the repository: head revision and source/config counts."""
        python_files = [path for path in root.rglob("*.py") if path.is_file() and ".git" not in path.parts]
        config_files = [
            path
            for path in root.rglob("*")
            if path.is_file()
            and path.suffix.lower() in {".yaml", ".yml", ".json", ".toml", ".cfg", ".ini"}
            and ".git" not in path.parts
        ]
        return {
            "status": "ok",
            "root": str(root),
            "head": _head(root),
            "python_files": len(python_files),
            "config_files": len(config_files),
        }

    return server


def main() -> int:
    parser = argparse.ArgumentParser(description="WarpTrace read-only MCP server")
    parser.add_argument("--repo-root", required=True, type=Path)
    args = parser.parse_args()

    build_server(args.repo_root).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
