"""FastMCP server for AutoCVD."""

from __future__ import annotations

import argparse

from autocvd.core.api import AutoCVDSystem
from autocvd.bridge import DiscoveringGuiControlClient

from .prompts import register_prompts
from .resources import register_resources
from .tools import register_tools


def create_server(system=None):
    try:
        from fastmcp import FastMCP
    except ImportError as exc:
        raise RuntimeError(
            "FastMCP is not installed. Install the package dependencies with `uv sync`."
        ) from exc

    system = system or DiscoveringGuiControlClient()
    mcp = FastMCP("AutoCVD")
    register_tools(mcp, system=system)
    register_resources(mcp, system=system)
    register_prompts(mcp)
    return mcp


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Launch the AutoCVD MCP server.")
    parser.add_argument(
        "--transport",
        choices=["stdio", "http"],
        default="stdio",
        help="Transport to use when serving MCP.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Host for HTTP transport.")
    parser.add_argument("--port", type=int, default=8000, help="Port for HTTP transport.")
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Open hardware directly. Use only with the AutoCVD GUI closed.",
    )
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    system = AutoCVDSystem() if args.headless else DiscoveringGuiControlClient()
    mcp = create_server(system=system)
    if args.transport == "http":
        mcp.run(transport="http", host=args.host, port=args.port)
    else:
        mcp.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
