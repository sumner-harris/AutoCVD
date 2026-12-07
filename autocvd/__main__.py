import sys


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    mode = argv[0] if argv else "gui"

    if mode == "gui":
        from autocvd.gui.__main__ import main as gui_main

        return gui_main()
    if mode == "chat":
        from autocvd.chat.__main__ import main as chat_main

        return chat_main(argv[1:])
    if mode == "mcp":
        from autocvd.mcp.__main__ import main as mcp_main

        return mcp_main(argv[1:])

    raise SystemExit(f"Unknown autocvd mode: {mode!r}")


if __name__ == "__main__":
    raise SystemExit(main())
