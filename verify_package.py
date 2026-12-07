"""Quick verification helper for AutoCVD."""

from __future__ import annotations

import py_compile
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PACKAGE_ROOT = ROOT / "autocvd"

FILES = [
    ROOT / "launch_gui.py",
    ROOT / "headless_example.py",
    ROOT / "autocvd" / "__init__.py",
    ROOT / "autocvd" / "__main__.py",
    ROOT / "autocvd" / "agent" / "__init__.py",
    ROOT / "autocvd" / "agent" / "models.py",
    ROOT / "autocvd" / "agent" / "openai_backend.py",
    ROOT / "autocvd" / "agent" / "session.py",
    ROOT / "autocvd" / "agent" / "tooling.py",
    ROOT / "autocvd" / "chat" / "__init__.py",
    ROOT / "autocvd" / "chat" / "__main__.py",
    ROOT / "autocvd" / "chat" / "cli.py",
    ROOT / "autocvd" / "core" / "__init__.py",
    ROOT / "autocvd" / "core" / "api.py",
    ROOT / "autocvd" / "core" / "autofocus.py",
    ROOT / "autocvd" / "core" / "recipes.py",
    ROOT / "autocvd" / "core" / "sample_transfer.py",
    ROOT / "autocvd" / "core" / "schedule_logging.py",
    ROOT / "autocvd" / "gui" / "__init__.py",
    ROOT / "autocvd" / "gui" / "__main__.py",
    ROOT / "autocvd" / "gui" / "app.py",
    ROOT / "autocvd" / "gui" / "chat_dock.py",
    ROOT / "autocvd" / "gui" / "settings_migrations.py",
    ROOT / "autocvd" / "gui" / "robot_control.py",
    ROOT / "autocvd" / "gui" / "workers" / "__init__.py",
    ROOT / "autocvd" / "gui" / "workers" / "schedule_log_worker.py",
    ROOT / "autocvd" / "gui" / "workers" / "toupcam_worker.py",
    ROOT / "autocvd" / "gui" / "workers" / "video_stream_worker.py",
    ROOT / "autocvd" / "gui" / "workers" / "yudian_worker.py",
    ROOT / "autocvd" / "instruments" / "__init__.py",
    ROOT / "autocvd" / "instruments" / "alicat_comm.py",
    ROOT / "autocvd" / "instruments" / "meca500.py",
    ROOT / "autocvd" / "instruments" / "camera_vendor.py",
    ROOT / "autocvd" / "instruments" / "olympus_microscope.py",
    ROOT / "autocvd" / "instruments" / "priorII.py",
    ROOT / "autocvd" / "instruments" / "settings.py",
    ROOT / "autocvd" / "instruments" / "smart_motor.py",
    ROOT / "autocvd" / "instruments" / "yudian_comm.py",
    ROOT / "autocvd" / "mcp" / "__init__.py",
    ROOT / "autocvd" / "mcp" / "__main__.py",
    ROOT / "autocvd" / "mcp" / "prompts.py",
    ROOT / "autocvd" / "mcp" / "resources.py",
    ROOT / "autocvd" / "mcp" / "server.py",
    ROOT / "autocvd" / "mcp" / "tools.py",
]


def main():
    for path in FILES:
        py_compile.compile(str(path), doraise=True)

    sys.path.insert(0, str(ROOT))
    import autocvd  # noqa: F401
    from autocvd.core.api import AutoCVDSystem  # noqa: F401

    print("py_compile ok")
    print(f"autocvd.run_schedule exported: {hasattr(autocvd, 'run_schedule')}")
    print(f"autocvd.read_temperatures exported: {hasattr(autocvd, 'read_temperatures')}")
    print(f"autocvd.read_system_state exported: {hasattr(autocvd, 'read_system_state')}")

    from autocvd.chat import main as chat_main
    from autocvd.mcp import main as mcp_main

    print(f"autocvd.chat main imported: {callable(chat_main)}")
    print(f"autocvd.mcp main imported: {callable(mcp_main)}")
    print("imports ok")


if __name__ == "__main__":
    main()
