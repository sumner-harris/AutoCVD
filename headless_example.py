"""Tiny example of the new headless API surface."""

from autocvd.core.api import AutoCVDSystem


def main():
    system = AutoCVDSystem()
    print("Current temperatures:", system.read_temperatures())
    print("Current stage:", system.get_stage_xy())
    print("Current objective:", system.get_objective())


if __name__ == "__main__":
    main()
