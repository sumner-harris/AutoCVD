"""GUI package for the AutoCVD application."""

def main(*args, **kwargs):
    from .__main__ import main as gui_main
    return gui_main(*args, **kwargs)


def __getattr__(name):
    # GUI helpers must be importable without loading the production window,
    # camera DLL, or plotting backend. Keep the public App import compatible.
    if name == "App":
        from .app import App
        return App
    raise AttributeError(name)

__all__ = ["App", "main"]
