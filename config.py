"""Shared bootstrap — imported first by every module.

Installs the stdout-safe print guard (Streamlit can detach stdout) and loads
the .env once, so import order never affects env availability.
"""
import builtins

from dotenv import load_dotenv

# Safe print wrapper — prevents OSError when Streamlit detaches stdout.
_original_print = builtins.print


def _safe_print(*args, **kwargs):
    try:
        _original_print(*args, **kwargs)
    except OSError:
        pass


builtins.print = _safe_print

load_dotenv()
