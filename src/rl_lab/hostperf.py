"""Host performance settings for long CPU-bound runs.

On Windows 11, processes started from background terminals can be placed under
"EcoQoS" power throttling (efficiency cores, reduced clock). For training workers this
made a PPO update ~2.5x slower on the development laptop (measured: 386 ms -> 151 ms per
512-sample forward+backward). Workers opt out of execution-speed throttling for
themselves; no administrator rights are needed and nothing system-wide changes.
"""

from __future__ import annotations

import ctypes
import sys

_PROCESS_POWER_THROTTLING = 4  # PROCESS_INFORMATION_CLASS.ProcessPowerThrottling
_EXECUTION_SPEED = 0x1  # PROCESS_POWER_THROTTLING_EXECUTION_SPEED


if sys.platform == "win32":

    def _disable_on_windows() -> bool:
        from ctypes import wintypes

        class _State(ctypes.Structure):
            _fields_ = [
                ("Version", wintypes.ULONG),
                ("ControlMask", wintypes.ULONG),
                ("StateMask", wintypes.ULONG),
            ]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.SetProcessInformation.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            ctypes.c_void_p,
            wintypes.DWORD,
        ]
        kernel32.SetProcessInformation.restype = wintypes.BOOL
        state = _State(1, _EXECUTION_SPEED, 0)
        ok = kernel32.SetProcessInformation(
            kernel32.GetCurrentProcess(),
            _PROCESS_POWER_THROTTLING,
            ctypes.byref(state),
            ctypes.sizeof(state),
        )
        return bool(ok)

else:

    def _disable_on_windows() -> bool:
        return False


def disable_power_throttling() -> bool:
    """Opt the current process out of Windows EcoQoS throttling. Returns True on success."""
    return _disable_on_windows()
