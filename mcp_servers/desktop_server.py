import os
from pathlib import Path

from mcp.server.fastmcp import FastMCP
import sys
import re
import ctypes
from datetime import datetime
import subprocess
import platform


sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import winmanager as wm
from backend.appcatalog import resolve_app

mcp = FastMCP("jarvis-desktop")

FOLDERS = {
    "downloads": "Downloads",
    "documents": "Documents",
    "desktop": "Desktop",
    "videos": "Videos",
    "pictures": "Pictures",
    "music": "Music",
}

EXTS = {
    "video": {".mp4", ".mkv", ".avi", ".mov", ".wmv", ".webm", ".m4v"},
    "audio": {".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg"},
    "image": {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp"},
    "document": {".pdf", ".docx", ".doc", ".txt", ".pptx", ".ppt", ".xlsx", ".csv", ".md"},
}
ALL_EXTS = set().union(*EXTS.values())

ROOT_NAMES = ["Videos", "Downloads", "Desktop", "Documents", "Music", "Pictures"]
EXTRA_ROOTS = []      # add more folders here, e.g. [Path(r"D:\Movies")]
SKIP_DIRS = {"node_modules", "venv", ".venv", ".git", "__pycache__", "appdata"}


def _roots():
    homes = [Path.home()] + [p for p in Path.home().glob("OneDrive*") if p.is_dir()]
    out = []
    for h in homes:
        for n in ROOT_NAMES:
            p = h / n
            if p.is_dir() and p not in out:
                out.append(p)
    return out + [p for p in EXTRA_ROOTS if p.is_dir()]


def _files():
    count = 0
    for root in _roots():
        for dirpath, dirnames, filenames in os.walk(root):
            depth = len(Path(dirpath).relative_to(root).parts)
            dirnames[:] = [] if depth >= 4 else [
                d for d in dirnames if d.lower() not in SKIP_DIRS and not d.startswith(".")]
            for f in filenames:
                count += 1
                if count > 40000:        # safety cap so a huge disk can't hang Jarvis
                    return
                yield Path(dirpath) / f


def _tokens(s):
    return re.findall(r"[a-z0-9]+", s.lower())


def _search(name, kind="any", limit=5):
    """Best-matching files (as Paths) for a spoken name."""
    exts = EXTS.get(kind, ALL_EXTS)
    q = _tokens(name)
    if not q:
        return []
    hits = []
    for p in _files():
        if p.suffix.lower() not in exts:
            continue
        toks = _tokens(p.stem)
        matched = sum(1 for w in q if any(w in t for t in toks))
        ratio = matched / len(q)
        if ratio < 0.6:
            continue
        score = ratio * 10 - len(p.stem) / 100
        if toks == q:
            score += 5                      # exact name match
        try:
            score += p.stat().st_mtime / 1e10   # tiny bonus for newer files
        except OSError:
            pass
        hits.append((score, p))
    hits.sort(key=lambda h: h[0], reverse=True)
    return [p for _, p in hits[:limit]]


@mcp.tool()
def find_files(name: str, kind: str = "any") -> str:
    """Search the user's Videos, Downloads, Desktop, Documents, Music and
    Pictures folders. kind is one of: video, audio, image, document, any."""
    kind = kind if kind in EXTS else "any"
    hits = _search(name, kind, limit=5)
    if not hits:
        return f"I couldn't find a {'file' if kind == 'any' else kind} matching {name}."
    return "I found: " + " ".join(f"{i}. {p.name}." for i, p in enumerate(hits, 1))


@mcp.tool()
def open_file(name: str, kind: str = "any") -> str:
    """Open the best-matching media or document file in its default app.
    kind is one of: video, audio, image, document, any."""
    kind = kind if kind in EXTS else "any"
    hits = _search(name, kind, limit=1)
    if not hits:
        return f"I couldn't find a {'file' if kind == 'any' else kind} matching {name}."
    try:
        os.startfile(str(hits[0]))
        return f"Opening {hits[0].name}."
    except OSError:
        return f"I couldn't open {hits[0].name}."

@mcp.tool()
def open_file_explorer(location: str = "") -> str:
    """Open Windows File Explorer. location can be empty (default window) or
    one of: downloads, documents, desktop, videos, pictures, music."""
    key = location.lower().strip()
    if not key:
        os.startfile("explorer")
        return "Opened File Explorer."
    if key in FOLDERS:
        path = Path.home() / FOLDERS[key]
        if path.exists():
            os.startfile(str(path))
            return f"Opened {key} in File Explorer."
        return f"The {key} folder doesn't exist on this PC."
    return f"I can't open '{location}'. Try downloads, documents, desktop, videos, pictures or music."

@mcp.tool()
def open_app(name: str) -> str:
    """Open an allowed desktop app: Notepad, Calculator, Paint, Command
    Prompt, Task Manager, Settings, VS Code, Word, Excel or PowerPoint."""
    found = resolve_app(name)
    if not found:
        return f"I can't open {name} yet."
    label, target = found
    try:
        os.startfile(target)
        return f"Opening {label}."
    except FileNotFoundError:
        return f"{label} doesn't seem to be installed."
    except OSError:
        return f"I couldn't open {label}."

VK_VOLUME_MUTE, VK_VOLUME_DOWN, VK_VOLUME_UP = 0xAD, 0xAE, 0xAF
KEYEVENTF_KEYUP = 0x0002


def _press(vk, times=1):
    for _ in range(times):
        ctypes.windll.user32.keybd_event(vk, 0, 0, 0)
        ctypes.windll.user32.keybd_event(vk, 0, KEYEVENTF_KEYUP, 0)


@mcp.tool()
def volume(action: str, amount: int = 5) -> str:
    """Change the PC volume. action is up, down or mute (mute toggles).
    amount is the number of steps for up/down; each step is about 2 percent."""
    action = action.lower().strip()
    steps = max(1, min(int(amount), 25))
    if action == "up":
        _press(VK_VOLUME_UP, steps)
        return "Volume up."
    if action == "down":
        _press(VK_VOLUME_DOWN, steps)
        return "Volume down."
    if action == "mute":
        _press(VK_VOLUME_MUTE)
        return "Toggled mute."
    return "I can only turn the volume up, down or mute it."


class _PowerStatus(ctypes.Structure):
    _fields_ = [("ACLineStatus", ctypes.c_ubyte), ("BatteryFlag", ctypes.c_ubyte),
                ("BatteryLifePercent", ctypes.c_ubyte), ("SystemStatusFlag", ctypes.c_ubyte),
                ("BatteryLifeTime", ctypes.c_ulong), ("BatteryFullLifeTime", ctypes.c_ulong)]


@mcp.tool()
def battery_status() -> str:
    """Tell the battery level and whether the PC is charging."""
    s = _PowerStatus()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(s)):
        return "I couldn't read the battery status."
    if s.BatteryFlag == 128:
        return "This PC has no battery."
    if s.BatteryLifePercent == 255:
        return "I couldn't read the battery level."
    if s.BatteryFlag & 8:
        state = "and charging"
    elif s.ACLineStatus == 1:
        state = "and plugged in"
    else:
        state = "on battery power"
    return f"Battery is at {s.BatteryLifePercent} percent {state}."


@mcp.tool()
def take_screenshot() -> str:
    """Take a screenshot of the whole screen and save it in Pictures."""
    try:
        from PIL import ImageGrab
    except ImportError:
        return "Screenshots need the pillow package. Please install it."
    folder = Path.home() / "Pictures" / "Jarvis Screenshots"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"screenshot_{datetime.now():%Y%m%d_%H%M%S}.png"
    ImageGrab.grab(all_screens=True).save(path)
    return "Screenshot saved in your Pictures folder."


@mcp.tool()
def lock_screen() -> str:
    """Lock the PC screen."""
    ctypes.windll.user32.LockWorkStation()
    return "Locking the screen."


SETTINGS = {
    "wifi": "ms-settings:network-wifi", "bluetooth": "ms-settings:bluetooth",
    "display": "ms-settings:display", "sound": "ms-settings:sound",
    "battery": "ms-settings:batterysaver", "network": "ms-settings:network",
}


@mcp.tool()
def open_settings(page: str = "") -> str:
    """Open Windows Settings. page is empty or one of: wifi, bluetooth,
    display, sound, battery, network."""
    key = re.sub(r"[^a-z]", "", page.lower())
    if not key:
        os.startfile("ms-settings:")
        return "Opening Settings."
    if key in SETTINGS:
        os.startfile(SETTINGS[key])
        return f"Opening {page.strip()} settings."
    return "I can open wifi, bluetooth, display, sound, battery or network settings."

NO_WINDOW = 0x08000000

SHUTDOWN_EXE = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"),
                            "System32", "shutdown.exe")

def _env():
    e = dict(os.environ)
    e.setdefault("COMPUTERNAME", platform.node())
    e.setdefault("WINDIR", e.get("SystemRoot", r"C:\Windows"))
    return e

def _shutdown_cmd(*args):
    cmd = [SHUTDOWN_EXE, *args]
    print("[desktop] running:", cmd, file=sys.stderr)      # stderr is safe for MCP
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, env=_env(),
                           stdin=subprocess.DEVNULL, creationflags=NO_WINDOW)
    except OSError as e:
        return -1, str(e)
    out = (r.stderr or r.stdout or "").strip()
    print(f"[desktop] code={r.returncode} out={out[:80]!r}", file=sys.stderr)
    return r.returncode, out


@mcp.tool()
def power_action(action: str) -> str:
    """Shut down or restart the PC after a 15 second delay. action is
    shutdown or restart."""
    flag = {"shutdown": "/s", "restart": "/r"}.get(action.lower().strip())
    if not flag:
        return "I can only shut down or restart."
    code, _ = _shutdown_cmd(flag, "/t", "15")
    if code == 0:
        word = "Shutting down" if flag == "/s" else "Restarting"
        return f"{word} in 15 seconds. Say cancel shutdown to stop it."
    if code == 1190:
        return "A shutdown is already scheduled. Say cancel shutdown to stop it."
    return f"I couldn't start that. Windows said code {code}."


@mcp.tool()
def cancel_power() -> str:
    """Cancel a scheduled shutdown or restart."""
    code, _ = _shutdown_cmd("/a")
    if code == 0:
        return "Cancelled. Your PC will stay on."
    return "There's nothing to cancel right now."

@mcp.tool()
def switch_window(name: str = "") -> str:
    """Bring an open app window to the front, for example notepad, vscode,
    calculator or file explorer. An empty name goes back to the previous window."""
    return wm.switch(name)


@mcp.tool()
def window_action(action: str, name: str) -> str:
    """Minimize, maximize, restore or close an app window. action is one of
    minimize, maximize, restore, close."""
    return wm.act(action, name)


@mcp.tool()
def show_desktop() -> str:
    """Show the desktop (press again to bring the windows back)."""
    return wm.show_desktop()

POWERSHELL = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"),
                          "System32", "WindowsPowerShell", "v1.0", "powershell.exe")


def _powershell(script, timeout=25):
    """Run a Windows PowerShell script; returns (exit code, stdout)."""
    try:
        r = subprocess.run([POWERSHELL, "-NoProfile", "-NonInteractive", "-Command", script],
                           capture_output=True, text=True, env=_env(),
                           stdin=subprocess.DEVNULL, creationflags=NO_WINDOW, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return -1, ""
    return r.returncode, (r.stdout or "").strip()


def _get_brightness():
    code, out = _powershell(
        "(Get-WmiObject -Namespace root/WMI -Class WmiMonitorBrightness).CurrentBrightness")
    nums = re.findall(r"\d+", out)
    return int(nums[0]) if code == 0 and nums else None


@mcp.tool()
def brightness(action: str, amount: int = 10) -> str:
    """Change the screen brightness of a laptop display. action is up, down,
    set or status. amount is the step in percent for up/down, or the target
    level in percent for set."""
    action = action.lower().strip()
    cur = _get_brightness()
    if cur is None:
        return ("I can't control the brightness of this display. Built-in laptop "
                "screens work, but external monitors usually don't.")
    if action == "status":
        return f"Brightness is {cur} percent."
    amount = max(0, min(int(amount), 100))
    if action == "up":
        target = cur + amount
    elif action == "down":
        target = cur - amount
    elif action == "set":
        target = amount
    else:
        return "I can turn the brightness up or down, or set it to a level."
    target = max(5, min(100, target))        # never fully dark
    code, _ = _powershell(
        "(Get-WmiObject -Namespace root/WMI -Class WmiMonitorBrightnessMethods)"
        f".WmiSetBrightness(1,{target})")
    if code != 0:
        return "I couldn't change the brightness."
    return f"Brightness is now {target} percent."


_BT_SCRIPT = r"""
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]
Function Await($WinRtTask, $ResultType) {
    $asTask = $asTaskGeneric.MakeGenericMethod($ResultType)
    $netTask = $asTask.Invoke($null, @($WinRtTask))
    $netTask.Wait(-1) | Out-Null
    $netTask.Result
}
[Windows.Devices.Radios.Radio,Windows.System.Devices,ContentType=WindowsRuntime] | Out-Null
[Windows.Devices.Radios.RadioAccessStatus,Windows.System.Devices,ContentType=WindowsRuntime] | Out-Null
[Windows.Devices.Radios.RadioState,Windows.System.Devices,ContentType=WindowsRuntime] | Out-Null
Await ([Windows.Devices.Radios.Radio]::RequestAccessAsync()) ([Windows.Devices.Radios.RadioAccessStatus]) | Out-Null
$radios = Await ([Windows.Devices.Radios.Radio]::GetRadiosAsync()) ([System.Collections.Generic.IReadOnlyList[Windows.Devices.Radios.Radio]])
$bt = $radios | Where-Object { $_.Kind -eq 'Bluetooth' }
if (-not $bt) { Write-Output 'NONE'; exit 0 }
if ('__STATE__' -ne 'Status') {
    Await ($bt.SetStateAsync('__STATE__')) ([Windows.Devices.Radios.RadioAccessStatus]) | Out-Null
    $radios = Await ([Windows.Devices.Radios.Radio]::GetRadiosAsync()) ([System.Collections.Generic.IReadOnlyList[Windows.Devices.Radios.Radio]])
    $bt = $radios | Where-Object { $_.Kind -eq 'Bluetooth' }
}
Write-Output ('STATE:' + $bt.State)
"""


@mcp.tool()
def bluetooth(action: str) -> str:
    """Turn Bluetooth on or off, or check whether it is on. action is on,
    off or status."""
    action = action.lower().strip()
    if action not in ("on", "off", "status"):
        return "I can turn Bluetooth on or off, or check its status."
    state = {"on": "On", "off": "Off", "status": "Status"}[action]
    code, out = _powershell(_BT_SCRIPT.replace("__STATE__", state), timeout=40)
    if code != 0 or not out:
        return "I couldn't reach Bluetooth. You can try the Bluetooth settings page."
    if "NONE" in out:
        return "This PC doesn't seem to have a Bluetooth radio."
    m = re.search(r"STATE:(\w+)", out)
    if not m:
        return "I couldn't read the Bluetooth status."
    now = m.group(1)
    if action == "status":
        return f"Bluetooth is {now.lower()}."
    if now.lower() != action:
        return "Windows didn't let me change Bluetooth. Try the Bluetooth settings page."
    return f"Bluetooth is now {action}."

if __name__ == "__main__":
    mcp.run()   # stdio transport