import ctypes
import os
import re
from ctypes import wintypes

user32 = ctypes.WinDLL("user32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
dwmapi = ctypes.WinDLL("dwmapi")

SW_MAXIMIZE, SW_MINIMIZE, SW_RESTORE = 3, 6, 9
WM_CLOSE = 0x0010
VK_TAB, VK_MENU, VK_LWIN, VK_D = 0x09, 0x12, 0x5B, 0x44
KEYEVENTF_KEYUP = 0x0002
GWL_EXSTYLE, WS_EX_TOOLWINDOW = -20, 0x80
DWMWA_CLOAKED = 14
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
TH32CS_SNAPPROCESS = 0x2

WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
user32.EnumWindows.argtypes = [WNDENUMPROC, wintypes.LPARAM]
user32.IsWindowVisible.argtypes = [wintypes.HWND]
user32.IsIconic.argtypes = [wintypes.HWND]
user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
user32.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
user32.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
user32.GetWindowLongW.restype = ctypes.c_long
user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
user32.SetForegroundWindow.argtypes = [wintypes.HWND]
user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
dwmapi.DwmGetWindowAttribute.argtypes = [wintypes.HWND, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD]
kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
kernel32.OpenProcess.restype = wintypes.HANDLE
kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
kernel32.QueryFullProcessImageNameW.argtypes = [
    wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)]
kernel32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE


class PROCESSENTRY32W(ctypes.Structure):
    _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD),
                ("th32ProcessID", wintypes.DWORD), ("th32DefaultHeapID", ctypes.c_size_t),
                ("th32ModuleID", wintypes.DWORD), ("cntThreads", wintypes.DWORD),
                ("th32ParentProcessID", wintypes.DWORD), ("pcPriClassBase", wintypes.LONG),
                ("dwFlags", wintypes.DWORD), ("szExeFile", ctypes.c_wchar * 260)]


kernel32.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESSENTRY32W)]
kernel32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESSENTRY32W)]

HIDDEN_CLASSES = {"Progman", "Shell_TrayWnd", "Shell_SecondaryTrayWnd", "WorkerW"}
BROWSERS = {"chrome.exe", "msedge.exe", "firefox.exe", "brave.exe", "opera.exe", "iexplore.exe"}
EXPLORER = "<explorer>"          # File Explorer windows are matched by window class

ALIASES = {
    "vscode": ["code.exe"], "visualstudiocode": ["code.exe"], "code": ["code.exe"],
    "chrome": ["chrome.exe"], "googlechrome": ["chrome.exe"],
    "edge": ["msedge.exe"], "microsoftedge": ["msedge.exe"], "firefox": ["firefox.exe"],
    "fileexplorer": [EXPLORER], "explorer": [EXPLORER], "files": [EXPLORER],
    "calculator": ["calculator"], "calc": ["calculator"],
    "notepad": ["notepad.exe"], "paint": ["mspaint.exe"],
    "word": ["winword.exe"], "excel": ["excel.exe"], "powerpoint": ["powerpnt.exe"],
    "settings": ["settings"], "taskmanager": ["taskmgr.exe"],
    "commandprompt": ["cmd.exe"], "cmd": ["cmd.exe"],
    "terminal": ["windowsterminal.exe"], "powershell": ["powershell.exe"],
}


def _proc_name(pid):
    h = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not h:
        return ""
    try:
        buf = ctypes.create_unicode_buffer(1024)
        size = wintypes.DWORD(1024)
        if kernel32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(size)):
            return os.path.basename(buf.value).lower()
    finally:
        kernel32.CloseHandle(h)
    return ""


def windows():
    """Visible top-level app windows, most recently used first."""
    found = []

    def cb(hwnd, _):
        try:
            if not user32.IsWindowVisible(hwnd):
                return True
            n = user32.GetWindowTextLengthW(hwnd)
            if n == 0 or user32.GetWindowLongW(hwnd, GWL_EXSTYLE) & WS_EX_TOOLWINDOW:
                return True
            cloaked = wintypes.DWORD(0)
            dwmapi.DwmGetWindowAttribute(hwnd, DWMWA_CLOAKED, ctypes.byref(cloaked),
                                         ctypes.sizeof(cloaked))
            if cloaked.value:
                return True
            title = ctypes.create_unicode_buffer(n + 1)
            user32.GetWindowTextW(hwnd, title, n + 1)
            cls = ctypes.create_unicode_buffer(256)
            user32.GetClassNameW(hwnd, cls, 256)
            if cls.value in HIDDEN_CLASSES:
                return True
            pid = wintypes.DWORD()
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            found.append({"hwnd": hwnd, "title": title.value, "cls": cls.value,
                          "pid": pid.value, "proc": _proc_name(pid.value)})
        except Exception:
            pass
        return True

    user32.EnumWindows(WNDENUMPROC(cb), 0)
    return found


def _ancestors():
    """This process and all its parents (the terminal / editor running Jarvis)."""
    parents = {}
    snap = kernel32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
    if snap and snap != ctypes.c_void_p(-1).value:
        try:
            e = PROCESSENTRY32W()
            e.dwSize = ctypes.sizeof(e)
            ok = kernel32.Process32FirstW(snap, ctypes.byref(e))
            while ok:
                parents[e.th32ProcessID] = e.th32ParentProcessID
                ok = kernel32.Process32NextW(snap, ctypes.byref(e))
        finally:
            kernel32.CloseHandle(snap)
    chain, pid = set(), os.getpid()
    while pid and pid not in chain:
        chain.add(pid)
        pid = parents.get(pid, 0)
    return chain


def _hit(w, term):
    if term == EXPLORER:
        return w["cls"] == "CabinetWClass"
    if term.endswith(".exe"):
        return w["proc"] == term
    return term in w["title"].lower() or term in w["proc"]


def find(name):
    q = re.sub(r"\b(the|my|app|application|program|window|windows)\b", " ", name.lower())
    q = " ".join(q.split())
    key = re.sub(r"[^a-z0-9]", "", q)
    terms = ALIASES.get(key) or ([q] if q else [])
    return [w for w in windows() if any(_hit(w, t) for t in terms)] if terms else []


def _protected(w, ancestors):
    if w["pid"] in ancestors or w["proc"] in BROWSERS:
        return True
    return w["proc"] == "explorer.exe" and w["cls"] != "CabinetWClass"


def _key(vk, up=False):
    user32.keybd_event(vk, 0, KEYEVENTF_KEYUP if up else 0, 0)


def _focus(hwnd):
    if user32.IsIconic(hwnd):
        user32.ShowWindow(hwnd, SW_RESTORE)
    _key(VK_MENU)                       # tapping Alt lets Windows allow the focus change
    _key(VK_MENU, up=True)
    return bool(user32.SetForegroundWindow(hwnd))


def switch(name=""):
    if not name.strip():                # no name: go back to the previous window (Alt+Tab)
        _key(VK_MENU); _key(VK_TAB); _key(VK_TAB, up=True); _key(VK_MENU, up=True)
        return "Switching to the previous window."
    wins = find(name)
    if not wins:
        return f"I can't find an open window for {name}."
    if _focus(wins[0]["hwnd"]):
        return f"Switching to {name}."
    return f"I found {name}, but Windows wouldn't bring it to the front. Please try again."


def act(action, name):
    action = action.lower().strip()
    wins = find(name)
    if not wins:
        return f"I can't find an open window for {name}."
    if action in ("minimize", "maximize", "restore"):
        code = {"minimize": SW_MINIMIZE, "maximize": SW_MAXIMIZE, "restore": SW_RESTORE}[action]
        user32.ShowWindow(wins[0]["hwnd"], code)
        if action != "minimize":
            _focus(wins[0]["hwnd"])
        return {"minimize": "Minimized", "maximize": "Maximized", "restore": "Restored"}[action] + f" {name}."
    if action == "close":
        anc = _ancestors()
        safe = [w for w in wins if not _protected(w, anc)]
        if not safe:
            return "I can't close that one, because it's running Jarvis or my browser."
        user32.PostMessageW(safe[0]["hwnd"], WM_CLOSE, 0, 0)
        return f"Closing {name}."
    return "I can minimize, maximize, restore or close a window."


def show_desktop():
    _key(VK_LWIN); _key(VK_D); _key(VK_D, up=True); _key(VK_LWIN, up=True)
    return "Showing the desktop."