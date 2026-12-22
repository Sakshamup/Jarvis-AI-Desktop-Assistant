import re

# normalised spoken name -> (display name, what Windows should launch)
APPS = {
    "notepad": ("Notepad", "notepad"),
    "calculator": ("Calculator", "calc"),
    "calc": ("Calculator", "calc"),
    "paint": ("Paint", "mspaint"),
    "commandprompt": ("Command Prompt", "cmd"),
    "cmd": ("Command Prompt", "cmd"),
    "taskmanager": ("Task Manager", "taskmgr"),
    "settings": ("Settings", "ms-settings:"),
    "vscode": ("VS Code", "code"),
    "visualstudiocode": ("VS Code", "code"),
    "word": ("Word", "winword"),
    "excel": ("Excel", "excel"),
    "powerpoint": ("PowerPoint", "powerpnt"),
}


def resolve_app(name: str):
    """Return (display name, target) for an allowed app, else None."""
    n = re.sub(r"\b(the|my|app|application|program)\b", "", name.lower())
    return APPS.get(re.sub(r"[^a-z0-9]", "", n))