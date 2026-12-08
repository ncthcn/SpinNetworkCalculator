"""
Run one Tkinter GUI tool in its own Python process.

Called by src/api.py (display, modify, transition_to, new_network) through
subprocess.run.  Each GUI gets a fresh process, so Tk lives and dies with it.

Why a separate process?
    On macOS, Tk ties a process-wide event handler to the first Tcl
    interpreter it creates.  Creating and destroying tk.Tk() repeatedly
    inside a long-lived Jupyter kernel leaves that handler pointing at a
    freed interpreter, and a later Dock click / app activation segfaults
    the kernel (EXC_BAD_ACCESS in Tcl_FindCommand).  In C++ terms: a global
    singleton holding a dangling pointer.  A child process cannot crash the
    kernel, whatever Tk does.

Usage
-----
    python scripts/gui_runner.py inspect    <graph.graphml>
    python scripts/gui_runner.py modify     <graph.graphml>   # edited in place
    python scripts/gui_runner.py transition <input.graphml>   # outputs next to it
    python scripts/gui_runner.py new        <output.graphml>  # written on Save
"""

import os
import sys

# Make "from scripts.X import ..." and "from src.X import ..." work no matter
# which directory the parent process was started from.
_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)


def _open_inspector(root, path):
    """Read-only viewer for the graph stored at `path`."""
    from scripts.inspect_graph import GraphInspector

    GraphInspector(root, path)


def _open_modifier(root, path):
    """Editor that overwrites `path` when the user saves."""
    from scripts.modify_graph import GraphModifier

    GraphModifier(root, path)


def _open_transition(root, path):
    """Transition tool; writes transition_to_graph.* next to `path`."""
    from scripts.transition_to import TransitionTool

    TransitionTool(root, path)


def _open_new_editor(root, path):
    """
    Blank drawing editor.  On Save, the drawn graph is also written to `path`
    so the parent process can read it back (it cannot see our memory).
    """
    from scripts.graph import GraphEditor
    from src.api import _save_graphml  # handles tuples / sympy -> strings

    class _SavingEditor(GraphEditor):
        def save_graph(self):
            # Write before super(): the parent's save closes the window.
            if len(self.graph.nodes()) > 0:
                _save_graphml(self.graph, path)
            super().save_graph()

    _SavingEditor(root)


def _bring_to_front(root):
    """
    Show the window above VSCode / the browser.

    macOS only brings a new app to the front when the user launched it.  This
    process was started by a background Jupyter kernel, so without this its
    window opens *behind* the editor and the notebook cell seems to hang.
    "-topmost" floats the window above every other app; it is switched off
    again after 300 ms so that the tool's own dialogs (message boxes, file
    pickers) are not hidden underneath it.
    """
    root.lift()
    root.attributes("-topmost", True)
    root.after(300, lambda: root.attributes("-topmost", False))
    root.focus_force()  # keyboard focus, so shortcuts (N, E, S...) work


def main(argv):
    if len(argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    tool, path = argv[1], argv[2]

    # Dispatch table: tool name -> function (functions are ordinary values in
    # Python; C++ analogue: unordered_map<string, void(*)(Tk&, const string&)>).
    openers = {
        "inspect": _open_inspector,
        "modify": _open_modifier,
        "transition": _open_transition,
        "new": _open_new_editor,
    }
    opener = openers.get(tool)  # None instead of KeyError for unknown names
    if opener is None:
        print(f"Unknown tool {tool!r}; expected one of {sorted(openers)}",
              file=sys.stderr)
        return 2

    import tkinter as tk

    root = tk.Tk()
    opener(root, path)
    _bring_to_front(root)
    root.mainloop()  # blocks until the window is destroyed
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
