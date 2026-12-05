#     SPDX-License-Identifier: GPL-3.0-or-later
#     Copyright (C) 2026, N. Cohen, University of Vienna & IQOQI Vienna

#     This program is free software: you can redistribute it and/or modify
#     it under the terms of the GNU General Public License as published by
#     the Free Software Foundation, either version 3 of the License, or
#     (at your option) any later version.

#     This program is distributed in the hope that it will be useful,
#     but WITHOUT ANY WARRANTY; without even the implied warranty of
#     MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#     GNU General Public License for more details.

#     You should have received a copy of the GNU General Public License
#     along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""
Save and load a whole genealogy tree of SpinNetworks.

load_network() returns an orphan: it knows nothing about its parent or its
children.  save_tree() / load_tree() store the full tree -- every network
plus every Transition between them -- so a reloaded network still knows
where it sits, and lineage_to(), calculate_probability() and TreeVisualizer
work without redrawing anything in the GUI.

On-disk layout of a tree folder (e.g. "runs/delta_classical.tree/")
-------------------------------------------------------------------
    tree.pkl                 exact copy, used by load_tree()
    tree.json                human-readable summary (names, links, labels)
    graphs/<id>.graphml      each network's graph   (readable backup)
    added/<id>.graphml       each transition's added graph (readable backup)

Why a pickle AND GraphML?
    A GraphML round trip is lossy: integer node names come back as strings,
    edge labels are re-parsed, node positions are rewritten.  Any of these
    can change the symbolic formula text, and with it every cache key built
    from that text.  tree.pkl therefore stores the networkx graphs exactly.
    It contains ONLY networkx graphs, sympy objects and builtins -- never
    classes from src/ -- so it keeps loading even after src/ changes.
    The GraphML/JSON files are a durable, human-readable fallback that
    load_tree() uses only when tree.pkl is missing or unreadable.

Python note (vs C++)
    pickle is Python's built-in binary serialiser: think of it as an
    automatic operator<< / operator>> for (almost) any object graph,
    shared references included.
"""

import json
import os
import pickle
import shutil
import uuid
import warnings
from collections import deque
from typing import Dict, List, Optional, Tuple

# Bump this when the record layout changes, so old folders can be detected.
FORMAT_VERSION = 1

_PICKLE_NAME = "tree.pkl"
_JSON_NAME = "tree.json"


# ---------------------------------------------------------------------------
# Tree traversal
# ---------------------------------------------------------------------------


def _root_of(network):
    """Walk up the parent chain until the network with no parent."""
    current = network
    while current.parent_transition is not None:
        current = current.parent_transition.parent
    return current


def _bfs_order(root) -> list:
    """
    All networks of the tree, parents always before their children.

    Breadth-first search with a deque (O(1) popleft, unlike list.pop(0)
    which is O(n)).  "Parents first" is what lets load_tree() rebuild the
    tree in a single pass: when a child is read, its parent already exists.
    Complexity: O(V) for V networks.
    """
    order = []
    queue = deque([root])
    while queue:
        net = queue.popleft()
        order.append(net)
        for transition in net.children:
            if transition.child is not None:
                queue.append(transition.child)
    return order


# ---------------------------------------------------------------------------
# Saving
# ---------------------------------------------------------------------------


def _jsonable(value):
    """Plain JSON value for the readable summary (numbers stay numbers)."""
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    return str(value)  # sympy expressions, etc.


def _name_lookup(order, names) -> Dict[int, str]:
    """
    Map id(network) -> user-chosen name.

    `names` is a {name: SpinNetwork} dict, e.g. {"n0": n0, "n1xy": n1xy}.
    id() is the object's identity (like a pointer value in C++); we key on
    it because SpinNetwork defines no __hash__/__eq__ based on content.
    """
    if not names:
        return {}
    in_tree = {id(net) for net in order}
    lookup = {}
    for name, net in names.items():
        if id(net) not in in_tree:
            raise ValueError(
                f"names[{name!r}] is not part of this genealogy tree; "
                "every named network must descend from the same root."
            )
        lookup[id(net)] = name
    return lookup


def _build_records(order, lookup) -> List[dict]:
    """One plain-data record per network, in BFS order."""
    records = []
    for net in order:
        pt = net.parent_transition
        record = {
            "id": net._id,
            "name": lookup.get(id(net)),
            "parent": None if pt is None else pt.parent._id,
            "graph": net._graph._nx_graph,
            "transition": None,
        }
        if pt is not None:
            record["transition"] = {
                "added_graph": pt.added_graph._nx_graph,
                "produced_open_ends": sorted(pt.produced_open_ends),
                "theta_triplets": [tuple(t) for t in pt.theta_triplets],
                "old_open_end_labels": list(pt.old_open_end_labels),
            }
        records.append(record)
    return records


def _write_folder(folder: str, records: List[dict]) -> None:
    """Write tree.pkl, tree.json and the GraphML backups into `folder`."""
    from src.api import _save_graphml

    os.makedirs(os.path.join(folder, "graphs"))
    os.makedirs(os.path.join(folder, "added"))

    # 1. Exact copy (networkx graphs + builtins only).
    with open(os.path.join(folder, _PICKLE_NAME), "wb") as fh:
        pickle.dump(
            {"format_version": FORMAT_VERSION, "records": records},
            fh,
            protocol=pickle.HIGHEST_PROTOCOL,
        )

    # 2. Readable backups.
    summary = []
    for rec in records:
        graph_file = f"graphs/{rec['id']}.graphml"
        _save_graphml(rec["graph"], os.path.join(folder, graph_file))
        entry = {
            "id": rec["id"],
            "name": rec["name"],
            "parent": rec["parent"],
            "graph": graph_file,
            "transition": None,
        }
        t = rec["transition"]
        if t is not None:
            added_file = f"added/{rec['id']}.graphml"
            _save_graphml(t["added_graph"], os.path.join(folder, added_file))
            entry["transition"] = {
                "added_graph": added_file,
                "produced_open_ends": [_jsonable(x) for x in t["produced_open_ends"]],
                "theta_triplets": [
                    [_jsonable(x) for x in trip] for trip in t["theta_triplets"]
                ],
                "old_open_end_labels": [
                    _jsonable(x) for x in t["old_open_end_labels"]
                ],
            }
        summary.append(entry)

    with open(os.path.join(folder, _JSON_NAME), "w") as fh:
        json.dump(
            {"format_version": FORMAT_VERSION, "networks": summary}, fh, indent=2
        )


def save_tree(network, path: str, names: Optional[dict] = None) -> None:
    """
    Save the WHOLE genealogy tree that `network` belongs to.

    Any network of the tree can be passed: the function first walks up to
    the root, then saves every descendant.  An existing folder at `path`
    is replaced.

    Parameters
    ----------
    network : SpinNetwork
        Any member of the tree.
    path : str
        Destination folder, e.g. "runs/delta_classical.tree".
    names : dict[str, SpinNetwork], optional
        Human names, e.g. {"n0": n0, "n1xy": n1xy}.  Unnamed networks are
        reloaded under their 8-character id.

    Overwrite safety
    ----------------
    Everything is first written to a temporary sibling folder.  Only when
    that succeeded is the old folder moved aside, the new one renamed into
    place, and the old one deleted.  An interrupt at any point leaves either
    the old tree or the new tree complete at `path` (or, in the tiny window
    between the two renames, the old tree in "<path>.old-*").
    """
    path = os.path.normpath(path)
    order = _bfs_order(_root_of(network))
    records = _build_records(order, _name_lookup(order, names))

    parent_dir = os.path.dirname(path) or "."
    os.makedirs(parent_dir, exist_ok=True)

    token = uuid.uuid4().hex[:8]
    tmp = f"{path}.tmp-{token}"
    old = f"{path}.old-{token}"
    try:
        _write_folder(tmp, records)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise

    if os.path.exists(path):
        os.replace(path, old)
    os.replace(tmp, path)
    shutil.rmtree(old, ignore_errors=True)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def _read_records_pickle(path: str) -> List[dict]:
    with open(os.path.join(path, _PICKLE_NAME), "rb") as fh:
        data = pickle.load(fh)
    if data.get("format_version") != FORMAT_VERSION:
        raise ValueError(
            f"Unsupported tree format version {data.get('format_version')!r} "
            f"(this code reads version {FORMAT_VERSION})."
        )
    return data["records"]


def _read_records_json(path: str) -> List[dict]:
    """Fallback: rebuild records from tree.json + GraphML (may be lossy)."""
    from src.api import _load_graphml
    from src.utils import parse_spin_label

    def label(value):
        # Numbers were stored as numbers; anything else as its string form.
        return value if isinstance(value, (int, float)) else parse_spin_label(value)

    with open(os.path.join(path, _JSON_NAME)) as fh:
        data = json.load(fh)
    records = []
    for entry in data["networks"]:
        rec = {
            "id": entry["id"],
            "name": entry["name"],
            "parent": entry["parent"],
            "graph": _load_graphml(os.path.join(path, entry["graph"])),
            "transition": None,
        }
        t = entry["transition"]
        if t is not None:
            rec["transition"] = {
                "added_graph": _load_graphml(os.path.join(path, t["added_graph"])),
                "produced_open_ends": t["produced_open_ends"],
                "theta_triplets": [
                    tuple(label(x) for x in trip) for trip in t["theta_triplets"]
                ],
                "old_open_end_labels": [label(x) for x in t["old_open_end_labels"]],
            }
        records.append(rec)
    return records


def load_tree(path: str) -> Tuple[object, Dict[str, object]]:
    """
    Load a tree saved by save_tree().

    Returns
    -------
    (root, networks)
        root : SpinNetwork
            The root of the tree.
        networks : dict[str, SpinNetwork]
            Every network, keyed by the name given to save_tree(), or by its
            8-character id if it had none.

    Example
    -------
        root, nets = load_tree("runs/delta_classical.tree")
        n0, n1xy = nets["n0"], nets["n1xy"]
    """
    from src.api import Graph, SpinNetwork
    from src.evolution import Transition

    try:
        records = _read_records_pickle(path)
    except (FileNotFoundError, pickle.UnpicklingError, EOFError, AttributeError,
            ImportError) as exc:
        warnings.warn(
            f"Could not read {_PICKLE_NAME} ({exc}); falling back to "
            f"{_JSON_NAME} + GraphML.  Node names, labels or positions may "
            "differ from the original, so recomputed formulas may not match "
            "previously cached results.",
            stacklevel=2,
        )
        records = _read_records_json(path)

    by_id: Dict[str, object] = {}
    networks: Dict[str, object] = {}
    root = None

    # Records are in BFS order, so every parent is built before its children.
    for rec in records:
        graph = Graph(rec["graph"])
        t_data = rec["transition"]
        if rec["parent"] is None:
            net = SpinNetwork(graph)
            root = net
        else:
            parent = by_id[rec["parent"]]
            transition = Transition(
                parent=parent,
                added_graph=Graph(t_data["added_graph"]),
                produced_open_ends=frozenset(t_data["produced_open_ends"]),
                theta_triplets=tuple(tuple(x) for x in t_data["theta_triplets"]),
                old_open_end_labels=tuple(t_data["old_open_end_labels"]),
            )
            net = SpinNetwork(graph, parent_transition=transition)
            # Same linking steps as SpinNetwork.transition_from_metadata()
            transition._link_child(net)
            parent._add_child_transition(transition)

        net._id = rec["id"]  # keep ids stable across save/load
        by_id[rec["id"]] = net
        networks[rec["name"] or rec["id"]] = net

    if root is None:
        raise ValueError(f"No root network found in {path!r}.")
    return root, networks
