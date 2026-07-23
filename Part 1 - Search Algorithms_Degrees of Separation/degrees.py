import csv
import sys
import os
import unicodedata
from util import Node, StackFrontier, QueueFrontier

# Maps names to a set of corresponding scientist_ids
names = {}

# Maps scientist_ids to a dictionary of: name, papers (a set of paper_ids)
scientists = {}

# Maps paper_ids to a dictionary of: title, year, authors (a set of scientist_ids)
papers = {}


def normalize_name(name):
    """
    Normalizes a name string by converting to NFC standard form,
    stripping whitespace, and converting to lowercase.
    """
    if not name:
        return ""
    return unicodedata.normalize("NFC", name).strip().lower()


def strip_accents(name):
    """
    Removes accent marks (combining diacritical marks) and handles special characters
    (such as dotless i \u0131) from a name string for flexible fallback search.
    """
    if not name:
        return ""
    # Standardize dotless i and capital I with dot to ASCII i
    clean = name.replace("\u0131", "i").replace("\u0130", "I")
    normalized = unicodedata.normalize("NFKD", clean)
    return "".join(c for c in normalized if not unicodedata.combining(c)).strip().lower()


def load_data(directory):
    """
    Load data from CSV files into memory.
    """
    # Load scientists
    with open(os.path.join(directory, "scientists.csv"), encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            scientists[row["scientist_id"]] = {
                "name": row["name"],
                "papers": set()
            }
            # Primary normalized name lookup
            norm_name = normalize_name(row["name"])
            if norm_name not in names:
                names[norm_name] = {row["scientist_id"]}
            else:
                names[norm_name].add(row["scientist_id"])

            # Fallback unaccented name lookup
            unacc_name = strip_accents(row["name"])
            if unacc_name not in names:
                names[unacc_name] = {row["scientist_id"]}
            else:
                names[unacc_name].add(row["scientist_id"])

    # Load papers
    with open(os.path.join(directory, "papers.csv"), encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            papers[row["paper_id"]] = {
                "title": row["title"],
                "year": row["year"],
                "authors": set()
            }

    # Load authors
    with open(os.path.join(directory, "authors.csv"), encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                scientists[row["scientist_id"]]["papers"].add(row["paper_id"])
                papers[row["paper_id"]]["authors"].add(row["scientist_id"])
            except KeyError:
                pass


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    default_dir = os.path.join(base_dir, "Datasets", "Small")

    if len(sys.argv) > 1:
        arg = sys.argv[1]
        if arg.lower() == "small":
            data_dir = os.path.join(base_dir, "Datasets", "Small")
        elif arg.lower() == "large":
            data_dir = os.path.join(base_dir, "Datasets", "Large")
        elif os.path.exists(arg):
            data_dir = arg
        elif os.path.exists(os.path.join(base_dir, arg)):
            data_dir = os.path.join(base_dir, arg)
        else:
            data_dir = default_dir
    else:
        data_dir = default_dir

    # Load data from files into memory
    print("Loading data...")
    load_data(data_dir)
    print("Data loaded.")

    source = scientist_id_for_name(input("Name: "))
    if source is None:
        sys.exit("Scientist not found.")
        
    target = scientist_id_for_name(input("Name: "))
    if target is None:
        sys.exit("Scientist not found.")

    path = shortest_path(source, target)

    if path is None:
        print("Not connected.")
    else:
        degrees = len(path)
        print(f"{degrees} degrees of separation.")
        full_path = [(None, source)] + path
        for i in range(degrees):
            person1 = scientists[full_path[i][1]]["name"]
            person2 = scientists[full_path[i + 1][1]]["name"]
            title = papers[full_path[i + 1][0]]["title"]
            print(f"{i + 1}: {person1} and {person2} co-authored \"{title}\"")


def all_degrees_from_source(source):
    """
    Performs a single BFS from source and returns a dictionary mapping
    each reachable scientist_id (excluding source) to a tuple of
    (degree, path) where path is the list of (paper_id, scientist_id) pairs.

    Uses parent-pointer BFS for memory efficiency: instead of copying the
    full path into the queue at every step (O(V * path_length) memory),
    we store only the parent and the connecting paper for each visited node,
    then reconstruct paths by back-tracing only when needed for output.
    This keeps memory usage at O(V).
    """
    from collections import deque

    # parent_map[scientist_id] = (parent_scientist_id, paper_id_that_connected_them)
    parent_map = {source: (None, None)}
    # degree_map[scientist_id] = degree from source
    degree_map = {source: 0}

    queue = deque([source])

    while queue:
        current_id = queue.popleft()

        for paper_id, co_author_id in neighbors_for_person(current_id):
            if co_author_id not in parent_map:
                parent_map[co_author_id] = (current_id, paper_id)
                degree_map[co_author_id] = degree_map[current_id] + 1
                queue.append(co_author_id)

    # Reconstruct path for each reachable scientist by tracing parent pointers
    results = {}
    for scientist_id, degree in degree_map.items():
        if scientist_id == source:
            continue
        path = []
        node = scientist_id
        while parent_map[node][0] is not None:
            parent_id, paper_id = parent_map[node]
            path.append((paper_id, node))
            node = parent_id
        path.reverse()
        results[scientist_id] = (degree, path)

    return results


def shortest_path(source, target):
    """
    Returns the shortest list of (paper_id, scientist_id) pairs
    that connect the source to the target through co-authorship.
    If no possible path, returns None.
    """
    if source == target:
        return []

    # Initialize frontier with the starting scientist
    start_node = Node(state=source, parent=None, action=None)
    frontier = QueueFrontier()
    frontier.add(start_node)

    # Keep track of explored scientists
    explored = set()
    explored.add(source)

    while not frontier.empty():
        current_node = frontier.remove()

        for paper_id, co_author_id in neighbors_for_person(current_node.state):
            if co_author_id not in explored:
                if co_author_id == target:
                    path = [(paper_id, co_author_id)]
                    node = current_node
                    while node.parent is not None:
                        path.append((node.action, node.state))
                        node = node.parent
                    path.reverse()
                    return path

                explored.add(co_author_id)
                new_node = Node(state=co_author_id, parent=current_node, action=paper_id)
                frontier.add(new_node)

    return None


def scientist_id_for_name(name):
    """
    Returns the scientist id for a scientist's name,
    resolving ambiguities as needed.
    """
    norm = normalize_name(name)
    scientist_ids = list(names.get(norm, set()))

    # Fallback to unaccented name lookup if no match
    if len(scientist_ids) == 0:
        unacc = strip_accents(name)
        scientist_ids = list(names.get(unacc, set()))

    if len(scientist_ids) == 0:
        return None
    elif len(scientist_ids) > 1:
        print(f"Which '{name}'?")
        for s_id in scientist_ids:
            scientist = scientists[s_id]
            s_name = scientist["name"]
            print(f"ID: {s_id}, Name: {s_name}")
        try:
            chosen_id = input("Intended Scientist ID: ").strip()
            if chosen_id in scientist_ids:
                return chosen_id
        except ValueError:
            pass
        return None
    else:
        return scientist_ids[0]


def neighbors_for_person(scientist_id):
    """
    Returns (paper_id, scientist_id) pairs for scientists
    who co-authored papers with a given scientist.
    """
    paper_ids = scientists[scientist_id]["papers"]
    neighbors = set()
    for paper_id in paper_ids:
        for co_author_id in papers[paper_id]["authors"]:
            if co_author_id != scientist_id:
                neighbors.add((paper_id, co_author_id))
    return neighbors


# Alias for backward compatibility
neighbors_for_scientist = neighbors_for_person


if __name__ == "__main__":
    main()
