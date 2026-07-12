import csv
import sys
import os
from util import Node, StackFrontier, QueueFrontier

# Maps names to a set of corresponding scientist_ids
names = {}

# Maps scientist_ids to a dictionary of: name, papers (a set of paper_ids)
scientists = {}

# Maps paper_ids to a dictionary of: title, year, authors (a set of scientist_ids)
papers = {}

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
            if row["name"].lower() not in names:
                names[row["name"].lower()] = {row["scientist_id"]}
            else:
                names[row["name"].lower()].add(row["scientist_id"])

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
    # Specify the directory containing the dataset
    data_dir = r"C:\Users\shile\OneDrive\Desktop\BSC\Semester 5\ARI - Artificial Intelligence\Group Project\Part 1 - Search Algorithms Degrees of Separation\Datasets\Small"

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
        path = [(None, source)] + path
        for i in range(degrees):
            scientist1 = scientists[path[i][1]]["name"]
            scientist2 = scientists[path[i + 1][1]]["name"]
            paper = papers[path[i + 1][0]]["title"]
            print(f"{i + 1}: {scientist1} and {scientist2} co-authored {paper}")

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
        current_scientist_id = current_node.state

        # Explore papers of the current scientist
        for paper_id in scientists[current_scientist_id]["papers"]:
            # Explore co-authors of the current scientist in this paper
            for co_author_id in papers[paper_id]["authors"]:
                if co_author_id not in explored:
                    if co_author_id == target:
                        path = []
                        while current_node.parent is not None:
                            path.append((current_node.action, current_node.state))
                            current_node = current_node.parent
                        path.append((paper_id, co_author_id))
                        return list(reversed(path))

                    explored.add(co_author_id)
                    new_node = Node(state=co_author_id, parent=current_node, action=paper_id)
                    frontier.add(new_node)

    return None

def scientist_id_for_name(name):
    """
    Returns the scientist id for a scientist's name,
    resolving ambiguities as needed.
    """
    scientist_ids = list(names.get(name.lower(), set()))
    if len(scientist_ids) == 0:
        return None
    elif len(scientist_ids) > 1:
        print(f"Which '{name}'?")
        for scientist_id in scientist_ids:
            scientist = scientists[scientist_id]
            name = scientist["name"]
            print(f"ID: {scientist_id}, Name: {name}")
        try:
            scientist_id = input("Intended Scientist ID: ")
            if scientist_id in scientist_ids:
                return scientist_id
        except ValueError:
            pass
        return None
    else:
        return scientist_ids[0]

def neighbors_for_scientist(scientist_id):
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

if __name__ == "__main__":
    main()
