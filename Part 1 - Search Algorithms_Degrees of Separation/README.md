# Part 1: Search Algorithms - Degrees of Separation

## Overview

This project implements a program that determines how many “degrees of separation” apart two scientists are, inspired by the Six Degrees of Kevin Bacon game. The problem explores academic co-authorship networks by finding the shortest path between any two scientists through a sequence of papers connecting them.

## Problem Description

Given two scientists, the program finds the shortest path connecting them via co-authored papers. For example, the shortest path between Jun Zhang and Balázs Győrffy is 3:

1. Jun Zhang is connected to Elías Campo by co-authoring "Advanced design strategies for Fe-based metal–organic frameworks".
2. Elías Campo is connected to David S. Liebeskind by co-authoring "Hungarian Statistical Review".
3. David S. Liebeskind is connected to Balázs Győrffy by co-authoring "Laser Excitation of the Th-229 Nucleus".

## Data

The datasets consist of three CSV files:

- `authors.csv`: Maps scientist IDs to paper IDs, indicating which scientist authored which paper.
- `papers.csv`: Contains paper IDs, titles, and years of publication.
- `scientists.csv`: Contains scientist IDs and their names.

## Implementation Details

- The program uses breadth-first search (BFS) to find the shortest path between two scientists.
- States are scientists, and actions are papers they co-authored.
- The program defines several data structures:
  - A dictionary mapping scientist names to sets of scientist IDs.
  - A dictionary mapping scientist IDs to their names and sets of papers they authored.
  - A dictionary mapping paper IDs to their titles, years, and sets of authors.

## Usage

Run the program with the dataset directory as an argument:

```
$ python degrees.py small
Loading data...
Data loaded.
Name: Michael D. Hill
Name: Georgios Tsivgoulis
1 degrees of separation.
1: Michael D. Hill and Georgios Tsivgoulis co-authored "Endovascular Thrombectomy for Large Ischemic Stroke Across Ischemic Injury and Penumbra Profiles"
```

## Functions

## Functions

- `shortest_path(source, target)`: Returns the shortest path from the scientist with ID `source` to the scientist with ID `target` as a list of `(paper_id, scientist_id)` pairs. Returns `None` if no path exists.
- `all_degrees_from_source(source)`: Performs a single BFS traversal from `source` and returns a dictionary mapping every reachable scientist ID to a tuple of `(degree, path)`. Uses memory-efficient parent-pointer tracing ($O(V)$ memory).
- `neighbors_for_person(scientist_id)`: Returns a set of `(paper_id, scientist_id)` pairs for all scientists who co-authored a paper with the given scientist.

## Hints

- Check for the goal when adding nodes to the frontier to improve efficiency.
- You may adapt code from lecture examples such as `Node`, `StackFrontier`, and `QueueFrontier`.

## Additional Notes

- The program handles multiple paths of minimum length by returning any one of them.
- The program is designed to work efficiently with large co-authorship networks.
