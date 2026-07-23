import sys
import copy
from collections import deque


# ---------------------------------------------------------------------------
# Board I/O helpers
# ---------------------------------------------------------------------------

def load_sudoku(filename):
    """Load a 9×9 Sudoku puzzle from a text file (zeros = empty cells)."""
    board = []
    with open(filename, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            tokens = line.split()
            if len(tokens) == 9:
                try:
                    row = [int(t) for t in tokens]
                    board.append(row)
                except ValueError:
                    continue
            if len(board) == 9:
                break
    if len(board) != 9:
        raise ValueError(f"Could not read a valid 9x9 grid from '{filename}'.")
    return board


def print_board(board):
    """Print the Sudoku board in the standard formatted style."""
    for i in range(9):
        if i == 3 or i == 6:
            print("------+-------+------")
        row_str = ""
        for j in range(9):
            if j == 3 or j == 6:
                row_str += "| "
            cell = board[i][j]
            row_str += (str(cell) if cell != 0 else ".") + " "
        print(row_str.rstrip())


# ---------------------------------------------------------------------------
# Sudoku_AI_solver class
# ---------------------------------------------------------------------------

class Sudoku_AI_solver:
    """
    Solves a Sudoku puzzle using:
      - Node consistency enforcement
      - AC-3 arc-consistency propagation
      - Backtracking search with:
          * MRV + Degree heuristics (select_unassigned_variable)
          * Least-constraining value ordering (order_domain_values)
          * Forward checking (domain pruning during backtrack)
    """

    def __init__(self, board):
        """
        Parameters
        ----------
        board : list[list[int]]
            9x9 grid; 0 represents an empty cell.
        """
        self.board = board

        # domains[(i,j)] = set of candidate values for cell (i,j)
        self.domains = {}
        self._initialize_domains()

        # neighbors[(i,j)] = set of all cells sharing a row, column, or 3x3 box
        self.neighbors = self._compute_neighbors()

    # ------------------------------------------------------------------
    # Initialization helpers
    # ------------------------------------------------------------------

    def _initialize_domains(self):
        """Set initial domains from the board (given cells are singletons)."""
        for i in range(9):
            for j in range(9):
                if self.board[i][j] != 0:
                    self.domains[(i, j)] = {self.board[i][j]}
                else:
                    self.domains[(i, j)] = set(range(1, 10))

    def _compute_neighbors(self):
        """Return the neighbor map (row + column + 3x3 box, excluding self)."""
        neighbors = {}
        for i in range(9):
            for j in range(9):
                cell = (i, j)
                box_r, box_c = (i // 3) * 3, (j // 3) * 3
                neighbors[cell] = set()
                # Same row
                for c in range(9):
                    if c != j:
                        neighbors[cell].add((i, c))
                # Same column
                for r in range(9):
                    if r != i:
                        neighbors[cell].add((r, j))
                # Same 3x3 box
                for r in range(box_r, box_r + 3):
                    for c in range(box_c, box_c + 3):
                        if (r, c) != cell:
                            neighbors[cell].add((r, c))
        return neighbors

    # ------------------------------------------------------------------
    # 1. Node consistency
    # ------------------------------------------------------------------

    def enforce_node_consistency(self):
        """
        Remove from every unassigned cell's domain any value that is already
        used by one of its neighbors (i.e., a neighbor whose domain is a
        singleton).  Repeats until no further reductions occur.
        """
        changed = True
        while changed:
            changed = False
            for cell, domain in self.domains.items():
                if len(domain) == 1:
                    fixed = next(iter(domain))
                    for neighbor in self.neighbors[cell]:
                        if fixed in self.domains[neighbor] and len(self.domains[neighbor]) > 1:
                            self.domains[neighbor].discard(fixed)
                            changed = True

    # ------------------------------------------------------------------
    # 2. Revise (arc consistency step)
    # ------------------------------------------------------------------

    def revise(self, x, y):
        """
        Make variable x arc-consistent with variable y.

        In Sudoku the only binary constraint is x != y.  A value v in
        dom(x) is inconsistent if dom(y) = {v} — i.e. there is no value
        in dom(y) that differs from v.  Remove such values.

        Returns True iff the domain of x was revised.
        """
        revised = False
        if len(self.domains[y]) == 1:
            singleton = next(iter(self.domains[y]))
            if singleton in self.domains[x] and len(self.domains[x]) > 1:
                self.domains[x].discard(singleton)
                revised = True
        return revised

    # ------------------------------------------------------------------
    # 3. AC-3
    # ------------------------------------------------------------------

    def ac3(self):
        """
        Run the AC-3 algorithm to make the CSP arc-consistent.

        Returns False if a domain becomes empty (puzzle is unsolvable),
        True otherwise.
        """
        queue = deque()
        for cell in self.domains:
            for neighbor in self.neighbors[cell]:
                queue.append((cell, neighbor))

        while queue:
            x, y = queue.popleft()
            if self.revise(x, y):
                if len(self.domains[x]) == 0:
                    return False   # Contradiction -- no solution
                # Re-add arcs pointing INTO x (excluding y)
                for neighbor in self.neighbors[x]:
                    if neighbor != y:
                        queue.append((neighbor, x))
        return True

    # ------------------------------------------------------------------
    # 4. Assignment completeness check
    # ------------------------------------------------------------------

    def assignment_complete(self, assignment):
        """Return True iff every cell in the 9x9 grid has a non-zero value."""
        for i in range(9):
            for j in range(9):
                if assignment[i][j] == 0:
                    return False
        return True

    # ------------------------------------------------------------------
    # 5. Consistency check
    # ------------------------------------------------------------------

    def consistent(self, assignment):
        """
        Return True iff the partial assignment violates no Sudoku constraint
        (no duplicate non-zero values in any row, column, or 3x3 box).
        """
        # Rows
        for i in range(9):
            row = [assignment[i][j] for j in range(9) if assignment[i][j] != 0]
            if len(row) != len(set(row)):
                return False

        # Columns
        for j in range(9):
            col = [assignment[i][j] for i in range(9) if assignment[i][j] != 0]
            if len(col) != len(set(col)):
                return False

        # 3x3 boxes
        for br in range(0, 9, 3):
            for bc in range(0, 9, 3):
                box = [
                    assignment[r][c]
                    for r in range(br, br + 3)
                    for c in range(bc, bc + 3)
                    if assignment[r][c] != 0
                ]
                if len(box) != len(set(box)):
                    return False

        return True

    # ------------------------------------------------------------------
    # 6. Least-constraining value ordering
    # ------------------------------------------------------------------

    def order_domain_values(self, var, assignment):
        """
        Return the values in dom(var) sorted by least-constraining value:
        prefer values that eliminate the fewest options from neighbouring
        unassigned cells (ascending count of conflicts).
        """
        def conflict_count(value):
            count = 0
            for neighbor in self.neighbors[var]:
                r, c = neighbor
                if assignment[r][c] == 0 and value in self.domains[neighbor]:
                    count += 1
            return count

        return sorted(self.domains[var], key=conflict_count)

    # ------------------------------------------------------------------
    # 7. Variable selection -- MRV + Degree heuristic
    # ------------------------------------------------------------------

    def select_unassigned_variable(self, assignment):
        """
        Choose the next unassigned cell to assign using:
          1. MRV  -- minimum remaining values in the domain.
          2. Degree heuristic (tie-break) -- most unassigned neighbours.
        """
        unassigned = [
            (i, j)
            for i in range(9)
            for j in range(9)
            if assignment[i][j] == 0
        ]

        def key(cell):
            unassigned_neighbors = sum(
                1 for nb in self.neighbors[cell]
                if assignment[nb[0]][nb[1]] == 0
            )
            return (len(self.domains[cell]), -unassigned_neighbors)

        return min(unassigned, key=key)

    # ------------------------------------------------------------------
    # 8. Backtracking search with forward checking
    # ------------------------------------------------------------------

    def backtrack(self, assignment):
        """
        Recursively try to complete the assignment using backtracking.

        Forward checking: after assigning a value, temporarily prune that
        value from the domains of all unassigned neighbours.  If any domain
        empties, backtrack immediately without further recursion.

        Returns the completed board on success, or None on failure.
        """
        if self.assignment_complete(assignment):
            return assignment

        var = self.select_unassigned_variable(assignment)
        i, j = var

        for value in self.order_domain_values(var, assignment):
            new_assignment = [row[:] for row in assignment]
            new_assignment[i][j] = value

            if not self.consistent(new_assignment):
                continue

            # Forward checking: prune domains of unassigned neighbours
            pruned = {}   # neighbor -> set of values removed
            valid = True
            for neighbor in self.neighbors[var]:
                r, c = neighbor
                if new_assignment[r][c] == 0 and value in self.domains[neighbor]:
                    self.domains[neighbor].discard(value)
                    pruned.setdefault(neighbor, set()).add(value)
                    if len(self.domains[neighbor]) == 0:
                        valid = False
                        break

            if valid:
                # Temporarily lock domain of the assigned cell
                saved_domain = self.domains[var]
                self.domains[var] = {value}

                result = self.backtrack(new_assignment)
                if result is not None:
                    return result

                self.domains[var] = saved_domain

            # Restore pruned domains on backtrack
            for neighbor, values in pruned.items():
                self.domains[neighbor].update(values)

        return None

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def solve(self):
        """
        Solve the puzzle:
          1. Enforce node consistency.
          2. Run AC-3 for global arc consistency.
          3. Backtrack with forward checking + heuristics.

        Returns the solved 9x9 board, or None if no solution exists.
        """
        self.enforce_node_consistency()

        if not self.ac3():
            return None    # AC-3 detected a contradiction

        initial = [row[:] for row in self.board]
        return self.backtrack(initial)


# ---------------------------------------------------------------------------
# Command-line entry point
# ---------------------------------------------------------------------------

def main():
    if len(sys.argv) < 2:
        # Interactive mode: let the user pick a puzzle from the same folder
        import os
        script_dir = os.path.dirname(os.path.abspath(__file__))
        options = {
            "1": os.path.join(script_dir, "sudoku_easy.txt"),
            "2": os.path.join(script_dir, "sudoku_medium.txt"),
            "3": os.path.join(script_dir, "sudoku_hard.txt"),
        }
        print("Choose a puzzle to solve:")
        for num, path in options.items():
            print(f"  {num}: {os.path.basename(path)}")
        choice = input("Enter number (1-3): ").strip()
        filename = options.get(choice)
        if not filename:
            print("Invalid selection.")
            sys.exit(1)
    else:
        filename = sys.argv[1]

    try:
        board = load_sudoku(filename)
    except (FileNotFoundError, ValueError) as e:
        print(f"Error: {e}")
        sys.exit(1)

    print("\nInitial puzzle:")
    print_board(board)

    solver = Sudoku_AI_solver(board)
    solution = solver.solve()

    if solution:
        print("\nSolution:")
        print_board(solution)
    else:
        print("\nNo solution exists for this puzzle.")


if __name__ == "__main__":
    main()
