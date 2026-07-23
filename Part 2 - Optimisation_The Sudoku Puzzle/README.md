# Sudoku Solver 

![Sudoku Example](https://upload.wikimedia.org/wikipedia/commons/thumb/e/e0/Sudoku_Puzzle_by_L2G-20050714_standardized_layout.svg/250px-Sudoku_Puzzle_by_L2G-20050714_standardized_layout.svg.png)

An AI that solves Sudoku puzzles using advanced constraint satisfaction techniques.

##  Problem Topic
**Optimization: The Sudoku Puzzle**  
Write an AI to solve Sudoku puzzles using:
- Backtracking search
- Constraint propagation
- Arc consistency (AC-3)
- Heuristics (MRV, Degree, LCV)

##  Overview
This project implements a **Constraint Satisfaction Problem (CSP)** approach to solve Sudoku puzzles efficiently. The AI combines:
- **Smart search algorithms**
- **Logical inference**
- **Optimization heuristics**

to find solutions while strictly adhering to Sudoku rules.

##  Problem Description
Sudoku is a classic 9×9 number puzzle where:
- Each **row**, **column**, and **3×3 subgrid** must contain digits 1-9 exactly once
- Input is a partially filled board (`0` represents empty cells)
- The AI must fill all empty cells without violating any constraints

### CSP Formulation:
| Component      | Description                          |
|---------------|-----------------------------------|
| **Variables**  | 81 cells (each `(row, col)` coordinate) |
| **Domains**    | Digits 1-9 (initially)             |
| **Constraints**| No repeats in rows/columns/3×3 boxes |

##  Data Description
Input files contain 9×9 grids with space-separated numbers:
- `0` = Empty cell
- `1-9` = Pre-filled value


##  Implementation Details
The solver (`sudoku_AI_solver.py`) implements:

### Core Algorithms
| Algorithm          | Function                      | Description |
|--------------------|-----------------------------|-------------|
| Node Consistency   | `enforce_node_consistency()` | Removes invalid values from domains |
| Arc Consistency    | `revise(x, y)`              | Makes variable x consistent with y |
| AC-3              | `ac3()`                     | Enforces global arc consistency |
| Backtracking       | `backtrack(assignment)`     | Recursive depth-first search |

### Heuristics
| Heuristic | Description |
|-----------|-------------|
| **MRV** | Selects variable with fewest remaining values |
| **Degree** | Chooses variable involved in most constraints |
| **LCV** | Orders values by least constraining first |

### Helper Functions & Heuristic Methods:  
- `assignment_complete(assignment)`: Checks if all cells are filled with non-zero values.  
- `consistent(assignment)`: Validates that no row, column, or 3x3 box has duplicate numbers.  
- `select_unassigned_variable(assignment)`: Picks the next cell using MRV + Degree heuristic tie-breaker.
- `order_domain_values(var, assignment)`: Orders candidate values using the LCV heuristic.

## Hints  
- Start with basic backtracking, then add AC-3 and heuristics.  
- Represent cell domains as a dictionary of sets: {(i, j): {1, 2, 3}} for $O(1)$ fast lookups and prunings.  
- Use helper functions to identify 3×3 subgrids (e.g., (i//3, j//3)).  

## FINAL  
Test with puzzles of varying difficulty (easy, medium, hard).  
