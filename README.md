# Artificial Intelligence Group Project  
**Course:** ARI711S - Artificial Intelligence  
**Institution:** Faculty of Computing and Informatics, Department of Software Engineering  
**Qualification:** Bachelor of Computer Science (Software Development) - 07BACS (NQF Level 7)  

##  Group Members
- Thomas G.L. - 222112409
- Gideon F. -   222042060
- Philippus M. - 223103640
- Ndevahoma R.H, 223014079
- Gamaliel U. - 221015698
- Shileka S.T. - 218053444  

##  Project Timeline
- **Release Date:** 20th March 2025  
- **Due Date:** 02 May 2025 @23:59  

##  Group Requirements
- Team size of 5-6 memebers  
- Must register group name and members via Google Form  
- Each member must make individual commits to the repository  

##  Submission Requirements
1. Well-structured GitHub repository with:
   - A lear README.md 
   - A copyright notice
2. Final submission as a Python notebook containing:
   - All code solutions
   - Markdown explanations
   - Test cases
3. Submission links:
   - PDF version of notebook
   - GitHub repository
   - Add `naftalindeapo` as contributor

##  Academic Integrity
- **No direct copying** from ChatGPT or other sources
- Original work required
- Copied code will be penalized

# Project Components

## Part 1- Search Algorithms - Degrees of Separation [30 Marks]
### Objective
Implement a program to find the shortest path (degrees of separation) between two scientists based on co-authorship.

## Key Functions:
-shortest_path(source, target) 
- Returns shortest path as list of (paper_id, scientist_id) tuplesneighbors_for_person(scientist_id)
- Returns co-authors and their papers

## Dataset Structure:
-scientists.csv (Scientist IDs and names)
-papers.csv (Paper IDs, titles, and publication years)
-authors.csv (Scientist-paper relationships)

## Part 2- Optimization - Sudoku Solver [40 Marks]
### Objective
An AI system that solves Sudoku puzzles using constraint satisfaction techniques.

### Key Components:
## Constraint Propagation:
enforce_node_consistency()
revise(x, y)
ac3()

## Backtracking Search:
backtrack(assignment)

## Helper Functions:
assignment_complete()
consistent()
order_domain_values()

 ##  Part 3- Machine Learning - Traffic Sign Recognition [30 Marks]
### Objective
We will Train a Convolutional Neural Network (CNN) model to classify German traffic signs using the GTSRB dataset.

 ## Pipeline:
###  Data Preprocessing:
Image resizing (30×30)
Normalization (/255.0)

### Model Training:
CNN architecture
Categorical cross-entropy loss

### Evaluation:
Accuracy metrics
Confusion matrix
