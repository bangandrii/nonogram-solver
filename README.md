# Nonogram solver

A nonogram solver for make.fun's nonogram-solver-01 bounty (program/v1, Node 22).
`main.ts` reads every instance under `MAKEFUN_INPUT_DIR` (default `/input`) and
writes `solution.txt` for each under `MAKEFUN_OUTPUT_DIR` (default `/output`).

How it works:

- **Line DP.** Each row and column is analysed with a forward and a backward
  dynamic program over (position, block index). Together they decide, for every
  cell, whether some completion of the line consistent with the known cells fills
  it and whether some completion leaves it empty.
- **Propagation.** Cells only one kind of completion allows are forced, and the
  consequences propagate across rows and columns to a fixed point.
- **Probing.** Every unknown cell is tried both ways on copies of the grid; a way
  that contradicts is ruled out, and cells both trials agree on are learned.
- **Search.** What is left is settled by depth-first search branching over the
  placements of the undecided line with the fewest completions, settling
  (propagation + probing) at every node.

All work is budgeted in line analyses, never by the clock, so two runs on the
same input produce byte-identical outputs.
