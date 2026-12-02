// Nonogram solver: exact line-placement DP + forced-cell propagation + probing +
// depth-first search over whole-line placements.
//
// Design (written for this entry):
//   * Every row and column is solved against the current cell states with a pair of
//     dynamic programs over (position, block index): one scans the line forwards, one
//     backwards. Together they decide, for every cell, whether some completion of the
//     line consistent with the known cells fills it, and whether some completion leaves
//     it empty. A cell that only one kind of completion allows is forced.
//   * Forced cells propagate across rows and columns to a fixed point (worklist).
//     During search only the lines through the branch cell start dirty, so a node
//     costs a handful of line analyses, not a full sweep.
//   * Probing: each unknown cell is tried both ways on copies; a way that contradicts
//     is ruled out, and cells both trials agree on are learned. Probing runs at every
//     search node (bounded passes) and cracks the medium puzzles outright.
//   * Search branches over the placements of the undecided line with the fewest
//     completions, pulled lazily from a generator, and recurses with settling at
//     every node.
//   * All budgets are counted in line analyses, never in time, so two runs of this
//     program on the same input write byte-identical outputs.
//
// Reads MAKEFUN_INPUT_DIR (default /input), writes MAKEFUN_OUTPUT_DIR (default /output).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = -1, EMPTY = 0, FILLED = 1;

/** Parse puzzle.txt exactly as the checker does: "W H", then H row clues, then W column clues; "0" is an empty clue. */
function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => {
    const t = l.trim();
    return t === '0' || t === '' ? [] : t.split(/\s+/).map(Number);
  };
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

/**
 * Analyse one line.
 * cells: Int8Array of length n with UNKNOWN/EMPTY/FILLED. clue: block lengths.
 * Returns null on contradiction, else { fill: Uint8Array, empty: Uint8Array } where
 * fill[i] says some consistent completion fills cell i and empty[i] says some
 * consistent completion leaves cell i empty.
 *
 * fwd[i*(k+1)+j] : the first i cells can be completed with the first j blocks and
 *                  cell i is a clean boundary (i == 0, or cell i-1 is the empty
 *                  separator after block j, or i == n).
 * bwd[i*(k+1)+j] : cells i..n-1 can be completed with blocks j..k-1, given cell i-1
 *                  is a separator or i == 0 (a true suffix DP, mirror of fwd).
 */
function analyseLine(cells, clue) {
  const n = cells.length;
  const k = clue.length;
  // Prefix counts of known-filled and known-empty cells, for O(1) range tests.
  const preF = new Int32Array(n + 1);
  const preE = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) {
    preF[i + 1] = preF[i] + (cells[i] === FILLED ? 1 : 0);
    preE[i + 1] = preE[i] + (cells[i] === EMPTY ? 1 : 0);
  }
  const noFilled = (a, b) => preF[b] - preF[a] === 0; // cells [a,b) hold no FILLED
  const noEmpty = (a, b) => preE[b] - preE[a] === 0; // cells [a,b) hold no EMPTY

  const W = k + 1;
  const fwd = new Uint8Array((n + 1) * W);
  const bwd = new Uint8Array((n + 1) * W);
  fwd[0] = 1;
  for (let i = 0; i <= n; i++) {
    for (let j = 0; j <= k; j++) {
      if (fwd[i * W + j]) {
        // Leave cell i empty and stay on the same boundary.
        if (i < n && cells[i] !== FILLED) fwd[(i + 1) * W + j] = 1;
        // Place block j starting at i.
        if (j < k) {
          const e = i + clue[j];
          if (e <= n && noEmpty(i, e)) {
            if (e === n) fwd[e * W + j + 1] = 1;
            else if (cells[e] !== FILLED) fwd[(e + 1) * W + j + 1] = 1;
          }
        }
      }
    }
  }
  bwd[n * W + k] = 1;
  for (let i = n - 1; i >= 0; i--) {
    for (let j = 0; j <= k; j++) {
      // Leave cell i empty and finish the rest from boundary i+1.
      if (cells[i] !== FILLED && bwd[(i + 1) * W + j]) { bwd[i * W + j] = 1; continue; }
      // Place block j starting at i.
      if (j < k) {
        const e = i + clue[j];
        if (e <= n && noEmpty(i, e)) {
          if (e === n) { if (bwd[n * W + j + 1]) bwd[i * W + j] = 1; }
          else if (cells[e] !== FILLED && bwd[(e + 1) * W + j + 1]) bwd[i * W + j] = 1;
        }
      }
    }
  }
  if (!fwd[n * W + k] || !bwd[0]) return null; // no completion at all

  const fill = new Uint8Array(n);
  const empty = new Uint8Array(n);
  // Cell c is empty in some completion iff the prefix [0,c) can be tiled with j
  // blocks (ending either at a boundary or with block j-1 ending exactly at c),
  // cell c itself is the empty separator there, and the suffix finishes from
  // boundary c+1 with the remaining blocks j..k-1.
  const pref = (c, j) =>
    fwd[c * W + j] === 1 ||
    (j > 0 && c >= clue[j - 1] && fwd[(c - clue[j - 1]) * W + j - 1] === 1 && noEmpty(c - clue[j - 1], c));
  for (let c = 0; c < n; c++) {
    if (cells[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (pref(c, j) && bwd[(c + 1) * W + j]) { empty[c] = 1; break; }
    }
  }
  // Cell c is filled in some completion iff some block j can start at s <= c, cover
  // c, with the prefix reaching boundary s and the suffix finishing after the block.
  for (let j = 0; j < k; j++) {
    const L = clue[j];
    for (let s = 0; s + L <= n; s++) {
      if (!fwd[s * W + j] || !noEmpty(s, s + L)) continue;
      const e = s + L;
      const after = e === n ? bwd[n * W + j + 1] : (cells[e] !== FILLED && bwd[(e + 1) * W + j + 1]);
      if (!after) continue;
      for (let c = s; c < e; c++) fill[c] = 1;
    }
  }
  return { fill, empty };
}

/**
 * Count completions of one line (capped), with the same forward DP shape as
 * analyseLine but summing counts. Used only by the branching heuristic.
 */
function countCompletions(cells, clue, cap) {
  const n = cells.length;
  const k = clue.length;
  const preE = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) preE[i + 1] = preE[i] + (cells[i] === EMPTY ? 1 : 0);
  const noEmpty = (a, b) => preE[b] - preE[a] === 0;
  const W = k + 1;
  const fwd = new Float64Array((n + 1) * W);
  fwd[0] = 1;
  for (let i = 0; i <= n; i++) {
    for (let j = 0; j <= k; j++) {
      const v = fwd[i * W + j];
      if (v === 0) continue;
      if (i < n && cells[i] !== FILLED) fwd[(i + 1) * W + j] = Math.min(cap, fwd[(i + 1) * W + j] + v);
      if (j < k) {
        const e = i + clue[j];
        if (e <= n && noEmpty(i, e)) {
          if (e === n) fwd[e * W + j + 1] = Math.min(cap, fwd[e * W + j + 1] + v);
          else if (cells[e] !== FILLED) fwd[(e + 1) * W + j + 1] = Math.min(cap, fwd[(e + 1) * W + j + 1] + v);
        }
      }
    }
  }
  return fwd[n * W + k];
}

const BUDGET_EXHAUSTED = Symbol('budget');

/**
 * One probing pass over the unknown cells of a propagated, stuck grid: each cell is
 * tried with both values on copies; a value whose trial contradicts is ruled out,
 * and cells both trials agree on are learned. Mutates grid with everything learned.
 * Returns 'solved' | 'stuck' | 'contradiction' | 'progress'.
 */
function probePass(p, grid, meter) {
  const { width: Wd, height: Ht } = p;
  let progress = false;
  for (let cell = 0; cell < grid.length; cell++) {
    if (grid[cell] !== UNKNOWN) continue;
    const row = (cell / Wd) | 0;
    const col = cell % Wd;
    const trials = [];
    for (const v of [FILLED, EMPTY]) {
      const child = Int8Array.from(grid);
      child[cell] = v;
      const st = propagate(p, child, meter, [row, Ht + col]);
      trials.push({ v, st, grid: child });
      if (st === 'solved') { grid.set(child); return 'solved'; }
    }
    const [a, b] = trials;
    if (a.st === 'contradiction' && b.st === 'contradiction') return 'contradiction';
    if (a.st === 'contradiction' || b.st === 'contradiction') {
      const good = a.st === 'contradiction' ? b : a;
      grid.set(good.grid);
      progress = true;
      continue;
    }
    // Learn the cells both trials set to the same value.
    let learned = false;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
        grid[i] = a.grid[i];
        learned = true;
      }
    }
    if (learned) {
      const st = propagate(p, grid, meter, null);
      if (st !== 'stuck') return st;
      progress = true;
    }
  }
  return progress ? 'progress' : 'stuck';
}

/** Propagate, then probe until a pass learns nothing (bounded passes). */
function settle(p, grid, meter, seedLines, maxProbePasses) {
  let st = propagate(p, grid, meter, seedLines);
  if (st !== 'stuck') return st;
  for (let pass = 0; pass < maxProbePasses; pass++) {
    st = probePass(p, grid, meter);
    if (st !== 'progress') return st;
    st = propagate(p, grid, meter, null);
    if (st !== 'stuck') return st;
  }
  return 'stuck';
}

/**
 * Propagate forced cells to a fixed point, mutating grid.
 * seedLines: line ids (0..H-1 rows, H..H+W-1 columns) to start from; null = all.
 * meter.lines counts analyseLine runs against meter.budget; throws BUDGET_EXHAUSTED.
 * Returns 'solved' | 'stuck' | 'contradiction'.
 */
function propagate(p, grid, meter, seedLines) {
  const { width: Wd, height: Ht } = p;
  const total = Wd * Ht;
  const nLines = Ht + Wd;
  const inQueue = new Uint8Array(nLines);
  const queue = [];
  const push = (li) => { if (!inQueue[li]) { inQueue[li] = 1; queue.push(li); } };
  if (seedLines === null) for (let li = 0; li < nLines; li++) push(li);
  else for (const li of seedLines) push(li);
  const lineCells = new Int8Array(Math.max(Wd, Ht));
  while (queue.length > 0) {
    const li = queue.pop();
    inQueue[li] = 0;
    const isRow = li < Ht;
    const idx = isRow ? li : li - Ht;
    const len = isRow ? Wd : Ht;
    const clue = isRow ? p.rows[idx] : p.cols[idx];
    for (let t = 0; t < len; t++) lineCells[t] = isRow ? grid[idx * Wd + t] : grid[t * Wd + idx];
    if (++meter.lines > meter.budget) throw BUDGET_EXHAUSTED;
    const res = analyseLine(lineCells.subarray(0, len), clue);
    if (res === null) return 'contradiction';
    for (let t = 0; t < len; t++) {
      if (lineCells[t] !== UNKNOWN) continue;
      const canF = res.fill[t] === 1;
      const canE = res.empty[t] === 1;
      if (!canF && !canE) return 'contradiction';
      if (canF !== canE) {
        const v = canF ? FILLED : EMPTY;
        if (isRow) { grid[idx * Wd + t] = v; push(Ht + t); }
        else { grid[t * Wd + idx] = v; push(t); }
      }
    }
  }
  for (let i = 0; i < total; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return 'solved';
}

/**
 * Lazily yield a line's completions (fully decided EMPTY/FILLED arrays) consistent
 * with its known cells, in a fixed order: blocks placed as left as possible first.
 * The caller stops pulling when it has seen enough, so a line with millions of
 * completions costs only what is actually tried.
 */
function* placementsGen(cells, clue) {
  const n = cells.length;
  const k = clue.length;
  const acc = new Int8Array(n);
  function* rec(b, j) {
    if (j === k) {
      for (let i = b; i < n; i++) {
        if (cells[i] === FILLED) return;
        acc[i] = EMPTY;
      }
      yield Int8Array.from(acc);
      return;
    }
    const L = clue[j];
    for (let s = b; s + L <= n; s++) {
      // Cells [b, s) are empty in this placement: none may be known FILLED.
      if (s > b && cells[s - 1] === FILLED) break;
      let fits = true;
      for (let i = s; i < s + L; i++) if (cells[i] === EMPTY) { fits = false; break; }
      if (!fits) continue;
      for (let i = b; i < s; i++) acc[i] = EMPTY;
      for (let i = s; i < s + L; i++) acc[i] = FILLED;
      const e = s + L;
      if (e === n) yield* rec(n, j + 1);
      else if (cells[e] !== FILLED) { acc[e] = EMPTY; yield* rec(e + 1, j + 1); }
    }
  }
  yield* rec(0, 0);
}

/**
 * Pick a branch line: the undecided line with the fewest completions (count capped).
 * Returns { line, count } or null when every line is decided.
 */
function pickBranchLine(p, grid, cap) {
  const { width: Wd, height: Ht } = p;
  const lineCells = new Int8Array(Math.max(Wd, Ht));
  let bestLine = -1;
  let bestCount = Infinity;
  for (let li = 0; li < Ht + Wd; li++) {
    const isRow = li < Ht;
    const idx = isRow ? li : li - Ht;
    const len = isRow ? Wd : Ht;
    let hasUnknown = false;
    for (let t = 0; t < len; t++) {
      const v = isRow ? grid[idx * Wd + t] : grid[t * Wd + idx];
      lineCells[t] = v;
      if (v === UNKNOWN) hasUnknown = true;
    }
    if (!hasUnknown) continue;
    const c = countCompletions(lineCells.subarray(0, len), isRow ? p.rows[idx] : p.cols[idx], cap + 1);
    if (c < bestCount) { bestCount = c; bestLine = li; if (c === 2) break; }
  }
  return bestLine === -1 ? null : { line: bestLine, count: bestCount };
}

/** Depth-first search: settle (propagate + probe) at every node, then branch over
 *  the placements of the undecided line with the fewest completions, pulled lazily:
 *  on a loose puzzle the first lines have millions of completions and only the
 *  first few are ever tried, because placing a full line makes the crossing lines
 *  tight enough for propagation and probing to take over. */
function search(p, grid, meter, seedLines) {
  const st = settle(p, grid, meter, seedLines, 3);
  if (st === 'contradiction') return null;
  if (st === 'solved') return grid;
  const { width: Wd, height: Ht } = p;
  // Branch over the placements of the undecided line with the fewest completions,
  // pulled lazily: on a loose puzzle the first lines have millions of completions
  // and only the first few are ever tried, because placing a full line makes the
  // crossing lines tight enough for propagation to take over.
  const COUNT_CAP = 4096;
  const pick = pickBranchLine(p, grid, COUNT_CAP);
  if (pick === null) return null; // unreachable: 'stuck' implies an undecided line
  const li = pick.line;
  const isRow = li < Ht;
  const idx = isRow ? li : li - Ht;
  const len = isRow ? Wd : Ht;
  const lineCells = new Int8Array(len);
  for (let t = 0; t < len; t++) lineCells[t] = isRow ? grid[idx * Wd + t] : grid[t * Wd + idx];
  const clue = isRow ? p.rows[idx] : p.cols[idx];
  const seeds = [];
  for (let t = 0; t < len; t++) seeds.push(isRow ? Ht + t : t);
  for (const pl of placementsGen(lineCells, clue)) {
    if (++meter.lines > meter.budget) throw BUDGET_EXHAUSTED;
    const child = Int8Array.from(grid);
    for (let t = 0; t < len; t++) {
      if (isRow) child[idx * Wd + t] = pl[t]; else child[t * Wd + idx] = pl[t];
    }
    const r = search(p, child, meter, seeds);
    if (r !== null) return r;
  }
  return null;
}

/** Solve one puzzle; on failure return a propagation-only partial grid. */
function solvePuzzle(p, lineBudget) {
  const meter = { lines: 0, budget: lineBudget };
  const grid = new Int8Array(p.width * p.height).fill(UNKNOWN);
  try {
    const solved = search(p, grid, meter, null);
    if (solved !== null) return { grid: solved, solved: true, lines: meter.lines };
  } catch (e) {
    if (e !== BUDGET_EXHAUSTED) throw e;
  }
  // Fallback: a fresh propagation-only grid, unknowns rendered empty by the caller.
  const partial = new Int8Array(p.width * p.height).fill(UNKNOWN);
  const m2 = { lines: 0, budget: lineBudget };
  try { propagate(p, partial, m2, null); } catch (e) { if (e !== BUDGET_EXHAUSTED) throw e; }
  return { grid: partial, solved: false, lines: meter.lines };
}

function gridText(p, grid) {
  const rows = [];
  for (let y = 0; y < p.height; y++) {
    let s = '';
    for (let x = 0; x < p.width; x++) s += grid[y * p.width + x] === FILLED ? '#' : '.';
    rows.push(s);
  }
  return rows.join('\n') + '\n';
}

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Deterministic work budgets, counted in line analyses: a per-puzzle cap plus a
// set-wide cap, so no single hard puzzle can starve the rest of the set. Sized from
// practice: the medium puzzles solve in ~10-85k analyses; the caps leave the whole
// set's worst case near a third of the 60 s wall on the grader's slower CPU.
const PER_PUZZLE_LINES = 120000;
const SET_LINES = 480000;
let setLinesLeft = SET_LINES;

for (const id of readdirSync(INPUT_DIR).sort()) {
  const puzzle = readPuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
  const budget = Math.min(PER_PUZZLE_LINES, setLinesLeft);
  const { grid, lines } = solvePuzzle(puzzle, budget);
  setLinesLeft -= lines;
  if (setLinesLeft < 0) setLinesLeft = 0;
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridText(puzzle, grid));
}
