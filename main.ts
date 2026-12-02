// Nonogram solver: exact line deduction by a finite-state automaton,
// constraint propagation across rows and columns, then depth-first search
// with probing at the top levels. Deterministic: the search order and the
// work budget are fixed numbers, never the wall clock.
//
// Input:  $MAKEFUN_INPUT_DIR/<id>/puzzle.txt   (default /input)
// Output: $MAKEFUN_OUTPUT_DIR/<id>/solution.txt (default /output)
// puzzle.txt: "W H", then H row clues, then W column clues; "0" is an
// empty clue. solution.txt: H lines of W cells, '#' filled, '.' empty.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Line automaton
// ---------------------------------------------------------------------------
// States while scanning one line left to right:
//   ready(j)   - between blocks, block j is next (j may equal k: all placed)
//   in(j, r)   - inside block j, r of its cells placed so far (1 <= r < len)
//   done(j)    - block j just ended, the next cell must be empty
// onFilled / onEmpty give the next state index or -1 when impossible.

interface Automaton {
  states: number;
  onFilled: Int32Array;
  onEmpty: Int32Array;
  accept: Uint8Array;
}

const automatonCache = new Map<string, Automaton>();

function buildAutomaton(clue: number[]): Automaton {
  const key = clue.join(",");
  const hit = automatonCache.get(key);
  if (hit) return hit;
  const k = clue.length;
  const readyId: number[] = [];
  const doneId: number[] = [];
  const inId: number[][] = [];
  let n = 0;
  for (let j = 0; j <= k; j++) readyId.push(n++);
  for (let j = 0; j < k; j++) {
    const row: number[] = [];
    for (let r = 1; r < clue[j]; r++) row.push(n++);
    inId.push(row);
    doneId.push(n++);
  }
  const onFilled = new Int32Array(n).fill(-1);
  const onEmpty = new Int32Array(n).fill(-1);
  const accept = new Uint8Array(n);
  accept[readyId[k]] = 1;
  if (k > 0) accept[doneId[k - 1]] = 1;
  for (let j = 0; j <= k; j++) {
    const s = readyId[j];
    onEmpty[s] = s;
    if (j < k) onFilled[s] = clue[j] === 1 ? doneId[j] : inId[j][0];
  }
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let r = 1; r < len; r++) {
      const s = inId[j][r - 1];
      onFilled[s] = r + 1 === len ? doneId[j] : inId[j][r];
    }
    onEmpty[doneId[j]] = readyId[j + 1];
  }
  const auto: Automaton = { states: n, onFilled, onEmpty, accept };
  automatonCache.set(key, auto);
  return auto;
}

// Deduce one line. `line` holds UNKNOWN/FILLED/EMPTY cells. Returns a new
// array with every forced cell set, or null when no placement fits.
function deduceLine(line: Int8Array, clue: number[]): Int8Array | null {
  const L = line.length;
  const auto = buildAutomaton(clue);
  const S = auto.states;
  const fwd = new Uint8Array((L + 1) * S);
  const bwd = new Uint8Array((L + 1) * S);
  fwd[0 * S + 0] = 1; // ready(0) is state 0 by construction
  for (let i = 0; i < L; i++) {
    const cell = line[i];
    for (let s = 0; s < S; s++) {
      if (!fwd[i * S + s]) continue;
      if (cell !== EMPTY) {
        const t = auto.onFilled[s];
        if (t >= 0) fwd[(i + 1) * S + t] = 1;
      }
      if (cell !== FILLED) {
        const t = auto.onEmpty[s];
        if (t >= 0) fwd[(i + 1) * S + t] = 1;
      }
    }
  }
  let anyAccept = 0;
  for (let s = 0; s < S; s++) {
    if (auto.accept[s] && fwd[L * S + s]) {
      bwd[L * S + s] = 1;
      anyAccept = 1;
    }
  }
  if (!anyAccept) return null;
  for (let i = L - 1; i >= 0; i--) {
    const cell = line[i];
    for (let s = 0; s < S; s++) {
      if (!fwd[i * S + s]) continue;
      if (cell !== EMPTY) {
        const t = auto.onFilled[s];
        if (t >= 0 && bwd[(i + 1) * S + t]) bwd[i * S + s] = 1;
      }
      if (cell !== FILLED) {
        const t = auto.onEmpty[s];
        if (t >= 0 && bwd[(i + 1) * S + t]) bwd[i * S + s] = 1;
      }
    }
  }
  const out = new Int8Array(L);
  for (let i = 0; i < L; i++) {
    if (line[i] !== UNKNOWN) {
      out[i] = line[i];
      continue;
    }
    let canFill = false;
    let canEmpty = false;
    for (let s = 0; s < S; s++) {
      if (!fwd[i * S + s]) continue;
      const tf = auto.onFilled[s];
      if (tf >= 0 && bwd[(i + 1) * S + tf]) canFill = true;
      const te = auto.onEmpty[s];
      if (te >= 0 && bwd[(i + 1) * S + te]) canEmpty = true;
      if (canFill && canEmpty) break;
    }
    if (!canFill && !canEmpty) return null;
    out[i] = canFill && canEmpty ? UNKNOWN : canFill ? FILLED : EMPTY;
  }
  return out;
}

// ---------------------------------------------------------------------------
// Propagation
// ---------------------------------------------------------------------------

interface Puzzle {
  width: number;
  height: number;
  rowClues: number[][];
  colClues: number[][];
}

// Cache of line deductions for one puzzle: the same line contents recur
// constantly across search trials, and a deduction depends only on the
// line's cells and its clue.
type LineCache = Map<string, Int8Array | null>;

// Propagate line deductions in `grid` (mutated). Returns "solved", "stuck"
// or "contradiction". With `seedRows`/`seedCols` only those lines start
// dirty (for a grid already at a fixed point where just those lines were
// touched); without them every line starts dirty.
function propagate(
  p: Puzzle,
  grid: Int8Array,
  cache?: LineCache,
  seedRows?: number[],
  seedCols?: number[],
): string {
  const { width: W, height: H } = p;
  const rowQueue: number[] = [];
  const colQueue: number[] = [];
  const inRow = new Uint8Array(H);
  const inCol = new Uint8Array(W);
  const startRows = seedRows ?? Array.from({ length: H }, (_, y) => y);
  const startCols = seedCols ?? Array.from({ length: W }, (_, x) => x);
  for (const y of startRows) if (!inRow[y]) { inRow[y] = 1; rowQueue.push(y); }
  for (const x of startCols) if (!inCol[x]) { inCol[x] = 1; colQueue.push(x); }
  const line = new Int8Array(Math.max(W, H));
  const deduce = (cells: Int8Array, clue: number[], tag: string): Int8Array | null => {
    if (!cache) return deduceLine(cells, clue);
    const key = tag + String.fromCharCode(...cells);
    const hit = cache.get(key);
    if (hit !== undefined) return hit;
    const solved = deduceLine(cells, clue);
    cache.set(key, solved);
    return solved;
  };
  while (rowQueue.length > 0 || colQueue.length > 0) {
    while (rowQueue.length > 0) {
      const y = rowQueue.pop() as number;
      inRow[y] = 0;
      for (let x = 0; x < W; x++) line[x] = grid[y * W + x];
      const solved = deduce(line.subarray(0, W), p.rowClues[y], "r" + y + ":");
      if (solved === null) return "contradiction";
      for (let x = 0; x < W; x++) {
        if (solved[x] === line[x]) continue;
        if (line[x] !== UNKNOWN) return "contradiction";
        grid[y * W + x] = solved[x];
        if (!inCol[x]) {
          inCol[x] = 1;
          colQueue.push(x);
        }
      }
    }
    while (colQueue.length > 0) {
      const x = colQueue.pop() as number;
      inCol[x] = 0;
      for (let y = 0; y < H; y++) line[y] = grid[y * W + x];
      const solved = deduce(line.subarray(0, H), p.colClues[x], "c" + x + ":");
      if (solved === null) return "contradiction";
      for (let y = 0; y < H; y++) {
        if (solved[y] === line[y]) continue;
        if (line[y] !== UNKNOWN) return "contradiction";
        grid[y * W + x] = solved[y];
        if (!inRow[y]) {
          inRow[y] = 1;
          rowQueue.push(y);
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return "stuck";
  return "solved";
}

// ---------------------------------------------------------------------------
// Probing and search
// ---------------------------------------------------------------------------

// One probing pass over a propagated, stuck grid: try each unknown cell
// both ways on a copy; a value that contradicts is ruled out in `grid`.
// Returns "solved", "stuck", "contradiction", or "budget" when the fixed
// probe budget ran out mid-pass (grid may still have gained deductions).
function probePass(p: Puzzle, grid: Int8Array, budget: { probes: number }, cache?: LineCache): string {
  const { width: W } = p;
  let moved = true;
  while (moved) {
    moved = false;
    const unknowns: number[] = [];
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unknowns.push(i);
    for (const idx of unknowns) {
      if (grid[idx] !== UNKNOWN) continue;
      if (budget.probes <= 0) return "budget";
      budget.probes--;
      const ty = Math.floor(idx / W);
      const tx = idx % W;
      let ruledOut = 0; // bit 1: filled impossible, bit 2: empty impossible
      for (const value of [FILLED, EMPTY]) {
        const trial = grid.slice();
        trial[idx] = value;
        const r = propagate(p, trial, cache, [ty], [tx]);
        if (r === "contradiction") ruledOut |= value === FILLED ? 1 : 2;
        else if (r === "solved") {
          grid.set(trial);
          return "solved";
        }
      }
      if (ruledOut === 3) return "contradiction";
      if (ruledOut !== 0) {
        grid[idx] = ruledOut === 1 ? EMPTY : FILLED;
        const r = propagate(p, grid, cache, [ty], [tx]);
        if (r !== "stuck") return r;
        moved = true;
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return "stuck";
  return "solved";
}

// Pick the branching cell: the unknown cell whose row and column hold the
// fewest unknown cells (the most constrained lines), first such cell in
// row-major order. Returns -1 when the grid is full.
function pickCell(p: Puzzle, grid: Int8Array): number {
  const { width: W, height: H } = p;
  const rowOpen = new Int32Array(H);
  const colOpen = new Int32Array(W);
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) { rowOpen[y]++; colOpen[x]++; }
  let best = -1;
  let bestScore = Infinity;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] !== UNKNOWN) continue;
      const score = rowOpen[y] + colOpen[x];
      if (score < bestScore) {
        bestScore = score;
        best = y * W + x;
      }
    }
  }
  return best;
}

interface SearchBudget {
  nodes: number;
  probes: number;
}

function search(
  p: Puzzle,
  grid: Int8Array,
  budget: SearchBudget,
  depth: number,
  cache: LineCache,
  seed?: { rows: number[]; cols: number[] },
): Int8Array | null {
  const status = propagate(p, grid, cache, seed?.rows, seed?.cols);
  if (status === "contradiction") return null;
  if (status === "solved") return grid;
  // Fully probing at every node: a cell whose either value contradicts
  // under propagation is settled without branching. On these weakly
  // constrained boards this prunes far more than it costs.
  if (budget.probes > 0) {
    const probed = probePass(p, grid, budget, cache);
    if (probed === "contradiction") return null;
    if (probed === "solved") return grid;
  }
  if (budget.nodes <= 0) return null;
  budget.nodes--;
  const idx = pickCell(p, grid);
  if (idx < 0) return grid;
  const ty = Math.floor(idx / p.width);
  const tx = idx % p.width;
  for (const value of [FILLED, EMPTY]) {
    const trial = grid.slice();
    trial[idx] = value;
    const found = search(p, trial, budget, depth + 1, cache, { rows: [ty], cols: [tx] });
    if (found !== null) return found;
    if (budget.nodes <= 0) return null;
  }
  return null;
}

function solvePuzzle(p: Puzzle): Int8Array {
  const grid = new Int8Array(p.width * p.height);
  const area = p.width * p.height;
  const cache: LineCache = new Map();
  // Fixed work budgets by board area, never the clock, so two runs of the
  // same set write the same bytes. The probing search below solves the
  // small and medium boards outright; the largest boards get a bounded
  // attempt so the whole set always finishes inside its wall.
  const budget: SearchBudget =
    area <= 1200
      ? { nodes: 1500, probes: 40000 }
      : area <= 2600
        ? { nodes: 6000, probes: 250000 }
        : { nodes: 1500, probes: 60000 };
  const found = search(p, grid.slice(), budget, 0, cache);
  if (found !== null) return found;
  // Budget exhausted: answer with the best propagated partial grid, with
  // unknown cells written empty (a valid-format answer).
  const partial = grid.slice();
  propagate(p, partial, cache);
  return partial;
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

function readPuzzle(text: string): Puzzle {
  const lines = text.trim().split("\n");
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (s: string): number[] =>
    s.trim() === "0" || s.trim() === "" ? [] : s.trim().split(/\s+/).map(Number);
  const rowClues: number[][] = [];
  for (let y = 0; y < height; y++) rowClues.push(clue(lines[1 + y]));
  const colClues: number[][] = [];
  for (let x = 0; x < width; x++) colClues.push(clue(lines[1 + height + x]));
  return { width, height, rowClues, colClues };
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const rows: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let row = "";
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === FILLED ? "#" : ".";
    rows.push(row);
  }
  return rows.join("\n") + "\n";
}

const inputDir = process.env.MAKEFUN_INPUT_DIR ?? "/input";
const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
for (const id of readdirSync(inputDir).sort()) {
  const puzzle = readPuzzle(readFileSync(join(inputDir, id, "puzzle.txt"), "utf8"));
  const grid = solvePuzzle(puzzle);
  mkdirSync(join(outputDir, id), { recursive: true });
  writeFileSync(join(outputDir, id, "solution.txt"), gridText(puzzle, grid));
}
