import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { resolve, join } from 'node:path';
import { fileURLToPath } from 'node:url';

// Domains: filled=1, empty=2, undecided=3. Prefix/suffix dynamic programs
// count all legal placements, without enumerating a line's exponential domain.
export function lineSupports(v, runs) {
  const n = v.length, m = runs.length, z = n + 1;
  const f = new Float64Array((m + 1) * z), b = new Float64Array(f.length);
  const holes = new Uint8Array(z);
  for (let p = 0; p < n; p++) holes[p + 1] = holes[p] + (v[p] === 2);
  f[0] = 1;
  for (let p = 1; p <= n; p++) if (v[p - 1] !== 1) f[p] = f[p - 1];
  for (let k = 1; k <= m; k++) {
    const off = k * z, prev = off - z, len = runs[k - 1];
    for (let p = 1; p <= n; p++) {
      let ways = v[p - 1] === 1 ? 0 : f[off + p - 1];
      const s = p - len;
      if (s >= 0 && holes[p] === holes[s]) {
        if (s === 0) ways += f[prev];
        else if (v[s - 1] !== 1) ways += f[prev + s - 1];
      }
      f[off + p] = ways;
    }
  }
  const count = f[m * z + n];
  if (!count) return null;
  b[m * z + n] = 1;
  for (let p = n - 1; p >= 0; p--) if (v[p] !== 1) b[m * z + p] = b[m * z + p + 1];
  for (let k = m - 1; k >= 0; k--) {
    const off = k * z, next = off + z, len = runs[k];
    for (let p = n - 1; p >= 0; p--) {
      let ways = v[p] === 1 ? 0 : b[off + p + 1];
      const e = p + len;
      if (e <= n && holes[e] === holes[p]) {
        if (e === n) ways += b[next + n];
        else if (v[e] !== 1) ways += b[next + e + 1];
      }
      b[off + p] = ways;
    }
  }
  const cover = new Int16Array(z), mass = new Float64Array(z);
  for (let k = 0; k < m; k++) for (let s = 0, e = runs[k]; e <= n; s++, e++) {
    if (holes[e] !== holes[s]) continue;
    const l = s === 0 ? (k === 0 ? 1 : 0) : v[s - 1] !== 1 ? f[k * z + s - 1] : 0;
    const r = e === n ? (k + 1 === m ? 1 : 0) : v[e] !== 1 ? b[(k + 1) * z + e + 1] : 0;
    if (l && r) { cover[s]++; cover[e]--; mass[s] += l * r; mass[e] -= l * r; }
  }
  const domains = new Uint8Array(n), probability = new Float32Array(n);
  let c = 0, w = 0;
  for (let p = 0; p < n; p++) {
    c += cover[p]; w += mass[p];
    let empty = false;
    if (v[p] !== 1) for (let k = 0; k <= m; k++) if (f[k * z + p] && b[k * z + p + 1]) { empty = true; break; }
    domains[p] = (c ? 1 : 0) | (empty ? 2 : 0);
    probability[p] = Math.max(0, Math.min(1, w / count));
  }
  return { domains, probability, count };
}

export function automaton(runs, length) {
  const zero = [], one = []; let gap = 0;
  for (const run of runs) {
    zero[gap] = gap; one[gap] = gap + 1;
    for (let j = 1; j <= run; j++) { zero[gap + j] = j === run ? gap + run + 1 : -1; one[gap + j] = j < run ? gap + j + 1 : -1; }
    gap += run + 1;
  }
  zero[gap] = gap; one[gap] = -1;
  return { zero, one, size: gap + 1, accept: runs.length ? [gap - 1, gap] : [0], f: new Float64Array((length + 1) * (gap + 1)), b: new Float64Array((length + 1) * (gap + 1)) };
}

// Sum-product messages of the regular-language constraint. Each outgoing
// message omits that cell's incoming likelihood (the cavity distribution).
export function weightedLine(v, incoming, machine) {
  const { zero, one, size: S, accept, f, b } = machine, n = v.length;
  f.fill(0); b.fill(0); f[0] = 1;
  const weights = Float64Array.from(v, (d, i) => d === 1 ? 1 : d === 2 ? 0 : Math.max(1e-8, Math.min(1 - 1e-8, incoming[i])));
  for (let i = 0; i < n; i++) {
    const cur = i * S, next = cur + S, p = weights[i]; let scale = 0;
    const lo = Math.max(0, S - 2 - n + i), hi = Math.min(i, S - 1);
    for (let s = lo; s <= hi; s++) if (f[cur + s]) {
      if (zero[s] >= 0) f[next + zero[s]] += f[cur + s] * (1 - p);
      if (one[s] >= 0) f[next + one[s]] += f[cur + s] * p;
    }
    if (i % 16 === 15) {
      for (let s = 0; s < S; s++) scale += f[next + s];
      if (!scale) return null;
      for (let s = 0; s < S; s++) f[next + s] /= scale;
    }
  }
  for (const s of accept) b[n * S + s] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const cur = i * S, next = cur + S, p = weights[i]; let scale = 0;
    const lo = Math.max(0, S - 2 - n + i), hi = Math.min(i, S - 1);
    for (let s = lo; s <= hi; s++) {
      const a = (zero[s] < 0 ? 0 : b[next + zero[s]] * (1 - p)) + (one[s] < 0 ? 0 : b[next + one[s]] * p);
      b[cur + s] = a; scale += a;
    }
    if (!scale) return null;
    if (i % 16 === 0) for (let s = lo; s <= hi; s++) b[cur + s] /= scale;
  }
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const cur = i * S, next = cur + S; let a = 0, c = 0;
    for (let s = Math.max(0, S - 2 - n + i); s <= Math.min(i, S - 1); s++) if (f[cur + s]) {
      if (one[s] >= 0) a += f[cur + s] * b[next + one[s]];
      if (zero[s] >= 0) c += f[cur + s] * b[next + zero[s]];
    }
    out[i] = a + c ? a / (a + c) : .5;
  }
  return out;
}

export function parsePuzzle(text) {
  const lines = text.trim().split(/\r?\n/), [width, height] = lines[0].trim().split(/\s+/).map(Number);
  if (!Number.isInteger(width) || !Number.isInteger(height) || width < 1 || height < 1 || width > 100 || height > 100 || lines.length !== width + height + 1) throw Error('Invalid puzzle dimensions');
  const clues = lines.slice(1).map(s => s.trim() === '0' ? [] : s.trim().split(/\s+/).map(Number));
  for (let k = 0; k < clues.length; k++) {
    const r = clues[k], n = k < height ? width : height;
    if (r.some(x => !Number.isInteger(x) || x < 1) || r.reduce((a, b) => a + b, 0) + Math.max(0, r.length - 1) > n) throw Error('Invalid clue');
  }
  return { width, height, clues };
}

export function solvePuzzle(puzzle, limit = 80000000) {
  const { width: W, height: H, clues } = puzzle, N = W * H, L = W + H;
  const lines = clues.map((r, k) => ({ r, cells: Int32Array.from({ length: k < H ? W : H }, (_, p) => k < H ? k * W + p : p * W + k - H), cache: new Map() }));
  for (const line of lines) line.machine = automaton(line.r, line.cells.length);
  const stats = { work: 0, calls: 0, nodes: 0, hits: 0, initialUnknown: N, solved: false };
  const stop = {}, root = new Uint8Array(N).fill(3);
  let best = root, bestKnown = 0, cacheSize = 0;
  function propagate(board, seed, prior, why = Array(N).fill(0n)) {
    const q = seed ? seed.slice() : Array.from({ length: L }, (_, i) => i), queued = new Uint8Array(L), meta = prior ? prior.slice() : new Array(L);
    for (const k of q) queued[k] = 1;
    for (let qi = 0; qi < q.length; qi++) {
      const k = q[qi], line = lines[k], n = line.cells.length;
      queued[k] = 0;
      stats.calls++; stats.work += n * (line.r.length + 1);
      if (stats.work > limit) throw stop;
      const v = Uint8Array.from(line.cells, i => board[i]), key = v.join('');
      let reason = 0n;
      for (const i of line.cells) if (board[i] !== 3) reason |= why[i];
      let s;
      if (line.cache.has(key)) { s = line.cache.get(key); stats.hits++; }
      else {
        s = lineSupports(v, line.r);
        if (cacheSize < 20000) { line.cache.set(key, s); cacheSize++; }
      }
      if (s === null) return { conflict: reason };
      meta[k] = s;
      for (let p = 0; p < n; p++) {
        const i = line.cells[p], d = board[i] & s.domains[p];
        if (!d) return { conflict: reason };
        if (d !== board[i]) {
          board[i] = d; why[i] = reason;
          const other = k < H ? H + p : p;
          if (!queued[other]) { queued[other] = 1; q.push(other); }
        }
      }
    }
    let known = 0;
    for (const d of board) if (d !== 3) known++;
    if (known > bestKnown) { bestKnown = known; best = board.slice(); }
    return { board, meta, known, why };
  }
  function valid(board) {
    for (const line of lines) {
      let k = 0, length = 0;
      for (let p = 0; p <= line.cells.length; p++) {
        if (p < line.cells.length && board[line.cells[p]] === 1) length++;
        else if (length) { if (line.r[k++] !== length) return false; length = 0; }
      }
      if (k !== line.r.length) return false;
    }
    return true;
  }
  function search(state, depth, priorMessages) {
    stats.nodes++;
    if (state.known === N) return { answer: state.board };
    if (depth > 1000) throw stop;
    let choice = -1, preferred = 1, messages;
    if (N >= 1000 && N - state.known > 128) {
      messages = priorMessages ? priorMessages.map(a => a.slice()) : [new Float64Array(N).fill(.5), new Float64Array(N).fill(.5)];
      for (let iteration = 0; iteration < (depth ? 1 : 30); iteration++) {
        for (let k = 0; k < L; k++) {
          const line = lines[k], direction = k < H ? 0 : 1;
          stats.work += line.cells.length * Math.min(line.machine.size, line.cells.length - line.machine.size + 3);
          if (stats.work > limit) throw stop;
          const v = Uint8Array.from(line.cells, i => state.board[i]);
          const incoming = Float64Array.from(line.cells, i => messages[1 - direction][i]);
          const out = weightedLine(v, incoming, line.machine);
          for (let p = 0; p < line.cells.length; p++) {
            const i = line.cells[p];
            messages[direction][i] = state.board[i] !== 3 ? (state.board[i] === 1 ? 1 : 0) : out ? .2 * messages[direction][i] + .8 * out[p] : .5;
          }
        }
        let confidence = -1;
        const proposal = new Uint8Array(N);
        for (let i = 0; i < N; i++) {
          const a = messages[0][i] * messages[1][i], b = (1 - messages[0][i]) * (1 - messages[1][i]);
          const p = a + b ? a / (a + b) : .5;
          proposal[i] = state.board[i] !== 3 ? state.board[i] : p >= .5 ? 1 : 2;
          if (state.board[i] === 3 && Math.abs(p - .5) > confidence) { confidence = Math.abs(p - .5); choice = i; preferred = proposal[i]; }
        }
        if (valid(proposal)) return { answer: proposal };
      }
    } else {
      let priority = Infinity;
      for (let i = 0; i < N; i++) if (state.board[i] === 3) {
        const y = (i / W) | 0, x = i % W, r = state.meta[y], c = state.meta[H + x];
        const a = r.probability[x] * c.probability[y], b = (1 - r.probability[x]) * (1 - c.probability[y]);
        const p = a / (a + b || 1), score = Math.log1p(r.count) + Math.log1p(c.count) + Math.abs(p - .5) * .05;
        if (score < priority) { priority = score; choice = i; preferred = p >= .5 ? 1 : 2; }
      }
    }
    if (choice < 0) throw stop;
    const seed = [(choice / W) | 0, H + choice % W], bit = 1n << BigInt(depth);
    let conflict = 0n;
    // Resolve the two failed alternatives. A contradiction independent of the
    // current guess jumps straight back to the decisions that caused it.
    for (const value of [preferred, 3 - preferred]) {
      const board = state.board.slice(), why = state.why.slice(); board[choice] = value; why[choice] = bit;
      const next = propagate(board, seed, state.meta, why);
      const result = next.conflict === undefined ? search(next, depth + 1, messages) : next;
      if (result.answer) return result;
      if (!(result.conflict & bit)) return result;
      conflict |= result.conflict;
    }
    return { conflict: conflict & ~bit };
  }
  let answer = null;
  try {
    const state = propagate(root);
    if (state.conflict === undefined) { stats.initialUnknown = N - state.known; answer = search(state, 0).answer ?? null; }
  } catch (e) { if (e !== stop) throw e; }
  stats.solved = answer !== null;
  return { board: answer ?? best, stats };
}

function run() {
  const input = process.env.MAKEFUN_INPUT_DIR ?? '/input', output = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  for (const id of readdirSync(input).sort()) {
    const puzzle = parsePuzzle(readFileSync(join(input, id, 'puzzle.txt'), 'utf8'));
    const { board, stats } = solvePuzzle(puzzle);
    const rows = Array.from({ length: puzzle.height }, (_, y) => Array.from(board.subarray(y * puzzle.width, (y + 1) * puzzle.width), d => d === 1 ? '#' : '.').join(''));
    mkdirSync(join(output, id), { recursive: true });
    writeFileSync(join(output, id, 'solution.txt'), rows.join('\n') + '\n');
    console.error(id, JSON.stringify(stats));
  }
}
if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) run();
