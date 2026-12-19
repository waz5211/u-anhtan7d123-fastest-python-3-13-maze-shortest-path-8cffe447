"""Fastest maze shortest-path solver (program/v1).

Reads the single file in /input, writes answers to /output/<id>.out.

Algorithm: bidirectional BFS, expanding one whole level at a time.
Two engines share the same level invariant:

  * a bitset engine, where a frontier is one Python int (one bit per
    cell) and a whole level expands with four shifts;
  * a per-cell engine over a padded bytearray, expanding the smaller
    frontier cell by cell.

The bitset engine is used for squarish, mostly-open mazes (where
frontiers are wide); it hands over to the per-cell engine if the
frontier stays narrow (corridor-like maze, where levels are many but
each level is tiny) or if it runs far past the Manhattan scale.

Correctness of the meeting rule: before any expansion, ds + de < L
(the true distance), where ds/de are the depths of the two frontiers.
Indeed, if an expansion made ds + de == L without meeting, the cell
p_{ds} on a shortest path would lie in the S-frontier and p_{ds+1}
would already be discovered by the E side at depth exactly de, so
that expansion would have generated it and met.  Hence the first
expansion whose generated neighbours touch the other frontier gives
ds + de == L exactly, and an empty new frontier means the component
is exhausted without reaching the other side, i.e. -1.

Layout: stride W = C + 1.  Column C is a padding column (wall), so
left/right steps from an edge land on padding instead of wrapping to
the next row; the per-cell grid additionally has wall rows above and
below.  Neighbour steps therefore need no bounds tests.  In the raw
input chunk, byte offset r * W + c is exactly cell (r, c), because
the newline after each row sits in the padding column.
"""

import os

# '#' -> '0', '.' -> '1', '\n' -> '0' (padding), 'S' -> '1', 'E' -> '1'
_BITS_TABLE = bytes.maketrans(b"#.\nSE", b"01011")
# '#' -> 1 (wall), '.' -> 0, '\n' -> 1 (padding), 'S'/'E' -> 0
_STATE_TABLE = bytes.maketrans(b"#.\nSE", b"\x01\x00\x01\x00\x00")
# avail bit '1' (unvisited open) -> state 0, '0' -> state 1 (blocked)
_AVAIL_TABLE = bytes.maketrans(b"01", b"\x01\x00")


def _per_cell(state, w, fs, fe, ds, de):
    """Bidirectional BFS on a padded bytearray.

    state: 0 = unvisited open, 1 = wall/blocked,
           2 = visited from S, 3 = visited from E.
    fs/fe: frontier position lists at depths ds/de.
    """
    st = state
    while True:
        if len(fs) <= len(fe):
            frontier = fs
            mark = 2
            other = 3
            ds += 1
        else:
            frontier = fe
            mark = 3
            other = 2
            de += 1
        nxt = []
        append = nxt.append
        for p in frontier:
            q = p - w
            v = st[q]
            if v == 0:
                st[q] = mark
                append(q)
            elif v == other:
                return ds + de
            q = p + w
            v = st[q]
            if v == 0:
                st[q] = mark
                append(q)
            elif v == other:
                return ds + de
            q = p - 1
            v = st[q]
            if v == 0:
                st[q] = mark
                append(q)
            elif v == other:
                return ds + de
            q = p + 1
            v = st[q]
            if v == 0:
                st[q] = mark
                append(q)
            elif v == other:
                return ds + de
        if not nxt:
            return -1
        if mark == 2:
            fs = nxt
        else:
            fe = nxt


def _switch_to_per_cell(avail, w, rows, fs_bits, fe_bits, ds, de):
    """Convert bitset state to the per-cell engine and finish there.

    avail holds the unvisited open cells; everything else (walls and
    cells already visited by either side) becomes blocked.  Only the
    two frontier cells sets need distinguishing marks: a meeting
    neighbour is always in the other side's latest frontier (see the
    invariant in the module docstring), never in its interior.
    """
    m = rows * w
    # Bit p of avail is cell p; format() gives MSB first, so reverse.
    body = format(avail, "b").zfill(m).encode()[::-1].translate(_AVAIL_TABLE)
    state = bytearray(b"\x01" * ((rows + 2) * w))
    state[w:w + m] = body
    fs = []
    f = fs_bits
    while f:
        lsb = f & -f
        pos = lsb.bit_length() - 1 + w
        state[pos] = 2
        fs.append(pos)
        f ^= lsb
    fe = []
    f = fe_bits
    while f:
        lsb = f & -f
        pos = lsb.bit_length() - 1 + w
        state[pos] = 3
        fe.append(pos)
        f ^= lsb
    return _per_cell(state, w, fs, fe, ds, de)


def _bitset(chunk, w, rows, s, e, max_expansions):
    """Bidirectional BFS with int bitset frontiers.

    Bit p (value 1 << p) is the cell at chunk offset p.  The ASCII
    bit string built from the chunk is MSB-first, hence reversed
    before int(..., 2).  Padding bits are 0 in avail, so steps that
    would wrap a row land on padding and are masked out by avail;
    steps off the top/bottom fall off the int or land beyond the
    open bits, likewise masked out.
    """
    bits = chunk.translate(_BITS_TABLE) + b"0"
    open_bits = int(bits[::-1], 2)
    fs = 1 << s
    fe = 1 << e
    avail = open_bits ^ fs ^ fe
    ds = 0
    de = 0
    expansions = 0
    if max_expansions <= 0:
        return _switch_to_per_cell(avail, w, rows, fs, fe, ds, de)
    while True:
        # Expand the S side one level.
        raw = (fs << 1) | (fs >> 1) | (fs << w) | (fs >> w)
        ds += 1
        expansions += 1
        if raw & fe:
            return ds + de
        new = raw & avail
        if not new:
            return -1
        avail ^= new
        fs = new
        if expansions >= max_expansions or (
            expansions % 64 == 0
            and min(fs.bit_count(), fe.bit_count()) < max(24, de // 2)
        ):
            return _switch_to_per_cell(avail, w, rows, fs, fe, ds, de)
        # Expand the E side one level.
        raw = (fe << 1) | (fe >> 1) | (fe << w) | (fe >> w)
        de += 1
        expansions += 1
        if raw & fs:
            return ds + de
        new = raw & avail
        if not new:
            return -1
        avail ^= new
        fe = new
        if expansions >= max_expansions or (
            expansions % 64 == 0
            and min(fs.bit_count(), fe.bit_count()) < max(24, ds // 2)
        ):
            return _switch_to_per_cell(avail, w, rows, fs, fe, ds, de)


def _per_cell_from_chunk(chunk, w, rows, s, e):
    state = bytearray(b"\x01" * ((rows + 2) * w))
    # Chunk layout already matches the padded grid (newline = padding
    # column); only the last row's padding byte is missing.
    state[w:w + rows * w] = chunk.translate(_STATE_TABLE) + b"\x01"
    state[s + w] = 2
    state[e + w] = 3
    return _per_cell(state, w, [s + w], [e + w], 0, 0)


def _solve_maze(chunk):
    if chunk.endswith(b"\n"):
        chunk = chunk[:-1]
    nl = chunk.find(b"\n")
    if nl < 0:
        cols = len(chunk)
        rows = 1
    else:
        cols = nl
        rows = (len(chunk) + 1) // (cols + 1)
    w = cols + 1
    s = chunk.find(b"S")
    e = chunk.find(b"E")
    sr, sc = divmod(s, w)
    er, ec = divmod(e, w)
    manhattan = abs(sr - er) + abs(sc - ec)
    if manhattan == 1:
        return 1
    walls = chunk.count(b"#")
    if walls == 0:
        return manhattan
    cells = rows * cols
    # Bitset levels cost O(cells / word) each and there are at least
    # `manhattan` of them; per-cell costs O(visited cells).  Bitset
    # wins for squarish, mostly-open mazes with a long way to go.
    if (
        cells >= 1024
        and max(rows, cols) <= 1100
        and manhattan >= 32
        and walls * 3 <= cells * 2
    ):
        return _bitset(chunk, w, rows, s, e, 2 * (rows + cols) + 512)
    return _per_cell_from_chunk(chunk, w, rows, s, e)


def solve(data):
    """Solve a whole input file's bytes, returning output bytes."""
    if not data:
        return b""
    answers = [b"%d" % _solve_maze(chunk)
               for chunk in data.split(b"\n\n") if chunk.strip(b"\n")]
    return b"\n".join(answers) + b"\n"


def main():
    names = [n for n in os.listdir("/input")
             if os.path.isfile("/input/" + n)]
    name = names[0]
    with open("/input/" + name, "rb") as fh:
        data = fh.read()
    out = solve(data)
    os.makedirs("/output", exist_ok=True)
    stem = name.rsplit(".", 1)[0] if "." in name else name
    with open("/output/" + stem + ".out", "wb") as fh:
        fh.write(out)


if __name__ == "__main__":
    main()
