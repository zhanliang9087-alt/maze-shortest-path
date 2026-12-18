import os
from heapq import heappop, heappush

# Byte translation tables, applied with bytes.translate (C speed).
# _STATE: wall / newline -> 3 (blocked), open cells -> 0.
_STATE = bytes.maketrans(b"#\n.SE", b"\x03\x03\x00\x00\x00")
# _DIST: wall / newline -> 255, open cells -> 0 (unvisited; g+1 once seen).
_DIST = bytes.maketrans(b"#\n.SE", b"\xff\xff\x00\x00\x00")
# _BITS: wall / newline -> '0', open cells -> '1', for int(..., 2) masks.
_BITS = bytes.maketrans(b"#\n.SE", b"00111")


def _bidirectional(block, width, start, goal, budget=0):
    """Bidirectional BFS over the padded byte grid.

    `block` is one maze as bytes (rows joined by '\\n'); `width` is the
    column count.  A one-row wall padding above and below, plus the
    newline bytes themselves (translated to blocked), make every
    neighbour index safe with no bounds checks and no wrap-around.
    Each side expands one whole level at a time, always the smaller
    frontier; the first time a level touches the other side's visited
    set, the two radii plus one sum to the exact shortest length,
    because the visited sets are balls of those radii around S and E.
    """
    stride = width + 1
    cells = bytearray(b"\x03" * stride)
    cells += block.translate(_STATE)
    cells += b"\x03" * (stride + 1)
    origin = start + stride
    target = goal + stride
    cells[origin] = 1
    cells[target] = 2
    front_s = [origin]
    front_e = [target]
    radius_s = 0
    radius_e = 0
    expanded = 0
    while front_s and front_e:
        if budget:
            expanded += len(front_s) if len(front_s) <= len(front_e) else len(front_e)
            if expanded > budget:
                return None
        if len(front_s) <= len(front_e):
            nxt = []
            add = nxt.append
            for pos in front_s:
                nb = pos - 1
                mark = cells[nb]
                if mark == 0:
                    cells[nb] = 1
                    add(nb)
                elif mark == 2:
                    return radius_s + radius_e + 1
                nb = pos + 1
                mark = cells[nb]
                if mark == 0:
                    cells[nb] = 1
                    add(nb)
                elif mark == 2:
                    return radius_s + radius_e + 1
                nb = pos - stride
                mark = cells[nb]
                if mark == 0:
                    cells[nb] = 1
                    add(nb)
                elif mark == 2:
                    return radius_s + radius_e + 1
                nb = pos + stride
                mark = cells[nb]
                if mark == 0:
                    cells[nb] = 1
                    add(nb)
                elif mark == 2:
                    return radius_s + radius_e + 1
            front_s = nxt
            radius_s += 1
        else:
            nxt = []
            add = nxt.append
            for pos in front_e:
                nb = pos - 1
                mark = cells[nb]
                if mark == 0:
                    cells[nb] = 2
                    add(nb)
                elif mark == 1:
                    return radius_s + radius_e + 1
                nb = pos + 1
                mark = cells[nb]
                if mark == 0:
                    cells[nb] = 2
                    add(nb)
                elif mark == 1:
                    return radius_s + radius_e + 1
                nb = pos - stride
                mark = cells[nb]
                if mark == 0:
                    cells[nb] = 2
                    add(nb)
                elif mark == 1:
                    return radius_s + radius_e + 1
                nb = pos + stride
                mark = cells[nb]
                if mark == 0:
                    cells[nb] = 2
                    add(nb)
                elif mark == 1:
                    return radius_s + radius_e + 1
            front_e = nxt
            radius_e += 1
    return -1


def _monotone_reaches(block, stride, s_row, s_col, e_row, e_col):
    """True when a path using only moves toward E exists.

    Such a path has exactly the Manhattan length, so it is optimal.
    Dynamic programming over the S-E rectangle, one line at a time:
    each line's open cells become a bit mask (int of a '0'/'1' string),
    reachable cells are those open cells fed from the previous line,
    closed rightward through open runs.  The rightward closure uses
    binary lifting: `run` holds, for span k, the positions whose next
    k cells toward E are all open, so a jump of k never crosses a wall.
    Lines run along whichever axis is shorter.
    """
    if abs(e_row - s_row) <= abs(e_col - s_col):
        col_lo, col_hi = (s_col, e_col) if s_col <= e_col else (e_col, s_col)
        step = 1 if e_row >= s_row else -1
        lines = []
        row = s_row
        while True:
            seg = block[row * stride + col_lo:row * stride + col_hi + 1]
            lines.append(seg[::-1] if s_col > e_col else seg)
            if row == e_row:
                break
            row += step
        span = col_hi - col_lo + 1
    else:
        row_lo, row_hi = (s_row, e_row) if s_row <= e_row else (e_row, s_row)
        step = 1 if e_col >= s_col else -1
        lines = []
        col = s_col
        while True:
            seg = block[row_lo * stride + col:(row_hi + 1) * stride + col:stride]
            lines.append(seg[::-1] if s_row > e_row else seg)
            if col == e_col:
                break
            col += step
        span = row_hi - row_lo + 1
    reached = 0
    for index, seg in enumerate(lines):
        open_bits = int(seg.translate(_BITS), 2)
        feed = (1 << (span - 1)) if index == 0 else reached
        reach = open_bits & feed
        if reach:
            run = open_bits & (open_bits >> 1)
            jump = 1
            while jump < span:
                reach |= run & (reach >> jump)
                run &= run >> jump
                jump <<= 1
        reached = reach
        if not reached:
            return False
    return bool(reached & 1)


def _astar(block, width, start, goal, s_row, s_col, e_row, e_col, budget):
    """A* with Manhattan heuristic; None when the expansion budget runs out.

    Heap keys pack (f, h, index) into one int, so ties on f prefer the
    smaller h (deeper, nearer E) and heap operations compare plain ints.
    Bounds from the rules (at most 400,000 cells, sides at most 2,000)
    keep index under 2**19 and h under 2**12 in the padded grid.
    Distances live in a list: 255 wall, 0 unseen, otherwise g + 1.
    """
    stride = width + 1
    dist = [255] * stride + list(block.translate(_DIST)) + [255] * (stride + 1)
    if len(dist) >= 524288:
        return None
    origin = start + stride
    target = goal + stride
    first_h = abs(s_row - e_row) + abs(s_col - e_col)
    dist[origin] = 1
    heap = [(first_h << 31) | (first_h << 19) | origin]
    expanded = 0
    while heap:
        key = heappop(heap)
        pos = key & 524287
        heur = (key >> 19) & 4095
        cost = (key >> 31) - heur
        if dist[pos] - 1 != cost:
            continue
        if pos == target:
            return cost
        expanded += 1
        if expanded > budget:
            return None
        row, col = divmod(pos, stride)
        row -= 1
        nxt_cost = cost + 1
        nb = pos - 1
        seen = dist[nb]
        if seen == 0 or (seen != 255 and nxt_cost < seen - 1):
            dist[nb] = nxt_cost + 1
            nh = heur - 1 if col > e_col else heur + 1
            heappush(heap, ((nxt_cost + nh) << 31) | (nh << 19) | nb)
        nb = pos + 1
        seen = dist[nb]
        if seen == 0 or (seen != 255 and nxt_cost < seen - 1):
            dist[nb] = nxt_cost + 1
            nh = heur - 1 if col < e_col else heur + 1
            heappush(heap, ((nxt_cost + nh) << 31) | (nh << 19) | nb)
        nb = pos - stride
        seen = dist[nb]
        if seen == 0 or (seen != 255 and nxt_cost < seen - 1):
            dist[nb] = nxt_cost + 1
            nh = heur - 1 if row > e_row else heur + 1
            heappush(heap, ((nxt_cost + nh) << 31) | (nh << 19) | nb)
        nb = pos + stride
        seen = dist[nb]
        if seen == 0 or (seen != 255 and nxt_cost < seen - 1):
            dist[nb] = nxt_cost + 1
            nh = heur - 1 if row < e_row else heur + 1
            heappush(heap, ((nxt_cost + nh) << 31) | (nh << 19) | nb)
    return -1


def solve_maze(block):
    """Shortest S->E move count for one maze block, or -1."""
    cut = block.find(b"\n")
    width = cut if cut >= 0 else len(block)
    stride = width + 1
    start = block.find(b"S")
    goal = block.find(b"E")
    s_row, s_col = divmod(start, stride)
    e_row, e_col = divmod(goal, stride)
    manhattan = abs(s_row - e_row) + abs(s_col - e_col)
    if manhattan == 1:
        return 1
    height = (len(block) + 1) // stride
    if height == 1 or width == 1:
        lo, hi = (start, goal) if start < goal else (goal, start)
        return manhattan if b"#" not in block[lo:hi] else -1
    walls = block.count(b"#")
    if walls == 0:
        return manhattan
    area = height * width
    # Low wall density: a monotone path often exists (answer is then
    # the Manhattan length), and failing that A* explores only a band
    # around an optimal route.  Dense mazes (perfect mazes, corridors,
    # near-percolation random walls) go straight to bidirectional BFS,
    # whose cost tracks the smaller visited region.  The A* budget
    # caps the waste when its band turns out wide (rooms, no path):
    # past it, bidirectional BFS is the cheaper proof.
    if area >= 4000 and walls * 100 <= 32 * area:
        if _monotone_reaches(block, stride, s_row, s_col, e_row, e_col):
            return manhattan
        if walls * 100 <= 30 * area and min(height, width) > 100:
            # Probe first: a small region around S or E (sealed exit,
            # wall line) settles the maze in a few thousand expansions,
            # where A* from S alone would scan the whole open area.
            answer = _bidirectional(block, width, start, goal, 6000)
            if answer is not None:
                return answer
            answer = _astar(block, width, start, goal,
                            s_row, s_col, e_row, e_col, 6000)
            if answer is not None:
                return answer
    return _bidirectional(block, width, start, goal)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), "rb") as fh:
            payload = fh.read()
        blocks = payload.rstrip(b"\n").split(b"\n\n") if payload.strip() else []
        answers = [str(solve_maze(block)) for block in blocks]
        out_name = name[:-3] + ".out"
        with open(os.path.join(out_dir, out_name), "w") as fh:
            fh.write("\n".join(answers))
            if answers:
                fh.write("\n")


if __name__ == "__main__":
    main()
