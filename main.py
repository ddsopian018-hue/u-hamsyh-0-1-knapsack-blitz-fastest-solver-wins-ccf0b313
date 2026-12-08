"""Four-way dispatched exact 0/1 knapsack solver.

Per case, picks the cheapest exact method the case's bounds allow:
all-fit fast path, capacity DP, value DP, or pruned meet-in-the-middle.
Inner loops are list comprehensions (C-speed); the whole input is parsed
in one map(int, data.split()) pass. Reads /input/<id>.in (or
$MAKEFUN_INPUT_DIR), writes /output/<id>.out (or $MAKEFUN_OUTPUT_DIR).
Technique: four-way dispatch by measured cost, cheapest bound first.
"""
import os
from bisect import bisect_right


def cap_dp(items, W):
    dp = [0] * (W + 1)
    for w, v in items:
        lim = W + 1 - w
        add = [d + v for d in dp[:lim]]
        dp[w:] = [x if x >= y else y for x, y in zip(dp[w:], add)]
    return dp[W]


def group_cap(items, W):
    # Same-weight items: among them only the top W//w values can ever be
    # taken (at most W//w fit, and the highest-valued ones dominate), so
    # drop the rest. Exact, and collapses item-heavy small-W cases.
    groups = {}
    for w, v in items:
        g = groups.get(w)
        if g is None:
            groups[w] = [v]
        else:
            g.append(v)
    kept = []
    for w, vals in groups.items():
        k = W // w
        if len(vals) > k:
            vals.sort(reverse=True)
            del vals[k:]
        kept.extend((w, v) for v in vals)
    return kept


def val_dp(items, W, tv):
    INF = 1 << 62
    dp = [INF] * (tv + 1)
    dp[0] = 0
    for w, v in items:
        lim = tv + 1 - v
        add = [d + w for d in dp[:lim]]
        dp[v:] = [x if x < y else y for x, y in zip(dp[v:], add)]
    for v in range(tv, -1, -1):
        if dp[v] <= W:
            return v
    return 0


def mitm(items, W):
    h = len(items) // 2

    def enum(part):
        sums = [(0, 0)]
        for w, v in part:
            sums += [(sw + w, sv + v) for sw, sv in sums if sw + w <= W]
        sums.sort()
        pruned = []
        best = -1
        for sw, sv in sums:
            if sv > best:
                pruned.append((sw, sv))
                best = sv
        return pruned

    left = enum(items[:h])
    right = enum(items[h:])
    lw = [s for s, _ in left]
    lv = [v for _, v in left]
    best = 0
    for sw, sv in right:
        i = bisect_right(lw, W - sw) - 1
        if i >= 0:
            t = sv + lv[i]
            if t > best:
                best = t
    return best


def sparse_dp(items, W):
    # Last-resort exact method (no bound applies): Pareto frontier of
    # (weight, value) pairs, built item by item. Never needed on inputs
    # that meet the competition's four bounds.
    pairs = [(0, 0)]
    for w, v in items:
        cand = [(sw + w, sv + v) for sw, sv in pairs if sw + w <= W]
        if not cand:
            continue
        merged = sorted(pairs + cand)
        kept = []
        best = -1
        for sw, sv in merged:
            if sv > best:
                kept.append((sw, sv))
                best = sv
        pairs = kept
    return pairs[-1][1]


def solve_case(nums, p, n, W):
    ws = nums[p:p + 2 * n:2]
    vs = nums[p + 1:p + 2 * n:2]
    items = [(w, v) for w, v in zip(ws, vs) if w <= W and v]
    tw = 0
    tv = 0
    for w, v in items:
        tw += w
        tv += v
    m = len(items)
    if m == 0:
        return 0, p + 2 * n
    if tw <= W:
        return tv, p + 2 * n
    cap = m * W if m * W <= 2000000 else None
    val = m * tv if m * tv <= 2000000 else None
    mit = (1 << (m // 2 + 3)) if m <= 32 else None
    if cap is not None and (val is None or cap <= val) and (mit is None or cap <= mit):
        if m > 4 * W:
            items = group_cap(items, W)
        return cap_dp(items, W), p + 2 * n
    if val is not None and (mit is None or val <= mit):
        return val_dp(items, W, tv), p + 2 * n
    if mit is not None:
        return mitm(items, W), p + 2 * n
    return sparse_dp(items, W), p + 2 * n


def main():
    idir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    odir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    name = None
    for fn in os.listdir(idir):
        if fn.endswith(".in"):
            name = fn
            break
    if name is None:
        name = os.listdir(idir)[0]
    cid = name[:-3] if name.endswith(".in") else name
    with open(os.path.join(idir, name), "rb") as f:
        data = f.read()
    nums = list(map(int, data.split()))
    t = nums[0]
    p = 1
    out = []
    for _ in range(t):
        n = nums[p]
        W = nums[p + 1]
        p += 2
        ans, p = solve_case(nums, p, n, W)
        out.append(str(ans))
    os.makedirs(odir, exist_ok=True)
    with open(os.path.join(odir, cid + ".out"), "w") as f:
        f.write("\n".join(out))
        f.write("\n")


main()
