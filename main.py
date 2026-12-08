import os
from bisect import bisect_right

# Method choice and determinism.
#
# Every case is promised at least one of four bounds: a small capacity
# product, a small value product, at most 30 usable items, or every usable
# item fitting at once. This solver picks, per case, the cheapest exact
# method for a bound the case actually meets, and never a heuristic: the
# capacity DP, the value DP and meet-in-the-middle are all exact, and the
# all-fit shortcut is exact because taking every usable item is feasible
# and nothing outside the usable set can be taken. Nothing here reads the
# clock or any randomness, and the only environment reads are the
# input/output directory variables resolved by _resolve_dirs below; every
# loop runs in a fixed
# order fixed by the input, so two runs over the same file write identical
# bytes. Items of value zero are dropped before solving: they add weight
# and no value, so no optimal answer ever needs one. Items heavier than
# the capacity are likewise unusable and are dropped while parsing.
#
# The two DP loops only scan up to the running total weight (or value) of
# the items processed so far, and process items lightest (or cheapest in
# value) first, so the scanned range stays short while the running total
# is still below the cap. Sorting is by the input numbers only, so the
# result does not depend on the original item order either.


# Directory resolution for the file-in/file-out mounts.
#
# The server's container mounts the single input file at /input and
# expects the answer at /output, but the kit's grade-local process
# driver does not create those root directories: it passes the real
# host directories through MAKEFUN_INPUT_DIR and MAKEFUN_OUTPUT_DIR.
# Resolve the directories from those variables, falling back to the
# container paths /input and /output when they are unset or empty, so
# the same program works under both drivers. The variables only name
# directories; they change nothing about the solving, which stays
# deterministic for a given input file and environment.
def _resolve_dirs():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    return input_dir, output_dir


def cap_dp(items, cap):
    # dp[c] is the best value achievable with total weight exactly at most
    # c using the items processed so far. Scanning c downwards keeps each
    # item usable at most once. The running total bounds the scan: no
    # subset of the items seen so far can weigh more than their sum.
    dp = [0] * (cap + 1)
    total = 0
    filled = 0
    for wt, val in sorted(items):
        total += wt
        hi = cap if total > cap else total
        # Fill the newly reachable range first: every subset of the items
        # seen so far weighs at most the previous total, so above the old
        # bound the best value so far is the old bound's value. Without
        # this fill, later scans would read stale zeros above the old
        # bound and undercount. The filled ranges never overlap, so the
        # fill costs at most cap steps over the whole case.
        prev_best = dp[filled]
        for c in range(filled + 1, hi + 1):
            dp[c] = prev_best
        filled = hi
        for c in range(hi, wt - 1, -1):
            nv = dp[c - wt] + val
            if nv > dp[c]:
                dp[c] = nv
    return dp[cap]


def val_dp(items, cap, total_val):
    # dp[s] is the least weight achieving total value exactly s with the
    # items processed so far. The sentinel is larger than any reachable
    # total weight, so adding a weight to it can never beat a real entry
    # or pass the final feasibility test. The running total value bounds
    # the scan, and items are processed cheapest-value first.
    inf = 1 << 62
    dp = [inf] * (total_val + 1)
    dp[0] = 0
    total = 0
    for wt, val in sorted(items, key=lambda p: p[1]):
        total += val
        hi = total_val if total > total_val else total
        for s in range(hi, val - 1, -1):
            nw = dp[s - val] + wt
            if nw < dp[s]:
                dp[s] = nw
    for s in range(total_val, -1, -1):
        if dp[s] <= cap:
            return s
    return 0


def _subsets(part, cap):
    pairs = [(0, 0)]
    for wt, val in part:
        pairs += [(w + wt, v + val) for w, v in pairs if w + wt <= cap]
    return pairs


def mitm(items, cap):
    half = len(items) // 2
    right = _subsets(items[half:], cap)
    right.sort()
    rw = []
    rv = []
    best = -1
    for w, v in right:
        if v > best:
            best = v
            rw.append(w)
            rv.append(v)
    ans = 0
    for w, v in _subsets(items[:half], cap):
        i = bisect_right(rw, cap - w) - 1
        if i >= 0:
            tot = v + rv[i]
            if tot > ans:
                ans = tot
    return ans


def solve_case(items, cap, total_w, total_v):
    # Cost estimates are plain upper bounds on loop iterations, so the
    # cheapest applicable method wins; ties favour the capacity DP. The
    # final fallbacks are unreachable when every case meets a promised
    # bound, and are kept only so an unexpected case still gets an exact
    # answer instead of a guess.
    n = len(items)
    if n == 0:
        return 0
    if total_w <= cap:
        return total_v
    cap_cost = n * (cap + 1)
    val_cost = n * (total_v + 1)
    if n <= 34:
        mitm_cost = (1 << (n // 2)) * 4 + (1 << (n - n // 2)) * 4
    else:
        mitm_cost = 1 << 62
    if cap_cost <= 2000000 and cap_cost <= val_cost and cap_cost <= mitm_cost:
        return cap_dp(items, cap)
    if val_cost <= 2000000 and val_cost <= mitm_cost:
        return val_dp(items, cap, total_v)
    if n <= 34:
        return mitm(items, cap)
    if cap_cost <= 2000000:
        return cap_dp(items, cap)
    if val_cost <= 2000000:
        return val_dp(items, cap, total_v)
    if n <= 40:
        return mitm(items, cap)
    return mitm(items, cap)


def main():
    input_dir, output_dir = _resolve_dirs()
    names = os.listdir(input_dir)
    in_path = os.path.join(input_dir, names[0])
    stem = names[0][:-3] if names[0].endswith(".in") else names[0]
    with open(in_path, "rb") as fh:
        data = fh.read()
    it = iter(map(int, data.split()))
    nxt = it.__next__
    t = nxt()
    answers = []
    for _ in range(t):
        n_in = nxt()
        cap = nxt()
        items = []
        total_w = 0
        total_v = 0
        for _ in range(n_in):
            wt = nxt()
            val = nxt()
            if wt <= cap and val:
                items.append((wt, val))
                total_w += wt
                total_v += val
        answers.append(str(solve_case(items, cap, total_w, total_v)))
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, stem + ".out"), "w") as fh:
        fh.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()
