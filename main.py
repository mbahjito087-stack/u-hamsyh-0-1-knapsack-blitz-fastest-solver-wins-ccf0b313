"""Exact 0/1 knapsack solver for the make.fun Knapsack Blitz bounty.

Reads a batch of cases from a file (by default the single ``*.in`` file
inside ``/input``) and writes one optimal total value per case to the
matching ``*.out`` file inside ``/output``.  Standard input is closed and
standard output is unread during grading, so everything goes through
those two files; explicit paths may also be given as arguments, which is
handy for local testing: ``python3.13 main.py in.txt out.txt``.

Every case is guaranteed to meet at least one of four bounds, so the
solver picks, case by case, the exact method that is cheapest for that
case's shape:

* all usable items fit  -> their total value, no search at all;
* small capacity         -> a dynamic program over capacities;
* small total value      -> a dynamic program over values (it stores the
                            lightest weight reaching each value);
* at most 30 items       -> meet in the middle;
* anything else          -> a Pareto-frontier sweep as a safety net.

Only the standard library is used, and nothing touches the network.
"""

import os
import sys
from bisect import bisect_right

# A weight no real packing can reach; used as "infinity" in the value DP.
_INF = 1 << 62


def _dp_over_capacity(items, cap):
    """Best value for every capacity up to ``cap``.

    ``dp[c]`` is the best value packable in exactly ``c`` or less, kept as
    a plain list of ints.  Each item updates the table backwards through
    a single list comprehension over the shifted tail, which keeps the
    inner work in C-level loops instead of a Python ``for`` over every
    cell.  Items of value zero are skipped by the caller already.
    """
    dp = [0] * (cap + 1)
    for w, v in items:
        # Candidate values for capacities w..cap come from dp[0..cap-w].
        dp[w:] = [a if a >= b + v else b + v
                  for a, b in zip(dp[w:], dp[:cap + 1 - w])]
    return dp[cap]


def _dp_over_value(items, cap):
    """Best value whose lightest packing still fits in ``cap``.

    ``dp[x]`` is the smallest weight of a packing worth exactly ``x``.
    The same slice-comprehension trick as the capacity DP updates the
    table, then the answer is the largest ``x`` with ``dp[x] <= cap``.
    """
    total = 0
    for _, v in items:
        total += v
    dp = [_INF] * (total + 1)
    dp[0] = 0
    for w, v in items:
        dp[v:] = [a if a <= b + w else b + w
                  for a, b in zip(dp[v:], dp[:total + 1 - v])]
    best = 0
    for x, weight in enumerate(dp):
        if weight <= cap:
            best = x
    return best

def _meet_in_the_middle(items, cap):
    """Exact optimum by splitting the items into two halves.

    Every subset of the second half is listed once, then pruned to the
    pairs no other pair beats (sorted by weight, values strictly
    rising).  Each subset of the first half then only needs one binary
    search for the best partner that still fits.  The split keeps the
    enumeration at 2**(n/2) per side, which is tiny for n <= 30.
    """
    half = len(items) // 2
    left, right = items[:half], items[half:]

    subs = [(0, 0)]
    for w, v in right:
        subs += [(sw + w, sv + v) for sw, sv in subs if sw + w <= cap]
    subs.sort()
    weights = []
    values = []
    best = -1
    for w, v in subs:
        if v > best:
            best = v
            weights.append(w)
            values.append(v)

    total = 0
    first = [(0, 0)]
    for w, v in left:
        first += [(sw + w, sv + v) for sw, sv in first if sw + w <= cap]
    for w, v in first:
        i = bisect_right(weights, cap - w) - 1
        if i >= 0:
            s = v + values[i]
            if s > total:
                total = s
    return total


def _pareto_frontier(items, cap):
    """Safety net: keep only packings no other packing beats.

    The frontier holds (weight, value) pairs with strictly rising
    values, so a new item is tried against each of them and dominated
    pairs are dropped.  It is exact, and only runs when none of the
    faster methods above applies, which the bounty rules say cannot
    happen for a graded case.
    """
    front = [(0, 0)]
    for w, v in items:
        grown = [(fw + w, fv + v) for fw, fv in front if fw + w <= cap]
        merged = sorted(front + grown)
        kept = []
        best = -1
        for fw, fv in merged:
            if fv > best:
                best = fv
                kept.append((fw, fv))
        front = kept
    return front[-1][1] if front else 0


def _solve_case(raw_items, cap):
    """Optimal total value for one case, picking the cheapest exact way."""
    usable = []
    total_weight = 0
    total_value = 0
    for w, v in raw_items:
        if w <= cap and v > 0:
            usable.append((w, v))
            total_weight += w
            total_value += v
    n = len(usable)
    if n == 0:
        return 0
    if total_weight <= cap:
        return total_value
    if n == 1:
        return usable[0][1]

    # Rough cell counts; the smallest estimate wins.  A method is only
    # offered when its table stays within the bounds the rules promise.
    cap_cost = n * (cap + 1) if cap <= 2_000_000 else None
    val_cost = n * (total_value + 1) + total_value \
        if total_value <= 2_000_000 else None
    mitm_cost = (1 << (n // 2)) * n if n <= 30 else None

    cheapest = None
    cheapest_cost = None
    for cost, method in ((cap_cost, 0), (val_cost, 1), (mitm_cost, 2)):
        if cost is not None and (cheapest_cost is None
                                 or cost < cheapest_cost):
            cheapest_cost = cost
            cheapest = method
    if cheapest == 0:
        return _dp_over_capacity(usable, cap)
    if cheapest == 1:
        return _dp_over_value(usable, cap)
    if cheapest == 2:
        return _meet_in_the_middle(usable, cap)
    return _pareto_frontier(usable, cap)


def _find_input(argv):
    """Locate the batch file: an argument, else the only file in /input."""
    if len(argv) > 1:
        return argv[1], (argv[2] if len(argv) > 2 else None)
    try:
        names = sorted(n for n in os.listdir("/input") if n.endswith(".in"))
    except OSError:
        names = []
    if names:
        return "/input/" + names[0], None
    return None, None


def main(argv):
    src, dst = _find_input(argv)
    if src is None:
        raw = sys.stdin.buffer.read()
    else:
        with open(src, "rb") as handle:
            raw = handle.read()
    if dst is None:
        if src is not None and src.startswith("/input/"):
            base = os.path.basename(src)
            dst = "/output/" + (base[:-3] + ".out" if base.endswith(".in")
                                 else base + ".out")
        else:
            dst = None

    nums = list(map(int, raw.split()))
    if not nums:
        answers = []
    else:
        pos = 0
        cases = nums[0]
        pos = 1
        answers = []
        for _ in range(cases):
            n = nums[pos]
            cap = nums[pos + 1]
            pos += 2
            items = []
            for _ in range(n):
                items.append((nums[pos], nums[pos + 1]))
                pos += 2
            answers.append(str(_solve_case(items, cap)))

    text = "\n".join(answers)
    if text:
        text += "\n"
    if dst is None:
        sys.stdout.write(text)
    else:
        folder = os.path.dirname(dst)
        if folder:
            os.makedirs(folder, exist_ok=True)
        with open(dst, "w", encoding="ascii") as handle:
            handle.write(text)


if __name__ == "__main__":
    main(sys.argv)
