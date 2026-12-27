import os
import sys

sys.setrecursionlimit(10000)


def solve_one(U, raw_sets):
    """Exact minimum set cover for one instance; -1 when impossible.

    Bitmask branch and bound: dominated-set removal, greedy upper bounds,
    packing + fractional-packing (dual) lower bounds, then an
    iterative-deepening decision search branching on the uncovered
    element covered by the fewest sets.
    """
    full = (1 << U) - 1
    sets = list({s & full for s in raw_sets if s & full})
    union = 0
    for s in sets:
        union |= s
    if union != full:
        return -1
    if full in sets:
        return 1

    # A set contained in another set is never needed in a minimum cover.
    sets.sort(key=int.bit_count, reverse=True)
    kept = []
    for s in sets:
        if not any(s | t == t for t in kept):
            kept.append(s)
    sets = kept
    max_size = sets[0].bit_count()

    # Element dominance: if every set covering b also covers a, covering
    # b automatically covers a, so a can be dropped from the universe.
    # Equal coverage patterns keep one representative. This collapses
    # planted/block instances dramatically.
    cover_mask = [0] * U
    for i, s in enumerate(sets):
        m = s
        while m:
            b = m & -m
            cover_mask[b.bit_length() - 1] |= 1 << i
            m ^= b
    keep_elem = []
    for a in range(U):
        dominated = False
        for b in range(U):
            if a == b:
                continue
            # b harder than a: every set covering b also covers a.
            if cover_mask[b] | cover_mask[a] == cover_mask[a] and (
                cover_mask[a] != cover_mask[b] or b < a
            ):
                dominated = True
                break
        if not dominated:
            keep_elem.append(a)
    if len(keep_elem) < U:
        pos = {e: i for i, e in enumerate(keep_elem)}
        remapped = []
        for s in sets:
            t = 0
            m = s
            while m:
                b = m & -m
                e = b.bit_length() - 1
                m ^= b
                if e in pos:
                    t |= 1 << pos[e]
            if t:
                remapped.append(t)
        U = len(keep_elem)
        full = (1 << U) - 1
        if full in remapped:
            return 1
        remapped = list(set(remapped))
        remapped.sort(key=int.bit_count, reverse=True)
        kept = []
        for s in remapped:
            if not any(s | t == t for t in kept):
                kept.append(s)
        sets = kept
        max_size = sets[0].bit_count()

    elem_sets = [[] for _ in range(U)]
    conflict = [0] * U  # elements sharing some set with e, including e
    for i, s in enumerate(sets):
        m = s
        while m:
            b = m & -m
            e = b.bit_length() - 1
            m ^= b
            elem_sets[e].append(i)
            conflict[e] |= s

    # Rarest elements first: best order for both lower bounds below.
    order = sorted(range(U), key=lambda e: len(elem_sets[e]))

    def greedy(weight):
        rem = full
        cnt = 0
        while rem:
            best_val = -1.0
            best_set = 0
            for s in sets:
                gain = s & rem
                if not gain:
                    continue
                if weight is None:
                    val = gain.bit_count()
                else:
                    val = 0.0
                    m = gain
                    while m:
                        b = m & -m
                        val += weight[b.bit_length() - 1]
                        m ^= b
                if val > best_val:
                    best_val = val
                    best_set = s
            rem &= ~best_set
            cnt += 1
        return cnt

    ub = greedy(None)
    inv = [1.0 / len(elem_sets[e]) for e in range(U)]
    ub = min(ub, greedy(inv))
    ub = min(ub, greedy([x * x for x in inv]))

    pack_cache = {}
    dual_cache = {}

    def packing_bound(rem):
        hit = pack_cache.get(rem)
        if hit is not None:
            return hit
        # Elements no two of which share a set each need their own set.
        blocked = 0
        cnt = 0
        for e in order:
            bit = 1 << e
            if rem & bit and not blocked & bit:
                cnt += 1
                blocked |= conflict[e]
        pack_cache[rem] = cnt
        return cnt

    def dual_bound(rem):
        hit = dual_cache.get(rem)
        if hit is not None:
            return hit
        # Fractional packing: weights w_e >= 0 with sum_{e in s} w_e <= 1
        # for every set s; then sum of w_e lower-bounds any cover.
        load = [0.0] * len(sets)
        total = 0.0
        for e in order:
            if not rem >> e & 1:
                continue
            delta = 1.0
            for i in elem_sets[e]:
                slack = 1.0 - load[i]
                if slack < delta:
                    delta = slack
            if delta > 0.0:
                total += delta
                for i in elem_sets[e]:
                    load[i] += delta
        val = int(total + 0.999999999)
        dual_cache[rem] = val
        return val

    lb = max(packing_bound(full), dual_bound(full), -(-U // max_size))
    if lb >= ub:
        return ub

    failed = {}  # rem mask -> largest k already proven impossible

    def can(rem, k):
        while True:
            if not rem:
                return True
            if k <= 0:
                return False
            if k == 1:
                pc = rem.bit_count()
                for s in sets:  # largest first
                    if s.bit_count() < pc:
                        break
                    if s & rem == rem:
                        return True
                return False
            if failed.get(rem, -1) >= k:
                return False
            if rem.bit_count() > k * max_size or packing_bound(rem) > k:
                failed[rem] = k
                return False
            # Branch on a rare uncovered element (fewest covering sets);
            # order is rarest-first, so stop early on a near-forced one.
            best_opts = None
            for e in order:
                if rem >> e & 1:
                    opts = elem_sets[e]
                    if best_opts is None or len(opts) < len(best_opts):
                        best_opts = opts
                        if len(opts) <= 2:
                            break
            if len(best_opts) == 1:
                # Forced set: take it without branching.
                rem &= ~sets[best_opts[0]]
                k -= 1
                continue
            if dual_bound(rem) > k:
                failed[rem] = k
                return False
            # Children by descending gain; drop a child whose gain is a
            # subset of an earlier child's gain.
            children = sorted(
                ((sets[i] & rem).bit_count(), sets[i]) for i in best_opts
            )[::-1]
            gains = []
            for _, s in children:
                gain = s & rem
                if any(gain | h == h for h in gains):
                    continue
                gains.append(gain)
                if can(rem & ~s, k - 1):
                    return True
            failed[rem] = k
            return False

    for k in range(lb, ub):
        if can(full, k):
            return k
    return ub


def solve_text(raw):
    data = list(map(int, raw.split()))
    if not data:
        return ""
    it = iter(data)
    t = next(it)
    out = []
    for _ in range(t):
        U = next(it)
        M = next(it)
        sets = []
        for _ in range(M):
            k = next(it)
            mask = 0
            for _ in range(k):
                mask |= 1 << next(it)
            sets.append(mask)
        out.append(str(solve_one(U, sets)))
    return "\n".join(out) + "\n"


def main():
    # Grader harness: one <id>.in under the input dir, answer written to
    # <id>.out under the output dir. Brief/local runs use stdin/stdout.
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = [n for n in os.listdir(in_dir) if n.endswith(".in")]
    except OSError:
        names = []
    if names:
        name = sorted(names)[0]
        with open(os.path.join(in_dir, name), "rb") as f:
            text = solve_text(f.read())
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as f:
            f.write(text)
    else:
        sys.stdout.write(solve_text(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
