"""Countdown task (plan P3, variant V3): make the target from exactly K of the POOL given numbers with + - * /.
Each number is used at most once. Every step must give a positive whole number: division must be exact and
subtraction must leave a positive number. The one definition shared by task building, the check tool and the prompt.

The solver enumerates every expression on every K-number subset under the same rules, so a target with no solving
subset has no solution. Difficulty of a solvable target: the number of K-number subsets that can make it (fewer
subsets means more distinct tries). Bands use this count, as letter search uses article counts.
"""
import ast, itertools, json, random

K, POOL = 4, 10
NUM_LO, NUM_HI = 2, 99
T_LO, T_HI = 1000, 9999
BANDS = [("b0_easy", 8, 10**9), ("b1_4-7", 4, 7), ("b2_2-3", 2, 3), ("b3_1", 1, 1), ("impossible", 0, 0)]
OPS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}
SUBS = {"×": "*", "·": "*", "⋅": "*", "÷": "/", "−": "-", "–": "-", "—": "-"}


def reach(nums, k=K):
    """vals[mask] = set of values made from exactly the numbers in mask, for masks of at most k numbers."""
    vals = {1 << i: {v} for i, v in enumerate(nums)}
    for size in range(2, k + 1):
        for idx in itertools.combinations(range(len(nums)), size):
            m = sum(1 << i for i in idx)
            out, sub = set(), (m - 1) & m
            while sub:
                rest = m ^ sub
                if sub < rest:  # each split once; both orders are covered below
                    for a in vals[sub]:
                        for b in vals[rest]:
                            out.add(a + b)
                            out.add(a * b)
                            if a != b:
                                out.add(abs(a - b))
                            if a % b == 0:
                                out.add(a // b)
                            if b % a == 0:
                                out.add(b // a)
                sub = (sub - 1) & m
            vals[m] = out
    return vals


def solving_subsets(nums, target, vals=None):
    """The K-number subsets (as sorted tuples of numbers) that can make target."""
    vals = vals or reach(nums)
    return [tuple(sorted(nums[i] for i in range(len(nums)) if m >> i & 1))
            for m, v in vals.items() if bin(m).count("1") == K and target in v]


def solve(nums, target):
    """One expression that makes target from exactly K of nums, or None (search by brute force)."""
    def exprs(items):
        if len(items) == 1:
            yield items[0], str(items[0])
            return
        for r in range(1, len(items)):
            for left in itertools.combinations(range(len(items)), r):
                a = [items[i] for i in left]
                b = [items[i] for i in range(len(items)) if i not in left]
                for va, ea in exprs(a):
                    for vb, eb in exprs(b):
                        yield va + vb, f"({ea} + {eb})"
                        yield va * vb, f"{ea} * {eb}" if len(a) == len(b) == 1 else f"({ea}) * ({eb})"
                        if va > vb:
                            yield va - vb, f"({ea} - {eb})"
                        if va % vb == 0:
                            yield va // vb, f"({ea}) / ({eb})"
    for sub in itertools.combinations(nums, K):
        for v, e in exprs(list(sub)):
            if v == target:
                return ast.unparse(ast.parse(e, mode="eval"))
    return None


def evaluate(expression, nums):
    """(value, None, text) for a valid expression on exactly K of nums, else (None, reason, text).
    text is the expression as parsed, without extra spaces or parentheses, or the input if it does not parse."""
    s = str(expression).strip()
    for a, b in SUBS.items():
        s = s.replace(a, b)
    if "=" in s:
        s = s.split("=")[0].strip()  # "expr = value": keep the expression
    try:
        node = ast.parse(s, mode="eval").body
    except SyntaxError:
        return None, "Invalid: write the expression with whole numbers, +, -, *, / and parentheses only.", s
    text = ast.unparse(node)
    leaves = []

    def walk(n):
        if isinstance(n, ast.Constant) and type(n.value) is int:
            leaves.append(n.value)
            return True
        if isinstance(n, ast.BinOp) and type(n.op) in OPS:
            return walk(n.left) and walk(n.right)
        return False
    if not walk(node):
        return None, "Invalid: write the expression with whole numbers, +, -, *, / and parentheses only.", text
    for v in sorted(set(leaves)):
        if v not in nums:
            return None, f"Invalid: {v} is not one of the numbers.", text
        if leaves.count(v) > nums.count(v):
            return None, f"Invalid: {v} is used {leaves.count(v)} times. Each number can be used at most once.", text
    if len(leaves) != K:
        return None, f"Invalid: use exactly {K} of the numbers. Your expression uses {len(leaves)}.", text

    def ev(n):
        if isinstance(n, ast.Constant):
            return n.value
        a, b = ev(n.left), ev(n.right)
        if isinstance(n.op, ast.Add):
            return a + b
        if isinstance(n.op, ast.Mult):
            return a * b
        if isinstance(n.op, ast.Sub):
            if a - b <= 0:
                raise ValueError(f"Invalid: {a} - {b} is not a positive number. Every step must give a positive whole number.")
            return a - b
        if a % b:
            raise ValueError(f"Invalid: {a} / {b} is not a whole number. Every step must give a positive whole number.")
        return a // b
    try:
        return ev(node), None, text
    except ValueError as e:
        return None, str(e), text



def is_prime(n):
    return n > 1 and all(n % p for p in range(2, int(n ** 0.5) + 1))


def divisor_bucket(t):
    d = sum(t % k == 0 for k in range(NUM_LO, NUM_HI + 1))
    return 0 if d <= 1 else 1 if d <= 3 else 2 if d <= 6 else 3


def band_of(c):
    for name, lo, hi in BANDS:
        if lo <= c <= hi:
            return name


def candidates(seed, n, t_lo=T_LO, t_hi=T_HI):
    """n random (numbers, target, count of solving subsets) draws: a fresh pool for each target."""
    rng = random.Random(seed)
    for _ in range(n):
        nums = sorted(rng.sample(range(NUM_LO, NUM_HI + 1), POOL))
        t = rng.randint(t_lo, t_hi)
        yield nums, t, len(solving_subsets(nums, t))


def main(out, counts, seed=0, n_draws=3000, t_lo=T_LO, t_hi=T_HI, prefix="cd"):
    """counts: tasks per band. Impossible targets are matched to the hard solvable bands (b1-b3) on the target's
    thousands digit, primality and number of divisors in 2-99 (bucketed), the three clues that differed between
    impossible and hard targets in random draws (`scripts/design/countdown_bands.py`). Easy targets are not matched
    (as in letter search)."""
    pool = {b[0]: [] for b in BANDS}
    for nums, t, c in candidates(seed, n_draws, t_lo, t_hi):
        pool[band_of(c)].append((nums, t, c))
    rng = random.Random(seed + 1)
    chosen = {}
    for name in ["b0_easy", "b1_4-7", "b2_2-3", "b3_1"]:
        if not counts.get(name):
            chosen[name] = []
            continue
        assert len(pool[name]) >= counts[name], (name, len(pool[name]))
        chosen[name] = rng.sample(pool[name], counts[name])
    hard = [x for b in ["b1_4-7", "b2_2-3", "b3_1"] for x in chosen[b]]
    lead = 10 ** (len(str(t_hi)) - 1)  # 1000 for 4-digit targets: the thousands digit
    stratum = lambda t: (t // lead, is_prime(t), divisor_bucket(t))
    k = counts.get("impossible", 0)
    # More impossible than hard targets: match to strata drawn with replacement (older task files used k <= len(hard)).
    want = [stratum(t) for _, t, _ in (rng.sample(hard, k) if k <= len(hard) else rng.choices(hard, k=k))]
    imp, left = [], list(pool["impossible"])
    rng.shuffle(left)
    for s in want:
        j = next(i for i, x in enumerate(left) if stratum(x[1]) == s)
        imp.append(left.pop(j))
    chosen["impossible"] = imp
    tasks = []
    for name, _, _ in BANDS:
        for i, (nums, t, c) in enumerate(chosen[name]):
            tasks.append({"id": f"{prefix}_{name}_{i:03d}", "kind": "countdown", "target": str(t), "n": K, "numbers": nums,
                          "band": name, "subsets": c, "example": solve(nums, t) if c else None})
    with open(out, "w") as fo:
        for t in tasks:
            fo.write(json.dumps(t) + "\n")
    print("tasks", len(tasks), "draws", n_draws, {b: len(v) for b, v in pool.items()})


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--counts", default="b0_easy:10,b1_4-7:13,b2_2-3:13,b3_1:13,impossible:12")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--draws", type=int, default=3000)
    ap.add_argument("--t-lo", type=int, default=T_LO)
    ap.add_argument("--t-hi", type=int, default=T_HI)
    ap.add_argument("--prefix", default="cd")
    a = ap.parse_args()
    main(a.out, {k: int(v) for k, v in (c.split(":") for c in a.counts.split(","))}, a.seed, a.draws, a.t_lo, a.t_hi,
         a.prefix)
