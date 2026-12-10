
"""ЛР2, вариант V=6: план закупки расходных материалов на месяц (целочисленный вектор)."""
import argparse, csv, json, random, statistics, time, os

N_ITEMS = 32
DATA_SEED = 2026

def gen_data(seed=DATA_SEED):
    r = random.Random(seed)
    items = []
    for i in range(N_ITEMS):
        price = round(r.uniform(20, 400), 2)
        mn = r.randint(5, 40)
        stock = r.randint(0, mn + 10)
        target = mn + r.randint(10, 60)
        maxq = target + r.randint(5, 30)
        w = round(r.uniform(1, 10), 2)
        h = round(price * 0.05, 2)
        items.append(dict(id=i, name=f"Материал-{i+1:02d}", price=price, min_stock=mn,
                          stock=stock, target=target, max_order=maxq, weight=w, hold=h))
    need = sum(max(0, it["min_stock"] - it["stock"]) * it["price"] for it in items)
    full = sum(max(0, it["target"] - it["stock"]) * it["price"] for it in items)
    budget = round(need + 0.45 * (full - need), 2)
    return items, budget

ITEMS, BUDGET = gen_data()
LOW = [max(0, it["min_stock"] - it["stock"]) for it in ITEMS]
HIGH = [it["max_order"] for it in ITEMS]

class Counter:
    def __init__(self, limit): self.n = 0; self.limit = limit

def cost(x): return sum(it["price"] * q for it, q in zip(ITEMS, x))

def benefit(x):
    b = 0.0
    for it, q in zip(ITEMS, x):
        lvl = it["stock"] + q
        b += it["weight"] * min(lvl, it["target"]) - it["hold"] * max(0, lvl - it["target"])
    return b

def violations(x):
    c = max(0.0, cost(x) - BUDGET)
    s = sum(max(0, it["min_stock"] - it["stock"] - q) for it, q in zip(ITEMS, x))
    return c, s

def feasible(x):
    c, s = violations(x); return c <= 1e-9 and s == 0

def repair(x, rnd):
    x = [min(max(q, l), h) for q, l, h in zip(x, LOW, HIGH)]
    over = cost(x) - BUDGET
    if over > 0:
        ratio = sorted((it["weight"] / it["price"], i) for i, it in enumerate(ITEMS))
        for _, i in ratio:
            if over <= 0: break
            can = x[i] - LOW[i]
            if can <= 0: continue
            k = min(can, int(over // ITEMS[i]["price"]) + 1)
            x[i] -= k; over -= k * ITEMS[i]["price"]
    return x

def random_ind(rnd):
    return [rnd.randint(l, h) for l, h in zip(LOW, HIGH)]

def feasible_random(rnd):
    x = list(LOW)
    free = BUDGET - cost(x)
    idx = list(range(N_ITEMS)); rnd.shuffle(idx)
    for i in idx:
        mx = min(HIGH[i] - x[i], int(free // ITEMS[i]["price"]))
        if mx > 0:
            k = rnd.randint(0, mx); x[i] += k; free -= k * ITEMS[i]["price"]
    return x

def greedy():
    x = list(LOW); free = BUDGET - cost(x)
    order = sorted(range(N_ITEMS), key=lambda i: -ITEMS[i]["weight"] / ITEMS[i]["price"])
    for i in order:
        want = max(0, ITEMS[i]["target"] - ITEMS[i]["stock"] - x[i])
        k = min(want, HIGH[i] - x[i], int(free // ITEMS[i]["price"]))
        if k > 0: x[i] += k; free -= k * ITEMS[i]["price"]
    return x

def make_fitness(mode, penalty_k, cnt):
    def fit(x):
        cnt.n += 1
        if mode == "repair":
            return benefit(x)
        c, s = violations(x)
        return benefit(x) - penalty_k * (c / 10.0 + s)
    return fit

def uniform_x(a, b, rnd): return [p if rnd.random() < .5 else q for p, q in zip(a, b)]
def onepoint_x(a, b, rnd):
    k = rnd.randint(1, N_ITEMS - 1); return a[:k] + b[k:]

def mutate(x, pm, rnd, sigma=0.15):
    y = list(x)
    for i in range(N_ITEMS):
        if rnd.random() < pm:
            span = HIGH[i] - LOW[i]
            if rnd.random() < .2: y[i] = rnd.randint(LOW[i], HIGH[i])
            else: y[i] += int(round(rnd.gauss(0, max(1, sigma * span))))
            y[i] = min(max(y[i], LOW[i]), HIGH[i])
    return y

def tournament(pop, fits, rnd, k=3):
    b = max(rnd.sample(range(len(pop)), k), key=lambda i: fits[i]); return pop[b]

def run_ga(seed, mode, xover, budget=10000, pop_size=60, pc=0.9, pm=None, penalty_k=1.0, elite=2):
    rnd = random.Random(seed); cnt = Counter(budget); fit = make_fitness(mode, penalty_k, cnt)
    pm = pm or 1.5 / N_ITEMS
    cx = {"uniform": uniform_x, "onepoint": onepoint_x}[xover]
    pop = [random_ind(rnd) for _ in range(pop_size)]
    if mode == "repair": pop = [repair(p, rnd) for p in pop]
    fits = [fit(p) for p in pop]
    best, bestf, hist = None, -1e18, []
    def upd():
        nonlocal best, bestf
        for p in pop:
            if feasible(p):
                v = benefit(p)
                if v > bestf: best, bestf = list(p), v
    upd(); hist.append(bestf)
    while cnt.n + pop_size <= budget:
        order = sorted(range(len(pop)), key=lambda i: -fits[i])
        new = [list(pop[i]) for i in order[:elite]]
        while len(new) < pop_size:
            a, b = tournament(pop, fits, rnd), tournament(pop, fits, rnd)
            c = cx(a, b, rnd) if rnd.random() < pc else list(a)
            c = mutate(c, pm, rnd)
            if mode == "repair": c = repair(c, rnd)
            new.append(c)
        pop = new; fits = [fit(p) for p in pop]; upd(); hist.append(bestf)
    n_feas = sum(feasible(p) for p in pop) / len(pop)
    return dict(best=best, value=bestf, hist=hist, evals=cnt.n, feas_share=n_feas)

def run_random_feasible(seed, budget=10000):
    rnd = random.Random(seed); best, bv = None, -1e18; hist = []
    for k in range(budget):
        x = feasible_random(rnd); v = benefit(x)
        if v > bv: best, bv = x, v
        if (k + 1) % 60 == 0: hist.append(bv)
    return dict(best=best, value=bv, hist=hist, evals=budget, feas_share=1.0)

CONFIGS = {
    "A_penalty_uniform": lambda s, b: run_ga(s, "penalty", "uniform", b),
    "B_repair_uniform": lambda s, b: run_ga(s, "repair", "uniform", b),
    "C_repair_onepoint": lambda s, b: run_ga(s, "repair", "onepoint", b),
    "D_penalty_k0.2": lambda s, b: run_ga(s, "penalty", "uniform", b, penalty_k=0.2),
    "E_random_feasible": lambda s, b: run_random_feasible(s, b),
}

def stats(v):
    return dict(best=max(v), mean=statistics.mean(v), median=statistics.median(v),
                std=statistics.pstdev(v), worst=min(v))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--budget", type=int, default=10000)
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--out", default="results")
    ap.add_argument("--configs", default=",".join(CONFIGS))
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    for name in a.configs.split(","):
        rows, hists, bests = [], [], []
        for r in range(a.runs):
            seed = a.seed0 + r; t = time.time()
            res = CONFIGS[name](seed, a.budget)
            if res["best"] is None:
                res["value"] = float("nan"); res["best"] = [0] * N_ITEMS
                res["hist"] = [float("nan")]
            rows.append(dict(config=name, seed=seed, value=round(res["value"], 3), evals=res["evals"],
                             feas_share_final_pop=round(res["feas_share"], 3), time_s=round(time.time() - t, 3),
                             cost=round(cost(res["best"]), 2)))
            hists.append(res["hist"]); bests.append(res["best"])
        with open(f"{a.out}/runs_{name}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        json.dump(dict(hists=hists, bests=bests), open(f"{a.out}/hist_{name}.json", "w"))
        ok = [r["value"] for r in rows if r["value"] == r["value"]]
        print(name, "feasible_runs=%d/%d" % (len(ok), len(rows)), stats(ok) if ok else None)

if __name__ == "__main__":
    main()
