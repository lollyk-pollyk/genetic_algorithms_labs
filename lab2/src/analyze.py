import csv, json, glob, os, math, statistics, sys
sys.path.insert(0, os.path.dirname(__file__))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import ga as L

R = "results"
names = ["A_penalty_uniform","B_repair_uniform","C_repair_onepoint","D_penalty_k0.2","E_random_feasible"]
rows = {}
for n in names:
    rows[n] = list(csv.DictReader(open(f"{R}/runs_{n}.csv", encoding="utf-8")))
out = []
for n in names:
    v = [float(r["value"]) for r in rows[n] if r["value"] != "nan"]
    fe = [float(r["feas_share_final_pop"]) for r in rows[n]]
    t = [float(r["time_s"]) for r in rows[n]]
    out.append(dict(config=n, feasible_runs=f"{len(v)}/{len(rows[n])}", best=round(max(v),2), mean=round(statistics.mean(v),2),
        median=round(statistics.median(v),2), std=round(statistics.pstdev(v),2), worst=round(min(v),2),
        feas_share_final_pop=round(statistics.mean(fe),3), time_s=round(statistics.mean(t),2), evals=rows[n][0]["evals"]))
with open(f"{R}/summary.csv","w",newline="",encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)

g = L.greedy(); gv = L.benefit(g)
json.dump(dict(greedy_value=gv, greedy_cost=L.cost(g), budget=L.BUDGET, summary=out), open(f"{R}/summary.json","w"))

fig, ax = plt.subplots(figsize=(8,4.5))
for n in names[:4]+names[4:]:
    H = json.load(open(f"{R}/hist_{n}.json"))["hists"]
    m = min(len(h) for h in H); 
    arr = [[x for x in h[:m]] for h in H]
    mean, lo, hi = [], [], []
    for k in range(m):
        col = [a[k] for a in arr if a[k] == a[k] and a[k] > -1e17]
        if col: mean.append(sum(col)/len(col)); lo.append(min(col)); hi.append(max(col))
        else: mean.append(float("nan")); lo.append(float("nan")); hi.append(float("nan"))
    xs = [k*(20000 if False else 1) for k in range(m)]
    ax.plot(xs, mean, label=n); ax.fill_between(xs, lo, hi, alpha=.12)
ax.axhline(gv, color="k", ls="--", label="greedy")
ax.set_ylim(9000, 11700); ax.set_xlabel("поколение (для E - шаг 60 вычислений)"); ax.set_ylabel("лучшее допустимое значение")
ax.legend(fontsize=7); ax.grid(alpha=.3); fig.tight_layout(); fig.savefig(f"{R}/convergence.png", dpi=140)

fig, ax = plt.subplots(figsize=(7,4))
ax.boxplot([[float(r["value"]) for r in rows[n] if r["value"]!="nan"] for n in names], labels=[n.split("_")[0] for n in names])
ax.axhline(gv, color="k", ls="--"); ax.set_ylabel("значение целевой функции"); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(f"{R}/boxplot.png", dpi=140)

bestcfg = max(names[:3], key=lambda n: max(float(r["value"]) for r in rows[n]))
B = json.load(open(f"{R}/hist_{bestcfg}.json"))["bests"]
vals = [float(r["value"]) for r in rows[bestcfg]]
bx = B[vals.index(max(vals))]
with open(f"{R}/best_plan.csv","w",newline="",encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["id","name","price","stock","min_stock","target","order_qty","level_after","line_cost"])
    for it,q in zip(L.ITEMS,bx):
        w.writerow([it["id"]+1,it["name"],it["price"],it["stock"],it["min_stock"],it["target"],q,it["stock"]+q,round(it["price"]*q,2)])
with open(f"{R}/data_items.csv","w",newline="",encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["id","name","price","stock","min_stock","target","max_order","weight","hold"])
    for it in L.ITEMS: w.writerow([it["id"]+1,it["name"],it["price"],it["stock"],it["min_stock"],it["target"],it["max_order"],it["weight"],it["hold"]])

import random
rnd = random.Random(1)
ok1 = L.greedy(); ok2 = bx
bad1 = L.random_ind(rnd)
bad2 = [q for q in L.LOW]; bad2[0] = max(0, bad2[0]-1) if L.LOW[0] > 0 else 0
k = next(i for i in range(L.N_ITEMS) if L.LOW[i] > 0); bad2 = list(L.LOW); bad2[k] -= 1

ex = []
for nm, x in [("допустимый 1 (жадная эвристика)", ok1), ("допустимый 2 (лучший ГА)", ok2), ("недопустимый 1 (случайный вектор)", bad1), ("недопустимый 2 (нехватка 1 ед. по позиции %d)" % (k+1), bad2)]:
    c, s = L.violations(x)
    ex.append(dict(name=nm, cost=round(L.cost(x),2), over_budget=round(c,2), stock_shortage=s, benefit=round(L.benefit(x),2), feasible=L.feasible(x)))
json.dump(ex, open(f"{R}/examples.json","w"), ensure_ascii=False, indent=1)
json.dump(dict(bestcfg=bestcfg, best_value=max(vals), best_cost=L.cost(bx), budget=L.BUDGET, low_cost=L.cost(L.LOW)), open(f"{R}/best_info.json","w"))


try:
    from scipy.stats import mannwhitneyu
    def vv(n): return [float(r["value"]) for r in rows[n] if r["value"]!="nan"]
    res = {}
    for a,b in [("B_repair_uniform","A_penalty_uniform"),("B_repair_uniform","C_repair_onepoint"),("A_penalty_uniform","D_penalty_k0.2"),("B_repair_uniform","E_random_feasible")]:
        res[f"{a} vs {b}"] = mannwhitneyu(vv(a), vv(b)).pvalue
    json.dump(res, open(f"{R}/mannwhitney.json","w"), indent=1)
except Exception as e: print("no scipy", e)
print(open(f"{R}/summary.csv",encoding="utf-8").read()); print(ex); print(gv, L.cost(g), L.BUDGET, L.cost(L.LOW))
print(open(f"{R}/mannwhitney.json").read())
