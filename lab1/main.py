from pathlib import Path

from genetic_algorithm import GeneticAlgorithm
from random_search import RandomSearch
from utils import (
    save_runs,
    save_histories,
    calculate_statistics,
    save_summary
)

BASE_DIR = Path(__file__).resolve().parent

RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

RUNS = 100
GENERATIONS = 300
EVALUATIONS = 9030

results_ga_10 = []
results_ga_20 = []
results_random = []

histories_ga_10 = []
histories_ga_20 = []

for run in range(1, RUNS + 1):
    ga_10 = GeneticAlgorithm(seed=run)
    ga_10.mutation_sigma = 10

    best_10, history_10 = ga_10.run(generations=GENERATIONS)

    results_ga_10.append([run, best_10.fitness])
    histories_ga_10.append([run, history_10])

    ga_20 = GeneticAlgorithm(seed=run)
    ga_20.mutation_sigma = 20

    best_20, history_20 = ga_20.run(generations=GENERATIONS)

    results_ga_20.append([run, best_20.fitness])
    histories_ga_20.append([run, history_20])

    random_search = RandomSearch(seed=run)
    best_random = random_search.run(evaluations=EVALUATIONS)

    results_random.append([run, best_random.fitness])


save_runs(results_ga_10, RESULTS_DIR / "runs_ga_sigma10.csv")
save_runs(results_ga_20, RESULTS_DIR / "runs_ga_sigma20.csv")
save_runs(results_random, RESULTS_DIR / "runs_random.csv")

save_histories(
    histories_ga_10,
    RESULTS_DIR / "history_ga_sigma10.csv"
)

save_histories(
    histories_ga_20,
    RESULTS_DIR / "history_ga_sigma20.csv"
)


summaries = [
    ("GA sigma=10", calculate_statistics(results_ga_10)),
    ("GA sigma=20", calculate_statistics(results_ga_20)),
    ("Random Search", calculate_statistics(results_random))
]

save_summary(summaries, RESULTS_DIR / "summary.csv")


for method, stats in summaries:
    print()
    print(method)
    print(f"Лучший результат: {stats['best']:.6f}")
    print(f"Среднее: {stats['mean']:.6f}")
    print(f"Медиана: {stats['median']:.6f}")
    print(f"Стандартное отклонение: {stats['std']:.6f}")
    print(f"Худший результат: {stats['worst']:.6f}")

print()
print(f"Все результаты сохранены в: {RESULTS_DIR}")
