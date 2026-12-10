from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


BASE_DIR = Path(__file__).resolve().parent

RESULTS_DIR = BASE_DIR / "results"
PLOTS_DIR = RESULTS_DIR / "plots"

PLOTS_DIR.mkdir(parents=True, exist_ok=True)


files = [
    ("history_ga_sigma10.csv", "GA, sigma = 10"),
    ("history_ga_sigma20.csv", "GA, sigma = 20")
]

for filename, title in files:
    data = pd.read_csv(RESULTS_DIR / filename)

    grouped = data.groupby("generation")["best_fitness"]

    minimum = grouped.min()
    mean = grouped.mean()
    maximum = grouped.max()

    plt.figure(figsize=(9, 5))

    plt.plot(mean.index, mean.values, label="Среднее")
    plt.plot(minimum.index, minimum.values, label="Минимум")
    plt.plot(maximum.index, maximum.values, label="Максимум")

    plt.title(f"Сходимость: {title}")
    plt.xlabel("Поколение")
    plt.ylabel("Лучшее значение функции")
    plt.grid()
    plt.legend()

    output_name = filename.replace("history_", "").replace(".csv", ".png")

    plt.savefig(PLOTS_DIR / output_name, dpi=150)
    plt.close()


files = [
    ("runs_ga_sigma10.csv", "GA sigma=10"),
    ("runs_ga_sigma20.csv", "GA sigma=20"),
    ("runs_random.csv", "Random Search")
]

values = []

for filename, label in files:
    data = pd.read_csv(RESULTS_DIR / filename)
    values.append(data["best_fitness"].values)


plt.figure(figsize=(9, 5))

plt.boxplot(
    values,
    tick_labels=[label for _, label in files]
)

plt.title("Сравнение результатов алгоритмов")
plt.ylabel("Лучшее значение функции")
plt.grid(axis="y")

plt.savefig(PLOTS_DIR / "comparison.png", dpi=150)
plt.close()

print(f"Графики сохранены в: {PLOTS_DIR}")
