import csv
import statistics


def save_runs(results, filename):
    with open(filename, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["run", "best_fitness"])
        writer.writerows(results)


def save_histories(histories, filename):
    with open(filename, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["run", "generation", "best_fitness"])

        for run, history in histories:
            for generation, fitness in enumerate(history):
                writer.writerow([run, generation, fitness])


def calculate_statistics(results):
    values = [row[1] for row in results]

    return {
        "best": min(values),
        "mean": statistics.mean(values),
        "median": statistics.median(values),
        "std": statistics.stdev(values),
        "worst": max(values)
    }


def save_summary(summaries, filename):
    with open(filename, "w", newline="") as file:
        writer = csv.writer(file)

        writer.writerow([
            "method",
            "best",
            "mean",
            "median",
            "std",
            "worst"
        ])

        for method, stats in summaries:
            writer.writerow([
                method,
                stats["best"],
                stats["mean"],
                stats["median"],
                stats["std"],
                stats["worst"]
            ])