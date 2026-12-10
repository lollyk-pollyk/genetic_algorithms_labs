import pandas as pd

def calculate_statistics(filename):
    data = pd.read_csv(filename)
    values = data["best_fitness"]
    print(f"Лучшее: {values.min():.4f}")
    print(f"Худшее: {values.max():.4f}")
    print(f"Среднее: {values.mean():.4f}")
    print(f"Медиана: {values.median():.4f}")
    print(f"Стандартное отклонение: {values.std():.4f}")