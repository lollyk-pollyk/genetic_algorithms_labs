from dataclasses import dataclass

@dataclass
class Individual:
    genes: list[float]
    fitness: float = float("inf")
