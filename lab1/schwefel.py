import math

def schwefel(genes):
    dimension = len(genes)
    total = 0.0
    for x in genes:
        total += x * math.sin(math.sqrt(abs(x)))
    relust = 418.9829 * dimension - total
    return relust

