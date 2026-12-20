import random
from ruchy import RUCHY, neighbors
from wspolne import tour_length


def losowa_trasa(d, rng):
    """Losowa permutacja miast; rng = random.Random(ziarno)."""
    t = list(d.index)
    rng.shuffle(t)
    return t


# 6. Wspinaczka HC first improvement  (zadanie 2.3)

def hill_climbing(start, d, move_type="invert"):
    ruch = RUCHY[move_type]
    n = len(start)

    obecna = start
    dl = tour_length(obecna, d)
    kroki = 0

    poprawa = True
    while poprawa:
        poprawa = False
        for i, j in neighbors(n, move_type):
            kandydat = ruch(obecna, i, j)
            dl_k = tour_length(kandydat, d)
            if dl_k < dl:                 
                obecna, dl = kandydat, dl_k
                kroki += 1
                poprawa = True
                break                    
    return obecna, dl, kroki


# 7. IHC wspinaczka z multistartem  (zadanie 2.4)

def ihc(d, k, move_type="invert", rng=None):
    rng = rng or random.Random()
    najlepsza, najlepsza_dl = None, float("inf")
    for _ in range(k):
        trasa, dl, _ = hill_climbing(losowa_trasa(d, rng), d, move_type)
        if dl < najlepsza_dl:
            najlepsza, najlepsza_dl = trasa, dl
    return najlepsza, najlepsza_dl
