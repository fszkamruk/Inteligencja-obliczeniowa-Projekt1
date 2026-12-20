import csv
import random
import time

from wspolne import load_distance_matrix
from ruchy import RUCHY
from hc_ihc import ihc
from SA_invert import simulated_annealing
from TS_probka import TS


# 1. B4: permutacja 1..n + długość liczona od nowa

def sprawdz(trasa, d):
    n = len(d)
    assert sorted(trasa) == list(range(1, n + 1)), "trasa nie jest permutacją"
    dlugosc = 0.0
    for i in range(n):
        dlugosc += d.loc[trasa[i], trasa[(i + 1) % n]]
    return dlugosc


# 2. Wspólny interfejs algorytmów

def ihc_alg(d, ziarno, k=10, ruch="invert"):
    return ihc(d, k, ruch, random.Random(ziarno))
def ihc_fast(d, ziarno, k=10):
    rng = random.Random(ziarno)
    mat = d.to_numpy(float)
    n = len(mat)

    best_trasa = None
    best_dl = float("inf")

    for _ in range(k):
        t = list(range(n))
        rng.shuffle(t)

        poprawiono = True
        while poprawiono:
            poprawiono = False
            for i in range(1, n - 1):
                a, b = t[i - 1], t[i]
                dab = mat[a, b]
                for j in range(i + 1, n):
                    c = t[j]
                    e = t[0] if j == n - 1 else t[j + 1]
                    delta = mat[a, c] + mat[b, e] - dab - mat[c, e]
                    if delta < -1e-9:
                        t[i:j + 1] = reversed(t[i:j + 1])
                        poprawiono = True
                        break
                if poprawiono:
                    break

        dl = sum(mat[t[i], t[(i + 1) % n]] for i in range(n))
        if dl < best_dl:
            best_dl = dl
            best_trasa = [i + 1 for i in t]

    return best_trasa, best_dl

def sa_alg(d, ziarno, alpha=0.99, T0=580.0, L=200, Tmin=0.001):
    pos_map = {int(c): i for i, c in enumerate(d.index)}
    start = [int(c) for c in d.index]
    random.Random(ziarno).shuffle(start)
    trasa, dl, _ = simulated_annealing(start, d.to_numpy(float), pos_map,
                                       T0, alpha, L, Tmin, ziarno)
    return trasa, dl


def ts_alg(d, ziarno, tabu=10, iteracje=350, probka=300, ruch="invert"):
    n = len(d)
    kroki = None if n == 29 else probka
    return TS(d.to_numpy(float), iteracje, tabu, kroki, RUCHY[ruch], ruch,
              start_mode="losowy", seed=ziarno)


# 3. 1 eksperyment, ta sama konfiguracja na wielu ziarnach z min, średnia, czas

def eksperyment(algorytm, parametry, d, ziarna):
    dlugosci, czasy = [], []
    najlepsza, najlepsza_dl = None, float("inf")
    for z in ziarna:
        start = time.perf_counter()
        trasa, dl = algorytm(d, z, **parametry)
        czasy.append(time.perf_counter() - start)

        dl = sprawdz(trasa, d)
        dlugosci.append(dl)
        if dl < najlepsza_dl:
            najlepsza, najlepsza_dl = list(map(int, trasa)), dl

    return (min(dlugosci), sum(dlugosci) / len(dlugosci),
            sum(czasy) / len(czasy), najlepsza)

# 4. Konfiguracje i uruchomienie

KONFIGURACJE = [
    ("SA",  sa_alg,  {"alpha": 0.9}),
    ("SA",  sa_alg,  {"alpha": 0.99}),
    ("TS",  ts_alg,  {"tabu": 10}),
    ("IHC", ihc_alg, {"k": 10}),
]
INSTANCJE = {29: "Przykład_TSP_29.xlsx", 48: "Dane_TSP_48.xlsx",
             76: "Dane_TSP_76.xlsx", 127: "Dane_TSP_127.xlsx"}


def uruchom(instancje, konfiguracje, ziarna, plik="wyniki.csv"):
    with open(plik, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        for n in instancje:
            d = load_distance_matrix(INSTANCJE[n])
            for nazwa, algorytm, parametry in konfiguracje:
                mn, sr, czas, trasa = eksperyment(algorytm, parametry, d, ziarna)
                print(f"{nazwa:4s} {str(parametry):22s} n={n:3d}  "
                      f"min={mn:.0f}  srednia={sr:.1f}  czas={czas:.2f} s")
                w.writerow([nazwa, parametry, n, mn, round(sr, 2), round(czas, 3), trasa])
                f.flush()


if __name__ == "__main__":
    uruchom([48, 76, 127], [("IHC", ihc_fast, {"k": 10})], ziarna=range(1, 11), plik="wyniki.csv")

    #d = load_distance_matrix(INSTANCJE[29])
    #for z in (1, 2, 3, 42, 123, 999):
    #    trasa, dl = ihc_alg(d, z, k=10)
    #    print(f"IHC k=10 invert ziarno={z}: {sprawdz(trasa, d):.0f}")
    #d = load_distance_matrix(INSTANCJE[29])
    #for z in (1, 2, 3, 42, 123, 999):
    #    trasa, dl = ihc_alg(d, z, k=10)
    #    print(f"IHC k=10 invert ziarno={z}: {sprawdz(trasa, d):.0f}")
    #uruchom([29], [("SA", sa_alg, {"alpha": 0.995})],
    #        ziarna=range(1, 11), plik="wyniki_dodatkowe.csv")

    #nowe = [("SA", sa_alg, {"alpha": 0.95}), ("SA", sa_alg, {"alpha": 0.995})]
    #uruchom([48, 76, 127], nowe,
    #        ziarna=range(1, 11), plik="wyniki_dodatkowe.csv")