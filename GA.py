import csv                                      
import random                                   
import statistics                               
import time                                     
from pathlib import Path                        

import numpy as np                              
import pandas as pd                             
from ruchy import RUCHY, neighbors              


BASE_DIR = Path(__file__).resolve().parent     # folder, w którym leży ten plik


cases = [
    (BASE_DIR / "Przykład_TSP_29.xlsx", "Arkusz2", "B:AD", 29),
    (BASE_DIR / "Dane_TSP_48.xlsx",     "dane",    "B:AW", 48),
    (BASE_DIR / "Dane_TSP_76.xlsx",     "Arkusz1", "B:BY", 76),
    (BASE_DIR / "Dane_TSP_127.xlsx",    "Dane",    "B:DX", 127),
]

INSTANCJE = [29, 48, 76, 127]

# schowek na macierze odległości wczytane z excela
matrices = {}                                   


def get_matrix(n):
    """Zwraca macierz odległości dla n miast; wczytuje plik tylko za pierwszym razem."""
    if n not in matrices:
        for path, sheet, cols, nn in cases:
            if nn == n:
                m = pd.read_excel(
                    path, sheet_name=sheet, usecols=cols,
                    skiprows=1, nrows=n, header=None     # pomijamy nagłówek, bierzemy n wierszy
                ).to_numpy(dtype=float)
                np.fill_diagonal(m, 0)                   # odległość miasta do siebie = 0
                matrices[n] = m
    return matrices[n]


# wynik Solvera dla każdej instancji (odniesienie do gapu)
OPTIMUM = {29: 2034, 48: 10938, 76: 110747.48, 127: 139431.85}

EPS_FRAC = 0.05                                 # ε w ruletce = 5% różnicy f_max − f_min 
SELEKCJE = ["turniej", "ruletka_1f", "ruletka_fmax", "ranking"]



# 1. Długość trasy (miasta od 1, macierz od 0)


def dlugosc(trasa, m):
    """Suma odcinków trasy plus powrót do pierwszego miasta."""
    idx = np.asarray(trasa) - 1                 # numery 1..n zamieniamy na indeksy 0..n-1
    return float(m[idx, np.roll(idx, -1)].sum())   # odcinek i -> i+1, ostatni -> pierwszy; m[idx, np.roll(idx, -1)].sum() -> pobiera z macierzy odległości odpowiednie elementy i sumuje je


# NOWE: Najbliższy Sąsiad na macierzy numpy (do startu populacji z NN)
def nn_trasa(m, start):
    """Trasa NN zaczynająca się w mieście 'start' (miasta od 1)."""
    n = m.shape[0]
    odwiedzone = np.zeros(n, dtype=bool)        # które miasta już były
    cur = start - 1                             # indeks bieżącego miasta
    odwiedzone[cur] = True
    trasa = [start]
    for _ in range(n - 1):                      # powtarza się n-1 razy, bo pierwsze miasto już dodaliśmy
        odl = m[cur].copy()                     # odległości z bieżącego miasta
        odl[odwiedzone] = np.inf                # odwiedzonych nie bierzemy pod uwagę (przypisujemy im długość ∞ )
        cur = int(np.argmin(odl))               # najbliższe nieodwiedzone
        odwiedzone[cur] = True
        trasa.append(cur + 1)
    return trasa



# 2. Selekcja (dobór rodziców)


def turniej(pop, fits, k, rng):
    """Losujemy k różnych tras i zwracamy najkrótszą."""
    idxs = rng.sample(range(len(pop)), k)       # k różnych indeksów osobników
    best = min(idxs, key=lambda i: fits[i])     # indeks najkrótszej trasy
    return pop[best]


def ruletka_1f(pop, fits, rng):
    """Ruletka z wagą w = 1/f. Krótsza trasa ma większą wagę (lab, B1)."""
    w = [1.0 / f for f in fits]                 # w = 1/f
    return rng.choices(pop, weights=w)[0]       # losowanie proporcjonalne do wag


def ruletka_fmax(pop, fits, rng):
    """Ruletka z wagą w = f_max − f + ε. ε > 0, żeby najgorsza trasa miała szansę (lab, B1)."""
    fmax, fmin = max(fits), min(fits)           # najdłuższa i najkrótsza trasa w populacji
    eps = EPS_FRAC * (fmax - fmin) or 1e-9      # ε = 5% różnicy; 1e-9, gdy wszystkie trasy równe
    w = [fmax - f + eps for f in fits]          # najkrótsza trasa ma największą wagę
    return rng.choices(pop, weights=w)[0]


def wagi_rankingu(N, s):
    """P(r) = (s − (2s−2)(r−1)/(N−1)) / N, r = 1 najlepszy, s ∈ [1, 2] (lab, B1)."""
    return [(s - (2 * s - 2) * (r - 1) / (N - 1)) / N for r in range(1, N + 1)]


def ranking(pop, fits, rng, s):
    """Szansa zależy tylko od miejsca w rankingu, nie od długości trasy."""
    order = sorted(range(len(pop)), key=lambda i: fits[i])   # indeksy od najkrótszej (r = 1)
    i = rng.choices(order, weights=wagi_rankingu(len(pop), s))[0]
    return pop[i]


def wybierz_rodzica(pop, fits, rng, selekcja, k, s):
    """Jedno miejsce wyboru metody: zwraca rodzica zgodnie z nazwą selekcji."""
    if selekcja == "turniej":
        return turniej(pop, fits, k, rng)
    if selekcja == "ruletka_1f":
        return ruletka_1f(pop, fits, rng)
    if selekcja == "ruletka_fmax":
        return ruletka_fmax(pop, fits, rng)
    if selekcja == "ranking":
        return ranking(pop, fits, rng, s)
    raise ValueError(f"nieznana selekcja: {selekcja}")



# 3. Krzyżowania: OX, PMX, CX (lab, zadanie 1 i B0)
# Wszystkie mają ten sam podpis (p1, p2, a, b), żeby GA mogło je wymieniać.
# CX nie używa a i b (nie losuje fragmentu).


def ox(p1, p2, a, b):
    """Kopiujemy fragment a..b z rodzica 1, resztę wpisujemy w kolejności z rodzica 2."""
    n = len(p1)
    child = [None] * n                          # pusty szkielet dziecka
    child[a:b + 1] = p1[a:b + 1]                # fragment z rodzica 1 na te same pozycje
    seg = set(p1[a:b + 1])                      # miasta już wpisane z fragmentu
    kolejnosc = [p2[(b + 1 + k) % n] for k in range(n)]   # rodzic 2 od poz. za fragmentem, z zawinięciem
    kolejnosc = [c for c in kolejnosc if c not in seg]    # pomijamy miasta z fragmentu
    wolne = [(b + 1 + k) % n for k in range(n)]           # wolne pozycje od miejsca za fragmentem
    wolne = [p for p in wolne if not (a <= p <= b)]       # tylko pozycje spoza fragmentu
    for pos, c in zip(wolne, kolejnosc):        # wpisujemy po kolei
        child[pos] = c
    return child



def pmx(p1, p2, a, b):
    """PMX: fragment a..b z rodzica 1, reszta pozycji z rodzica 2 (z poprawką przez mapowanie)."""
    n = len(p1)
    child = [None] * n
    child[a:b + 1] = p1[a:b + 1]                # fragment z rodzica 1 na te same pozycje
    seg = set(p1[a:b + 1])                      # miasta fragmentu (już zajęte)
    poz1 = {c: i for i, c in enumerate(p1)}     # gdzie które miasto stoi w rodzicu 1
    for pos in range(n):
        if a <= pos <= b:
            continue                            # fragment już wpisany
        c = p2[pos]                             # bierzemy miasto z rodzica 2 z tej samej pozycji
        while c in seg:                         # jeśli już jest w dziecku (we fragmencie)...
            c = p2[poz1[c]]                     # ...idziemy po mapowaniu: miasto z p2 pod nim w p1
        child[pos] = c
    return child



def cx(p1, p2, a=None, b=None):
    """CX: pozycje z cyklu biorą miasta z rodzica 1, reszta z rodzica 2 (a, b nieużywane)."""
    poz1 = {c: i for i, c in enumerate(p1)}     # pozycja każdego miasta w rodzicu 1
    cykl = set()                                # pozycje należące do cyklu
    i = 0                                       # zaczynamy od pozycji 1 (indeks 0)
    while i not in cykl:
        cykl.add(i)
        i = poz1[p2[i]]                         # miasto z p2 na tej pozycji -> jego pozycja w p1
    return [p1[i] if i in cykl else p2[i] for i in range(len(p1))]


KRZYZOWANIA = {"ox": ox, "pmx": pmx, "cx": cx}  # NOWE: nazwa -> funkcja



# 4. Algorytm GA


# NOWE: wartości bazowe wszystkich parametrów w jednym miejscu 
BAZA = dict(N=100, G=300, pc=0.9, pm=0.2, k=3, e=2,
            selekcja="turniej", s=1.5,
            krzyzowanie="ox", ruch="invert", start="losowy")


def GA(m, N=100, G=300, pc=0.9, pm=0.2, k=3, e=2,
       selekcja="turniej", s=1.5, seed=1,
       krzyzowanie="ox",                        # "ox" / "pmx" / "cx"
       ruch="invert",                           # ruch mutacji: "swap" / "insert" / "invert"
       start="losowy"):                         # "losowy" albo "nn" (część populacji z NN)
    rng = random.Random(seed)                   # to samo ziarno = ten sam wynik
    n = m.shape[0]                              # liczba miast
    miasta = list(range(1, n + 1))              # miasta 1..n
    pary = list(neighbors(n, ruch))             # NOWE: pary pozycji dla wybranego ruchu mutacji
    krzyz = KRZYZOWANIA[krzyzowanie]            # NOWE: wybrana funkcja krzyżowania
    ruch_f = RUCHY[ruch]                        # NOWE: wybrana funkcja ruchu

    # populacja startowa
    pop = []
    if start == "nn":                           # min(N, n) tras z NN, każda z innego miasta
        starty = miasta[:]
        rng.shuffle(starty)
        for c in starty[:N]:
            pop.append(nn_trasa(m, c))
    while len(pop) < N:                         # reszta (lub wszystkie przy "losowy") losowa
        t = miasta[:]
        rng.shuffle(t)
        pop.append(t)
    fits = [dlugosc(t, m) for t in pop]         # długości wszystkich tras
    evals = N                                   # licznik ocen funkcji celu

    i0 = min(range(N), key=lambda i: fits[i])
    best, best_len = pop[i0].copy(), fits[i0]   # najlepsza trasa z całego przebiegu

    for _ in range(G):                          # pętla pokoleń
        order = sorted(range(N), key=lambda i: fits[i])

        nowa = [pop[i].copy() for i in order[:e]]         # elita: e najlepszych bez zmian (e=0: brak elity)
        nowa_f = [fits[i] for i in order[:e]]

        while len(nowa) < N:                    # dopełniamy populację dziećmi
            p1 = wybierz_rodzica(pop, fits, rng, selekcja, k, s)
            p2 = wybierz_rodzica(pop, fits, rng, selekcja, k, s)
            if rng.random() < pc:               # rand < pc: krzyżujemy
                a, b = sorted(rng.sample(range(n), 2))
                child = krzyz(p1, p2, a, b)   # wybrane krzyżowanie
            else:                               # inaczej dziecko to kopia rodzica 1
                child = p1[:]
            if rng.random() < pm:               # rand < pm: mutujemy
                i, j = rng.choice(pary)
                child = ruch_f(child, i, j)     # wybrany ruch 
            nowa.append(child)
            nowa_f.append(dlugosc(child, m))
            evals += 1

        pop, fits = nowa, nowa_f                # nowa populacja zastępuje starą
        i_min = min(range(N), key=lambda i: fits[i])
        if fits[i_min] < best_len:              # zapamiętujemy najlepszą trasę
            best, best_len = pop[i_min].copy(), fits[i_min]

    return best, best_len, evals



# 5. Eksperyment: dowolny zestaw parametrów × 10 ziaren


def eksperyment(n, runs=10, **parametry):       # NOWE: **parametry zamiast samej selekcji
    """Uruchamia GA dla seedów 1..runs z podanymi parametrami (reszta = domyślne z GA).
    Zwraca: najlepszą długość, średnią, odch. std, średni czas."""
    m = get_matrix(n)
    wyniki, czasy = [], []
    for seed in range(1, runs + 1):             # ziarna 1..10
        t0 = time.perf_counter()                # start pomiaru czasu
        _, f, _ = GA(m, seed=seed, **parametry)
        czasy.append(time.perf_counter() - t0)  # czas jednego uruchomienia
        wyniki.append(f)
    mn = min(wyniki)                            # wynik minimalny
    sr = statistics.mean(wyniki)                # średnia
    sd = statistics.stdev(wyniki) if len(wyniki) > 1 else 0.0   # odchylenie
    return mn, sr, sd, statistics.mean(czasy)   # zwracamy 4 wartości


# NOWE: parametry do zbadania - każdy po ≥4 wartościach (krzyżowanie i ruch mają tylko 3 typy).
# Zmieniamy jeden parametr naraz, reszta = BAZA.
PARAMETRY = {
    "selekcja":    SELEKCJE,                                    # 4 metody
    "krzyzowanie": ["ox", "pmx", "cx"],                         # 3 krzyżowania
    "ruch":        ["swap", "insert", "invert"],                # 3 ruchy mutacji
    "pm":          [0.05, 0.2, 0.5, 0.9],                       # szansa mutacji
    "pc":          [0.5, 0.7, 0.9, 1.0],                        # szansa krzyżowania
    "e":           [0, 2, 5, 10],                               # elita (0 = bez elity)
    "k":           [2, 3, 5, 7],                                # rozmiar turnieju
    "N":           [50, 100, 200, 400],                         # rozmiar populacji (zmienia budżet!)
    "G":           [100, 300, 600, 1000],                       # liczba pokoleń (zmienia budżet!)
    "start":       ["losowy", "nn"],                            # start populacji
}
BADANE = ["selekcja", "krzyzowanie", "ruch", "pm", "pc", "e", "k", "N", "G", "start"]  # które uruchomić



# 6. Testy i uruchomienie


if __name__ == "__main__":
    

    wiersze = []
    print(f"{'instancja':>10} {'parametr':>12} {'wartość':>10} {'min':>10} {'średnia':>10} "
          f"{'odch.std':>10} {'czas [s]':>9} {'gap %':>8}")
    # zapis w formacie z labu: separator ';', zapisujemy po każdym wierszu (Ctrl+C nie kasuje wyników)
    with open(BASE_DIR / "wyniki_GA.csv", "w", newline="", encoding="utf-8") as plik:
        writer = csv.writer(plik, delimiter=";")
        writer.writerow(["instancja", "algorytm", "parametr", "wartość",
                         "min", "średnia", "odch. std", "czas [s]", "gap min [%]"])
        for n in INSTANCJE:                         # każda instancja
            opt = OPTIMUM[n]                        # wynik Solvera dla tej instancji
            for param in BADANE:                    # NOWE: każdy badany parametr
                for wartosc in PARAMETRY[param]:    # NOWE: każda jego wartość
                    parametry = {**BAZA, param: wartosc}      # baza, z jednym zmienionym parametrem
                    mn, sr, sd, cz = eksperyment(n, runs=10, **parametry)
                    gap = (mn - opt) / opt * 100    # gap min do Solvera w %
                    print(f"{n:>10} {param:>12} {str(wartosc):>10} {mn:>10.2f} {sr:>10.2f} "
                          f"{sd:>10.2f} {cz:>9.2f} {gap:>8.2f}")
                    writer.writerow([f"TSP_{n}", "GA", param, wartosc,
                                     round(mn, 2), round(sr, 2), round(sd, 2), round(cz, 3), round(gap, 2)])
                    plik.flush()                    # zapis od razu na dysk
    print("Zapisano: wyniki_GA.csv")