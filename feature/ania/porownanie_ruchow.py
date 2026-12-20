import random
import time
from ruchy import RUCHY, swap, insert, invert, neighbors
from wspolne import load_distance_matrix, tour_length

# ---- Dane: instancja 29 ----
d = load_distance_matrix("Przykład_TSP_29.xlsx")
n = len(d)
assert d.shape == (29, 29)
assert tour_length(list(range(1, n + 1)), d) == 5752
print("Test 1 OK: macierz 29x29, kolejność 1..29 daje 5752")

# ---- TEST 3: liczba sąsiadów i poprawność permutacji ----
bazowa = list(range(1, n + 1))
for typ, f in RUCHY.items():
    pary = list(neighbors(n, typ))
    print(f"{typ}: {len(pary)} ruchów")  
    for i, j in pary:
        assert sorted(f(bazowa, i, j)) == bazowa
print("Test 2 OK: ruchy zachowują permutację")

# ---- PKT 5: porównanie trzech ruchów z tych samych losowych startów ----
# Wersja bez HC: z każdego startu przeglądamy całe sąsiedztwo danego ruchu
# i zapisujemy najlepszego sąsiada oraz średnią długość sąsiadów.
# Gdy HC będzie gotowe, podmień blok "przegląd" na wywołanie HC.
LICZBA_STARTOW = 5
rng = random.Random(1)                       # stałe ziarno = powtarzalność
starty = []
for _ in range(LICZBA_STARTOW):
    t = list(range(1, n + 1))
    rng.shuffle(t)
    starty.append(t)

print(f"\n{'start':>5} {'długość':>9} | {'ruch':>7} {'najlepszy sąsiad':>17} {'średnia sąsiadów':>17} {'czas [s]':>9}")
for k, start in enumerate(starty, 1):
    dl = tour_length(start, d)
    for typ, f in RUCHY.items():
        t0 = time.perf_counter()
        dlugosci = [tour_length(f(start, i, j), d) for i, j in neighbors(n, typ)]
        czas = time.perf_counter() - t0
        print(f"{k:>5} {dl:>9.0f} | {typ:>7} {min(dlugosci):>17.0f} "
              f"{sum(dlugosci)/len(dlugosci):>17.0f} {czas:>9.4f}")