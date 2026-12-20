import random
import time
from ruchy import RUCHY, neighbors
from wspolne import load_distance_matrix, tour_length
from hc_ihc import hill_climbing

# ---- Dane: instancja 29 ----
d = load_distance_matrix("Przykład_TSP_29.xlsx")
n = len(d)
assert d.shape == (29, 29)
assert tour_length(list(range(1, n + 1)), d) == 5752
print("Test 1 OK: macierz 29x29, kolejność 1..29 daje 5752")

# ---- TEST 2: liczba sąsiadów i poprawność permutacji ----
bazowa = list(range(1, n + 1))
for typ, f in RUCHY.items():
    pary = list(neighbors(n, typ))
    print(f"{typ}: {len(pary)} ruchów")  
    for i, j in pary:
        assert sorted(f(bazowa, i, j)) == bazowa
print("Test 2 OK: ruchy zachowują permutację")


# Porównanie trzech ruchów z tych samych losowych startów (zadanie 2.5)
LICZBA_STARTOW = 5
rng = random.Random(1)                    
starty = []
for _ in range(LICZBA_STARTOW):
    t = list(range(1, n + 1))
    rng.shuffle(t)
    starty.append(t)

wyniki = {typ: {"dl": [], "kroki": [], "czas": []} for typ in RUCHY}

for start in starty:
    for typ in RUCHY:
        t0 = time.perf_counter()
        trasa, dl, kroki = hill_climbing(start, d, typ)
        czas = time.perf_counter() - t0

        assert sorted(trasa) == bazowa                  
        assert abs(dl - tour_length(trasa, d)) < 1e-9   
        assert dl >= 2020                             

        wyniki[typ]["dl"].append(dl)
        wyniki[typ]["kroki"].append(kroki)
        wyniki[typ]["czas"].append(czas)

#tabela wyników zawierająca najkrótszą, średnią i najdłuższą trasę, średnią liczbę kroków i średni czas dla każdego typu ruchu
print(f"{'ruch':>7} {'min':>7} {'średnia':>9} {'max':>7} {'śr.kroki':>9} {'śr.czas [s]':>12}")
for typ, w in wyniki.items():
    print(f"{typ:>7} {min(w['dl']):>7.0f} {sum(w['dl'])/len(w['dl']):>9.1f} "
          f"{max(w['dl']):>7.0f} {sum(w['kroki'])/len(w['kroki']):>9.1f} "
          f"{sum(w['czas'])/len(w['czas']):>12.4f}")

