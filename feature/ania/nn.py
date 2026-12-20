import time
import numpy as np
from wspolne import load_distance_matrix, tour_length


# 3. Heurystyka Najbliższego Sąsiada

def nearest_neighbor(d, start: int):

    trasa = [start]

    miasta = set(d.index)
    nieodw = miasta - {start}

    while nieodw:
        ostatnie = trasa[-1]

        def odleglosc_do(c):
            return d.loc[ostatnie, c]

        nast = min(nieodw, key=odleglosc_do)

        trasa.append(nast)
        nieodw.remove(nast)

    return trasa


if __name__ == "__main__":
    file_path_29 = "Przykład_TSP_29.xlsx"

    print("=== NN dla 29 miast ===")
    try:
        d29 = load_distance_matrix(file_path_29)
        start_city = 1

        start_time = time.time()
        trasa_nn = nearest_neighbor(d29, start_city)
        czas_nn = time.time() - start_time
        dlugosc_nn = tour_length(trasa_nn, d29)

        print(f"Miasto startowe: {start_city}")
        print(f"Wyznaczona trasa NN ({len(trasa_nn)} miast):")
        print(trasa_nn)
        print(f"Długość trasy NN: {dlugosc_nn}")
        print(f"Czas wykonania: {czas_nn:.6f} s")

    except FileNotFoundError:
        print(f"Nie znaleziono pliku '{file_path_29}")

    # NN z każdego miasta startowego dla (48, 76, 127)

    print("=== NN z każdego miasta startowego dla instancji: 48, 76, 127 ===")

    instancje = ["Dane_TSP_48.xlsx", "Dane_TSP_76.xlsx", "Dane_TSP_127.xlsx"]

    for inst_file in instancje:
        try:
            d_inst = load_distance_matrix(inst_file)
            miasta = list(d_inst.index)

            wyniki = []
            czasy = []

            start_b1 = time.time()
            for start_m in miasta:
                t0 = time.time()
                trasa = nearest_neighbor(d_inst, start_m)
                t_czas = time.time() - t0

                dlugosc = tour_length(trasa, d_inst)
                wyniki.append((start_m, dlugosc, trasa))
                czasy.append(t_czas)

            total_time = time.time() - start_b1

            dlugosci = [w[1] for w in wyniki]
            min_len = min(dlugosci)
            avg_len = np.mean(dlugosci)
            max_len = max(dlugosci)

            najlepszy_wynik = min(wyniki, key=lambda x: x[1])
            najlepsze_start = najlepszy_wynik[0]
            najlepsza_trasa = najlepszy_wynik[2]

            print(f"\nInstancja: {inst_file} (Liczba miast: {len(miasta)})")
            print(f"  Min długość:  {min_len:.2f} (start z miasta: {najlepsze_start})")
            print(f"  Średnia:      {avg_len:.2f}")
            print(f"  Max długość:  {max_len:.2f}")
            print(f"  Łączny czas:  {total_time:.4f} s")
            print(f"  Najlepsza trasa: {najlepsza_trasa}")

        except FileNotFoundError:
            print(f"Pominięto {inst_file} (brak pliku).")