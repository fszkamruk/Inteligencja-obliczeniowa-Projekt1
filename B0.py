'''
Zadanie B0

wspinaczka first improvement z trasy NN [1 2 5 3 4]
kolejnosc: invert(2..3), invert(2..4), invert(3..4), invert(3..5), invert(4..5)

[1 2 5 3 4] - bieżąca długość: 930
invert(2..3) -> [1 5 2 3 4] - długość = 124+88+148+374+190 = 924 delta = -6 <0

nowa trasa: [1 5 2 3 4] - długość = 924
invert(2..4) -> [1 3 2 5 4] - długość = 241+148+88+202+190 = 869 delta = -55 <0

nowa trasa: [1 3 2 5 4] - długość = 869
invert(2..3) -> [1 2 3 5 4] - długość = 107+148+171+202+190 = 818 delta = -51 <0

nowa trasa: [1 2 3 5 4] - długość = 818
invert(2..4) -> [1 5 3 2 4] - długość = 124+171+148+137+190 = 770 delta = -48 <0

nowa trasa: [1 5 3 2 4] - długość = 770
invert(2..3) -> [1 3 5 2 4] - długość = 241+171+88+137+190 = 827 delta = +57 >0
invert(3..4) -> [1 5 2 3 4] - długość = 124+88+148+374+190 = 924 delta = +154 >0
invert(3..5) -> [1 5 4 2 3] - długość = 124+202+137+148+241 = 852 delta = +82 >0
invert(4..5) -> [1 5 3 4 2] - długość = 124+171+374+137+107 = 913 delta = +143 >0

wynik: [1 5 3 2 4] - długość = 770, liczba kroków = 5
Wynik jest taki sam jak w przykładzie z teorii

'''

from wspolne import load_distance_matrix, tour_length
from hc_ihc import hill_climbing

d = load_distance_matrix("Przykład_TSP_29.xlsx")
d5 = d.loc[1:5, 1:5]          
nn5 = [1, 2, 5, 3, 4]         

print("Kod HC na macierzy 5x5 z trasy NN [1 2 5 3 4]")
print("Długość początkowej trasy:", tour_length(nn5, d5))    

trasa, dlugosc, kroki = hill_climbing(nn5, d5, "invert")
print("Wynik:", trasa)
print("Długość:", dlugosc)
print("Liczba kroków:", kroki)   