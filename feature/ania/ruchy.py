#4. Typy ruchów

def swap(s, i, j):
    t = s[:]
    t[i], t[j] = t[j], t[i]
    return t

def insert(s, i ,j):
    t=s[:]
    x = t.pop(i)
    t.insert(j,x)
    return t

def invert(s, i, j):
    return s[:i] + s[i:j + 1][::-1] + s[j + 1:]

RUCHY = {"swap": swap, "insert": insert, "invert": invert}

#5. Generator sąsiedztwa

def neighbors(n, move_type):
    for i in range(n):          # i przebiega pozycje 0,..n
        for j in range(n):      # j też
            if i == j:             # ta sama pozycja = brak ruchu, pomiń
                continue
            if move_type in ("swap", "invert") and i > j:
                continue           # dla swap i invert para (i,j) = para (j,i), bierzemy tylko i<j
            yield (i, j)           # "oddaj" kolejną parę


