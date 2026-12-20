import pandas as pd


# 1. Wczytywanie macierzy z pliku .xlsx

def load_distance_matrix(filepath: str) -> pd.DataFrame:
    arkusze = {
        "Przykład_TSP_29.xlsx": ("Arkusz2", 29),
        "Dane_TSP_48.xlsx": ("dane", 48),
        "Dane_TSP_76.xlsx": ("Arkusz1", 76),
        "Dane_TSP_127.xlsx": ("Dane", 127),
    }
    arkusz, n = arkusze[filepath]

    df = pd.read_excel(filepath, sheet_name=arkusz, index_col=0, nrows=n, usecols=range(n + 1))
    df = df.fillna(0)

    df.index = df.index.astype(int)
    df.columns = df.columns.astype(int)

    return df


# 2. Funkcja tour_length(tour, d)

def tour_length(trasa, d):
    dlugosc = 0.0
    n = len(trasa)

    for i in range(n - 1):
        miasto_z = trasa[i]
        miasto_do = trasa[i + 1]
        dlugosc += d.loc[miasto_z, miasto_do]

    dlugosc += d.loc[trasa[-1], trasa[0]]

    return dlugosc