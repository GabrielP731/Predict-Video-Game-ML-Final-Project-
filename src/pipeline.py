import numpy as np
import pandas as pd

def load_games(path="../data/games.csv"):
    cols = pd.read_csv(path, nrows=0).columns.tolist()
    i = cols.index("DiscountDLC count")
    cols[i:i+1] = ["Discount", "DLC count"]
    return pd.read_csv(path, names=cols, header=0, index_col=False)

def _count(s):
    return len(str(s).split(",")) if pd.notna(s) and str(s).strip() else 0

def _multi_hot(series, prefix, top_n):
    lists = series.fillna("").str.split(",").apply(lambda xs: [x.strip() for x in xs if x.strip()])
    top = pd.Series([x for xs in lists for x in xs]).value_counts().head(top_n).index
    return pd.DataFrame({f"{prefix}_{t}": lists.apply(lambda xs, t=t: int(t in xs)) for t in top},
                        index=series.index)

def make_dataset(df, min_reviews=20, n_genres=15, n_tags=30):
    df = df.copy()
    for c in ("Positive", "Negative"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["total_reviews"] = df["Positive"] + df["Negative"]
    d = df[df["total_reviews"] >= min_reviews].copy()
    y = d["Positive"] / d["total_reviews"]

    d["release_year"] = pd.to_datetime(d["Release date"], errors="coerce").dt.year
    d["n_languages"]  = d["Supported languages"].apply(_count)
    d["n_genres"]     = d["Genres"].apply(_count)
    d["n_categories"] = d["Categories"].apply(_count)
    d["n_tags"]       = d["Tags"].apply(_count)
    d["desc_length"]  = np.log1p(d["About the game"].fillna("").str.len())
    d["Price"]        = np.log1p(d["Price"])
    for c in ("Windows", "Mac", "Linux"):
        d[c] = d[c].astype(int)

    num = ["Price", "Required age", "DLC count", "Achievements", "release_year",
           "n_languages", "n_genres", "n_categories", "n_tags", "desc_length",
           "Windows", "Mac", "Linux"]
    X = pd.concat([d[num], _multi_hot(d["Genres"], "genre", n_genres),
                   _multi_hot(d["Tags"], "tag", n_tags)], axis=1)
    return X, y, d