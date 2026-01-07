import requests
import pandas as pd

OUT_CSV = "data_news_counts.csv"

QUERIES = {
    "conflict": '(war OR invasion OR airstrike OR missile)',
    "sanctions": '(sanctions OR embargo OR "export ban")',
    "ceasefire": '(ceasefire OR "peace talks" OR truce)',
}

START = "20231001000000"
END = "20231008000000"

def fetch_counts(query: str) -> pd.Series:
    url = "https://api.gdeltproject.org/api/v2/doc/doc"
    params = {
        "query": query,
        "mode": "timelinevol",
        "format": "json",
        "startdatetime": START,
        "enddatetime": END,
    }

    headers = {"User-Agent": "geo-alpha/0.1 (research project)"}
    r = requests.get(url, params=params, headers=headers, timeout=30)

    print("\nQUERY:", query)
    print("STATUS:", r.status_code)
    print("BODY (first 200):", repr(r.text[:200]))

    if r.status_code != 200:
        r.raise_for_status()

    if not r.text.strip().startswith("{"):
        raise RuntimeError("GDELT returned non-JSON response.")

    data = r.json()
    timeline = data.get("timeline", [])
    if not timeline:
        return pd.Series(dtype=float)

    points = timeline[0].get("data", [])
    if not points:
        return pd.Series(dtype=float)

    s = pd.Series(
        {pd.to_datetime(p["date"]): float(p["value"]) for p in points},
        dtype=float,
    ).sort_index()

    return s

def main() -> None:
    df = pd.DataFrame({name: fetch_counts(q) for name, q in QUERIES.items()})
    df.index.name = "datetime_utc"
    df.to_csv(OUT_CSV)
    print("\nSaved:", OUT_CSV)
    print(df.head())

if __name__ == "__main__":
    main()
