"""
scraper.py
Module 1: Data Collection & Dataset Management

Builds four CSV files in ./dataset:
  news_data.csv, climate_data.csv, historical_outbreaks.csv, combined_dataset.csv

News headlines are generated from varied templates (so the model does not just
memorise 40 sentences) and optionally enriched with live WHO headlines.
Climate values are sampled from overlapping per-disease ranges, so the
classification task is realistic rather than trivially separable.

Usage:
    python scraper.py            # try live WHO scraping, fall back if offline
    python scraper.py --offline  # skip live scraping
"""

import argparse
import os
import random
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup

from utils import DATASET_DIR

SEED = 42
NEWS_PER_DISEASE = 90
CLIMATE_PER_DISEASE = 150

os.makedirs(DATASET_DIR, exist_ok=True)

# (min, max) ranges per disease. They deliberately overlap.
PROFILES = {
    "malaria":         {"temp": (25, 35), "hum": (65, 95), "rain": (120, 300), "wind": (0, 25)},
    "dengue":          {"temp": (26, 36), "hum": (70, 95), "rain": (100, 280), "wind": (0, 25)},
    "cholera":         {"temp": (24, 38), "hum": (60, 95), "rain": (150, 300), "wind": (0, 25)},
    "leptospirosis":   {"temp": (24, 34), "hum": (75, 98), "rain": (150, 300), "wind": (0, 25)},
    "influenza":       {"temp": (2, 16),  "hum": (20, 60), "rain": (0, 60),    "wind": (0, 25)},
    "pneumonia":       {"temp": (0, 14),  "hum": (30, 70), "rain": (0, 80),    "wind": (0, 25)},
    "respiratory":     {"temp": (5, 20),  "hum": (20, 55), "rain": (0, 60),    "wind": (8, 28)},
    "typhoid":         {"temp": (22, 36), "hum": (55, 90), "rain": (120, 280), "wind": (0, 25)},
    "hepatitis":       {"temp": (20, 34), "hum": (50, 90), "rain": (100, 250), "wind": (0, 25)},
    "diarrhea":        {"temp": (22, 38), "hum": (50, 90), "rain": (130, 300), "wind": (0, 25)},
    "gastroenteritis": {"temp": (28, 42), "hum": (30, 70), "rain": (0, 120),   "wind": (0, 25)},
    "zika":            {"temp": (25, 35), "hum": (75, 98), "rain": (60, 200),  "wind": (0, 25)},
    "encephalitis":    {"temp": (22, 32), "hum": (70, 95), "rain": (80, 220),  "wind": (0, 25)},
    "fungal":          {"temp": (20, 32), "hum": (80, 99), "rain": (40, 160),  "wind": (0, 25)},
    "dysentery":       {"temp": (22, 38), "hum": (40, 80), "rain": (0, 150),   "wind": (0, 25)},
    "lyme":            {"temp": (8, 24),  "hum": (55, 85), "rain": (50, 160),  "wind": (0, 25)},
    "covid19":         {"temp": (5, 40),  "hum": (20, 95), "rain": (0, 300),   "wind": (0, 25)},
}

NAMES = {
    "malaria": ["Malaria"],
    "dengue": ["Dengue fever", "Dengue"],
    "cholera": ["Cholera"],
    "leptospirosis": ["Leptospirosis"],
    "influenza": ["Influenza", "Flu"],
    "pneumonia": ["Pneumonia"],
    "respiratory": ["Respiratory infection", "Respiratory illness"],
    "typhoid": ["Typhoid fever", "Typhoid"],
    "hepatitis": ["Hepatitis A", "Hepatitis"],
    "diarrhea": ["Diarrheal disease", "Diarrhea"],
    "gastroenteritis": ["Gastroenteritis"],
    "zika": ["Zika virus", "Zika"],
    "encephalitis": ["Encephalitis"],
    "fungal": ["Fungal infection"],
    "dysentery": ["Dysentery"],
    "lyme": ["Lyme disease"],
    "covid19": ["COVID-19"],
}

CAUSES = {
    "malaria": ["after heavy rainfall", "following stagnant water pooling", "during the warm humid season"],
    "dengue": ["after monsoon rains", "in warm humid weather", "following water logging"],
    "cholera": ["after contaminated water supply", "following cyclone flooding", "amid poor sanitation"],
    "leptospirosis": ["after heavy rainfall and flooding", "following coastal waterlogging", "after floodwater exposure"],
    "influenza": ["during the cold dry winter", "in crowded shelters", "as temperatures drop"],
    "pneumonia": ["during a harsh cold wave", "among the elderly in cold weather", "as winter deepens"],
    "respiratory": ["as wildfire smoke spreads", "amid poor air quality", "with a sudden temperature drop"],
    "typhoid": ["after floods damage water pipelines", "following contaminated drinking water", "in flood-affected areas"],
    "hepatitis": ["linked to poor sanitation", "after sewage contamination", "following unsafe water use"],
    "diarrhea": ["after extreme rainfall", "following monsoon flooding", "amid unsafe drinking water"],
    "gastroenteritis": ["during a severe heatwave", "after contaminated water use", "amid extreme heat"],
    "zika": ["in warm humid climate", "after Aedes mosquito spread", "during the warm wet season"],
    "encephalitis": ["after the mosquito breeding season", "following a warm spring", "near rice paddies"],
    "fungal": ["amid damp warm conditions", "due to high humidity", "after prolonged wet weather"],
    "dysentery": ["in an overcrowded camp", "after sanitation failure", "amid scarce clean water"],
    "lyme": ["in tick-prone forest regions", "due to warmer spring temperatures", "after hikers visit wooded areas"],
    "covid19": ["as a new variant spreads", "across multiple countries", "after large gatherings"],
}

PLACES = ["coastal districts", "urban slums", "rural villages", "flood-hit towns",
          "refugee camps", "tropical regions", "the capital region", "riverside settlements"]
VERBS = ["surge", "rise sharply", "climb", "spike"]
TEMPLATES = [
    "{d} cases {verb} in {place} {cause}",
    "Health officials report {d} outbreak in {place} {cause}",
    "{d} alert issued for {place} {cause}",
    "Hospitals treat growing number of {d} patients in {place} {cause}",
    "Residents of {place} warned about {d} {cause}",
]

# Keywords used to label live WHO headlines (unmatched headlines are dropped)
KEYWORDS = {
    "malaria": ["malaria"], "dengue": ["dengue"], "cholera": ["cholera"],
    "leptospirosis": ["leptospir"], "influenza": ["influenza", " flu"],
    "pneumonia": ["pneumonia"], "respiratory": ["respiratory"],
    "typhoid": ["typhoid"], "hepatitis": ["hepatitis"], "diarrhea": ["diarrh"],
    "gastroenteritis": ["gastroenteritis"], "zika": ["zika"],
    "encephalitis": ["encephalitis"], "fungal": ["fungal"],
    "dysentery": ["dysentery"], "lyme": ["lyme"], "covid19": ["covid"],
}


def make_headline(rng, disease):
    place = rng.choice(PLACES)
    cause = rng.choice(CAUSES[disease])
    if rng.random() < 0.15:  # ambiguous headline without a disease name
        return f"Unusual rise in illness reported in {place} {cause}"
    return rng.choice(TEMPLATES).format(
        d=rng.choice(NAMES[disease]), verb=rng.choice(VERBS), place=place, cause=cause)


def scrape_who_headlines(limit=30):
    """Best-effort live scrape of WHO headlines, labelled by keyword."""
    found = []
    try:
        response = requests.get("https://www.who.int/news-room/releases",
                                headers={"User-Agent": "Mozilla/5.0"}, timeout=10)
        if response.status_code != 200:
            return found
        soup = BeautifulSoup(response.text, "html.parser")
        for tag in soup.find_all("a"):
            text = tag.get_text(strip=True)
            if len(text) < 25:
                continue
            lowered = f" {text.lower()}"
            for disease, words in KEYWORDS.items():
                if any(w in lowered for w in words):
                    found.append((text, disease))
                    break
            if len(found) >= limit:
                break
    except Exception as exc:  # network errors, parsing errors, etc.
        print(f"[WARN] Live scraping failed ({exc}); using generated headlines only.")
    return found


def scrape_news_data(rng, live=True):
    print("[INFO] Building news data...")
    now = datetime.now()
    rows = []
    for disease in PROFILES:
        for _ in range(NEWS_PER_DISEASE):
            rows.append({"news_text": make_headline(rng, disease), "disease_label": disease,
                         "timestamp": now - timedelta(days=rng.randint(0, 365)),
                         "source": "generated_news"})
    if live:
        for text, disease in scrape_who_headlines():
            rows.append({"news_text": text, "disease_label": disease,
                         "timestamp": now, "source": "who_live"})
    df = pd.DataFrame(rows)
    path = os.path.join(DATASET_DIR, "news_data.csv")
    df.to_csv(path, index=False)
    print(f"[INFO] Saved {len(df)} news records to {path}")
    return df


def scrape_climate_data(nprng, rng):
    print("[INFO] Generating climate data...")
    now = datetime.now()
    rows = []
    for disease, p in PROFILES.items():
        for _ in range(CLIMATE_PER_DISEASE):
            rows.append({
                "temperature": round(nprng.uniform(*p["temp"]), 2),
                "humidity": round(nprng.uniform(*p["hum"]), 2),
                "rainfall": round(nprng.uniform(*p["rain"]), 2),
                "wind_speed": round(nprng.uniform(*p["wind"]), 2),
                "disease_label": disease,
                "date": now - timedelta(days=rng.randint(0, 365)),
            })
    df = pd.DataFrame(rows)
    path = os.path.join(DATASET_DIR, "climate_data.csv")
    df.to_csv(path, index=False)
    print(f"[INFO] Saved {len(df)} climate records to {path}")
    return df


def create_historical_outbreaks(rng):
    print("[INFO] Creating historical outbreak data...")
    rows = []
    for disease in PROFILES:
        for _ in range(rng.randint(5, 15)):
            rows.append({
                "disease": disease,
                "region": rng.choice(["Asia", "Africa", "Europe", "Americas", "Oceania"]),
                "year": rng.randint(2015, 2025),
                "cases_reported": rng.randint(50, 50000),
                "deaths": rng.randint(0, 2000),
                "outbreak_severity": rng.choice(["low", "medium", "high"]),
            })
    df = pd.DataFrame(rows)
    path = os.path.join(DATASET_DIR, "historical_outbreaks.csv")
    df.to_csv(path, index=False)
    print(f"[INFO] Saved {len(df)} historical records to {path}")
    return df


def build_combined_dataset(live=True):
    """Pair each headline with a unique climate row of the same disease; the
    remaining climate rows become text-less samples so the model also works
    when the user provides no news text."""
    rng = random.Random(SEED)
    nprng = np.random.default_rng(SEED)

    news_df = scrape_news_data(rng, live=live)
    climate_df = scrape_climate_data(nprng, rng)
    create_historical_outbreaks(rng)

    print("[INFO] Building combined dataset...")
    cols = ["temperature", "humidity", "rainfall", "wind_speed"]
    rows = []
    for label, clim in climate_df.groupby("disease_label"):
        clim = clim.sample(frac=1, random_state=SEED).reset_index(drop=True)
        news = news_df[news_df["disease_label"] == label].reset_index(drop=True)
        paired = min(len(news), len(clim))
        for i in range(paired):
            rows.append({"news_text": news.loc[i, "news_text"],
                         **{c: clim.loc[i, c] for c in cols}, "disease_label": label})
        for i in range(paired, len(clim)):
            rows.append({"news_text": "", **{c: clim.loc[i, c] for c in cols},
                         "disease_label": label})

    combined = pd.DataFrame(rows).sample(frac=1, random_state=SEED).reset_index(drop=True)
    path = os.path.join(DATASET_DIR, "combined_dataset.csv")
    combined.to_csv(path, index=False)
    print(f"[INFO] Combined dataset saved: {len(combined)} records -> {path}")
    return combined


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Collect and build the datasets.")
    parser.add_argument("--offline", action="store_true", help="skip live WHO scraping")
    args = parser.parse_args()
    build_combined_dataset(live=not args.offline)
    print("\n[DONE] Data collection complete.")
