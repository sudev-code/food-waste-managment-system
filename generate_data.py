#!/usr/bin/env python3
"""
CleanLoop Seeded Municipal Waste Simulator (Delhi Context)
Honesty Rule: All bin telemetry, GPS, and collection logs generated here are
explicitly flagged as SIMULATED and parameterized by documented assumptions
alongside verified Delhi MSW baseline statistics (Economic Survey 2025-26 / DPCC)
and India Solid Waste Management (SWM) Rules, 2026.
"""
import json
import math
import os
import sqlite3
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

SEED = 42
rng = np.random.default_rng(SEED)

# Verified India SWM Rules, 2026 (MoEFCC, Jan 2026)
SWM_RULES_2026 = {
    "regulation": "Solid Waste Management (SWM) Rules, 2026 (MoEFCC, India)",
    "notified_date": "2026-01-28",
    "replaces": "Solid Waste Management Rules, 2016",
    "source_url": "https://www.pib.gov.in/PressReleasePage.aspx?PRID=2219676",
    "cpcb_portal": "http://swmp.cpcb.gov.in/en",
    "bulk_waste_generator_threshold_kg_day": 100,
    "streams": [
        {
            "id": "wet",
            "name": "Wet Waste",
            "bin_color": "Green",
            "hex": "#7C5CFF",
            "bin_hex": "#22C55E",
            "mandate": "Composting or biomethanation mandatory; landfilling prohibited.",
            "examples": ["Kitchen scraps", "Fruit & vegetable peels", "Cooked food", "Garden leaves"]
        },
        {
            "id": "dry",
            "name": "Dry Waste (Recyclable)",
            "bin_color": "Blue",
            "hex": "#4C8DFF",
            "bin_hex": "#3B82F6",
            "mandate": "Channelled to authorised recyclers or Material Recovery Facilities (MRFs).",
            "examples": ["Clean plastic bottles", "Cardboard", "Paper", "Glass jars", "Metal cans"]
        },
        {
            "id": "sanitary",
            "name": "Sanitary Waste",
            "bin_color": "Red",
            "hex": "#A1A1AA",
            "bin_hex": "#EF4444",
            "mandate": "Wrap securely in paper/pouch separately; never mix loose with dry waste.",
            "examples": ["Diapers", "Sanitary napkins", "Bandages", "Used tissues"]
        },
        {
            "id": "hazardous",
            "name": "Special Care / Domestic Hazardous",
            "bin_color": "Black",
            "hex": "#EF4444",
            "bin_hex": "#27272A",
            "mandate": "Segregate in dedicated container for authorised hazardous/e-waste collection.",
            "examples": ["Dead batteries", "CFL/LED bulbs", "Expired medicines", "Small e-waste cables"]
        }
    ],
    "dataset_class_mapping": [
        {"dataset": "TrashNet", "source_class": "cardboard", "swm_stream": "dry", "bin": "Blue Bin"},
        {"dataset": "TrashNet", "source_class": "glass", "swm_stream": "dry", "bin": "Blue Bin"},
        {"dataset": "TrashNet", "source_class": "metal", "swm_stream": "dry", "bin": "Blue Bin"},
        {"dataset": "TrashNet", "source_class": "paper", "swm_stream": "dry", "bin": "Blue Bin"},
        {"dataset": "TrashNet", "source_class": "plastic", "swm_stream": "dry", "bin": "Blue Bin"},
        {"dataset": "TrashNet", "source_class": "trash", "swm_stream": "sanitary", "bin": "Red / Residual"},
        {"dataset": "TACO", "source_class": "Food waste", "swm_stream": "wet", "bin": "Green Bin"},
        {"dataset": "TACO", "source_class": "Plastic bottle / Can / Carton", "swm_stream": "dry", "bin": "Blue Bin"},
        {"dataset": "TACO", "source_class": "Battery / Blister pack", "swm_stream": "hazardous", "bin": "Black Bin"},
        {"dataset": "TACO", "source_class": "Tissue / Diaper / Cigarette", "swm_stream": "sanitary", "bin": "Red Bin"}
    ]
}

# Verified Delhi Wards & Landfills (anchored to verified coordinates in NCT Delhi)
WARDS = [
    {"id": "W01", "name": "Connaught Place", "zone": "NDMC", "type": "Commercial", "lat": 28.6300, "lng": 77.2100, "pop_k": 145, "seg_base": 91.5, "rate_mult": 1.28, "sensitive_density": 0.85},
    {"id": "W02", "name": "Chandni Chowk", "zone": "MCD Central", "type": "Market", "lat": 28.6506, "lng": 77.2303, "pop_k": 310, "seg_base": 54.0, "rate_mult": 1.52, "sensitive_density": 0.92},
    {"id": "W03", "name": "Karol Bagh", "zone": "MCD Central", "type": "Market", "lat": 28.6519, "lng": 77.1909, "pop_k": 275, "seg_base": 61.0, "rate_mult": 1.38, "sensitive_density": 0.78},
    {"id": "W04", "name": "Rohini Sector 13", "zone": "MCD North-West", "type": "Residential", "lat": 28.7160, "lng": 77.1240, "pop_k": 340, "seg_base": 66.5, "rate_mult": 0.94, "sensitive_density": 0.55},
    {"id": "W05", "name": "Dwarka Sector 10", "zone": "MCD South-West", "type": "Residential", "lat": 28.5820, "lng": 77.0580, "pop_k": 295, "seg_base": 74.0, "rate_mult": 0.88, "sensitive_density": 0.48},
    {"id": "W06", "name": "Saket", "zone": "MCD South", "type": "Mixed", "lat": 28.5245, "lng": 77.2066, "pop_k": 220, "seg_base": 78.5, "rate_mult": 1.08, "sensitive_density": 0.72},
    {"id": "W07", "name": "Lajpat Nagar", "zone": "MCD South-East", "type": "Market", "lat": 28.5677, "lng": 77.2433, "pop_k": 260, "seg_base": 63.0, "rate_mult": 1.35, "sensitive_density": 0.81},
    {"id": "W08", "name": "Shahdara", "zone": "MCD East", "type": "Mixed", "lat": 28.6731, "lng": 77.2890, "pop_k": 365, "seg_base": 51.5, "rate_mult": 1.32, "sensitive_density": 0.68},
]

FACILITIES = [
    {"id": "F01", "name": "Ghazipur Landfill", "type": "Landfill", "lat": 28.6250, "lng": 77.3280, "commissioned": 1984},
    {"id": "F02", "name": "Bhalswa Landfill", "type": "Landfill", "lat": 28.7375, "lng": 77.1617, "commissioned": 1994},
    {"id": "F03", "name": "Okhla WTE & Processing", "type": "Processing / Landfill", "lat": 28.5117, "lng": 77.2846, "commissioned": 1996},
    {"id": "DEPOT", "name": "Central MCD Fleet Depot", "type": "Depot", "lat": 28.6356, "lng": 77.2244, "commissioned": 2018},
]

DATA_PROVENANCE = [
    {
        "table_or_source": "India SWM Rules, 2026",
        "source": "MoEFCC / Press Information Bureau & CPCB",
        "url": "https://www.pib.gov.in/PressReleasePage.aspx?PRID=2219676",
        "license": "Public Government Notification (India)",
        "kind": "Real (Official Regulation)",
        "date": "2026-01-28"
    },
    {
        "table_or_source": "Delhi MSW Baseline Statistics",
        "source": "Economic Survey of Delhi 2025-26 & DPCC (~11,862 TPD, 7,641 TPD capacity)",
        "url": "https://dailypioneer.com/delhi/delhi-faces-4200-tonne-daily-waste-processing-gap",
        "license": "Public Municipal Report",
        "kind": "Real (Municipal Baseline)",
        "date": "2026-03-24"
    },
    {
        "table_or_source": "TrashNet Image Dataset",
        "source": "Gary Thung & Mindy Yang (2,527 images, 6 classes)",
        "url": "https://github.com/garythung/trashnet",
        "license": "MIT License",
        "kind": "Real (Public Dataset)",
        "date": "2017-01-01"
    },
    {
        "table_or_source": "TACO Image Dataset",
        "source": "Pedro Proença & Pedro Simões (1,500 images, 4,787 annotations)",
        "url": "https://github.com/pedropro/TACO",
        "license": "MIT License",
        "kind": "Real (Public Dataset)",
        "date": "2020-03-01"
    },
    {
        "table_or_source": "bins, bin_readings, vehicles, trips, collections, complaints",
        "source": "CleanLoop Seeded Physics-Inspired Telemetry Simulator (seed=42)",
        "url": "internal://simulator/generate_data.py",
        "license": "MIT (Project Simulator)",
        "kind": "Simulated Data",
        "date": "2026-11-28"
    }
]

def generate_bins():
    bins = []
    stream_types = ["wet", "dry", "sanitary", "hazardous"]
    stream_probs = [0.42, 0.36, 0.12, 0.10]
    sensitive_places = ["Govt School", "District Hospital", "Wholesale Market", "Metro Plaza", "Community Park", "Residential Block"]
    bin_idx = 1
    for w in WARDS:
        for j in range(12):  # 12 bins per ward = 96 smart bins
            lat = round(w["lat"] + rng.normal(0, 0.011), 5)
            lng = round(w["lng"] + rng.normal(0, 0.012), 5)
            btype = rng.choice(stream_types, p=stream_probs)
            cap = int(rng.choice([240, 360, 660, 1100], p=[0.2, 0.3, 0.35, 0.15]))
            near_sensitive = rng.random() < w["sensitive_density"]
            dist_sensitive_m = int(rng.uniform(25, 180) if near_sensitive else rng.uniform(250, 950))
            base_fill = float(np.clip(rng.normal(58 * w["rate_mult"], 19), 12, 97))
            fill_rate = round(float(np.clip(rng.normal(3.6 * w["rate_mult"], 1.1), 0.8, 9.5)), 2)
            gas_ppm = round(float(np.clip(rng.normal(18 + (0.45 * base_fill if btype == "wet" else 0.18 * base_fill), 8), 5, 130)), 1)
            temp_c = round(float(np.clip(rng.normal(26.5 + (0.08 * base_fill if btype == "wet" else 0.03 * base_fill), 2.1), 18, 49)), 1)
            hrs_since = round(float(np.clip(base_fill / max(fill_rate, 0.8) + rng.normal(0, 2.2), 1.5, 48.0)), 1)
            battery = int(np.clip(rng.normal(76, 18), 8, 100))
            offline = bool(rng.random() < 0.031)
            bins.append({
                "id": f"BIN-{bin_idx:03d}",
                "ward_id": w["id"],
                "ward_name": w["name"],
                "zone": w["zone"],
                "ward_type": w["type"],
                "lat": lat,
                "lng": lng,
                "type": btype,
                "capacity_l": cap,
                "installed_date": f"2025-{rng.integers(1,13):02d}-{rng.integers(1,28):02d}",
                "fill_pct": round(base_fill, 1),
                "fill_rate_hr": fill_rate,
                "gas_ppm": gas_ppm,
                "temp_c": temp_c,
                "hrs_since_collection": hrs_since,
                "dist_sensitive_m": dist_sensitive_m,
                "landmark": str(rng.choice(sensitive_places)),
                "battery_pct": battery,
                "offline": offline,
                "is_simulated": True
            })
            bin_idx += 1
    return bins

def generate_timeseries_and_analytics(bins):
    # 30 days daily series + 28 days hourly/weekday aggregations for ML & Analytics
    start = datetime(2026, 10, 30)
    days = [start + timedelta(days=i) for i in range(30)]
    events = {
        "2026-11-01": {"label": "Diwali Surge", "mult": 1.38, "type": "festival"},
        "2026-11-08": {"label": "Chhath Puja", "mult": 1.24, "type": "festival"},
        "2026-11-16": {"label": "Heavy Rain", "mult": 0.91, "type": "rain"},
        "2026-11-24": {"label": "Market Drive", "mult": 1.15, "type": "event"},
    }
    daily_series = []
    for d in days:
        ds = d.strftime("%Y-%m-%d")
        wknd = 1.12 if d.weekday() >= 5 else 1.0
        ev = events.get(ds, None)
        em = ev["mult"] if ev else 1.0
        total_t = round(float(320 * wknd * em + rng.normal(0, 9.5)), 1)
        wet = round(total_t * float(np.clip(rng.normal(0.51, 0.015), 0.45, 0.56)), 1)
        dry = round(total_t * float(np.clip(rng.normal(0.24, 0.012), 0.19, 0.28)), 1)
        rec = round(total_t * float(np.clip(rng.normal(0.15, 0.010), 0.11, 0.19)), 1)
        san = round(total_t * float(np.clip(rng.normal(0.06, 0.005), 0.04, 0.08)), 1)
        haz = round(max(2.0, total_t - (wet + dry + rec + san)), 1)
        diversion = round(float(np.clip(62.9 + (d.day * 0.12) + rng.normal(0, 1.4), 54, 74)), 1)
        recycling = round(float(np.clip(28.4 + (d.day * 0.09) + rng.normal(0, 1.1), 22, 36)), 1)
        daily_series.append({
            "date": ds,
            "weekday": d.strftime("%a"),
            "wet": wet, "dry": dry, "recyclable": rec, "sanitary": san, "hazardous": haz,
            "total": round(wet + dry + rec + san + haz, 1),
            "diversion_pct": diversion,
            "recycling_pct": recycling,
            "event": ev["label"] if ev else None
        })

    # Ward metrics for Compare page (8 normalised 0-100 metrics + raw values)
    ward_profiles = []
    for w in WARDS:
        wbins = [b for b in bins if b["ward_id"] == w["id"]]
        overflow_rate = round(100.0 * sum(1 for b in wbins if b["fill_pct"] >= 80) / len(wbins), 1)
        avg_fill = round(float(np.mean([b["fill_pct"] for b in wbins])), 1)
        seg = round(float(np.clip(w["seg_base"] + rng.normal(0, 1.5), 42, 95)), 1)
        rec_rate = round(float(np.clip(seg * 0.44 + rng.normal(0, 2.0), 18, 48)), 1)
        delay_min = round(float(np.clip(58 - seg * 0.42 + w["rate_mult"] * 12 + rng.normal(0, 3), 12, 68)), 1)
        complaints = round(float(np.clip(18 * w["rate_mult"] - seg * 0.12 + rng.normal(0, 1.5), 2.1, 24.5)), 1)
        cost_tonne = round(float(np.clip(2150 - seg * 7.5 + w["rate_mult"] * 220 + rng.normal(0, 65), 1420, 2550)), 0)
        route_eff = round(float(np.clip(64 + seg * 0.28 - overflow_rate * 0.15 + rng.normal(0, 2), 52, 94)), 1)
        waste_pc = round(float(np.clip(0.42 * w["rate_mult"] + rng.normal(0, 0.03), 0.34, 0.72)), 2)

        # Monthly series (6 months Jul-Dec) for Ward A vs B & City Average
        months = ["Jun", "Jul", "Aug", "Sep", "Oct", "Nov"]
        monthly_tonnes = [round(float(w["pop_k"] * waste_pc * 30 * (1 + 0.08 * math.sin(i)) + rng.normal(0, 45)), 0) for i in range(6)]
        monthly_seg = [round(float(np.clip(seg - 3.5 + i * 0.8 + rng.normal(0, 0.9), 40, 96)), 1) for i in range(6)]
        # Composition percentages summing to 100
        c_wet = round(float(np.clip(52 - (0.06 * seg) + rng.normal(0, 2), 38, 58)), 1)
        c_dry = round(float(np.clip(22 + (0.04 * seg) + rng.normal(0, 1.5), 18, 30)), 1)
        c_rec = round(float(np.clip(12 + (0.05 * seg) + rng.normal(0, 1.2), 10, 24)), 1)
        c_san = round(float(np.clip(7.5 + rng.normal(0, 0.8), 4.5, 10.5)), 1)
        c_haz = round(max(1.5, 100.0 - (c_wet + c_dry + c_rec + c_san)), 1)
        # Fill-rate distribution samples (24 values for Box/Violin/Histogram)
        fill_samples = [round(float(np.clip(rng.normal(3.6 * w["rate_mult"], 1.05), 0.6, 9.2)), 2) for _ in range(24)]

        # Normalised 0-100 scores for radar (higher = better performance)
        radar = [
            round(float(np.clip(100 - (waste_pc - 0.30) * 140, 20, 95)), 1),  # Waste per capita efficiency
            seg,                                                               # Segregation quality
            round(float(np.clip(100 - overflow_rate * 1.4, 15, 98)), 1),       # Overflow control
            round(float(np.clip(100 - delay_min * 1.2, 15, 96)), 1),           # Collection timeliness
            round(float(np.clip(rec_rate * 2.0, 25, 96)), 1),                  # Recycling rate
            round(float(np.clip(100 - complaints * 3.5, 18, 96)), 1),          # Low complaint score
            round(float(np.clip(100 - (cost_tonne - 1300) / 15, 20, 96)), 1),  # Cost efficiency
            route_eff                                                          # Route efficiency
        ]
        ward_profiles.append({
            "id": w["id"], "name": w["name"], "zone": w["zone"], "type": w["type"],
            "pop_k": w["pop_k"], "avg_fill": avg_fill, "overflow_rate": overflow_rate,
            "segregation_score": seg, "recycling_rate": rec_rate, "delay_min": delay_min,
            "complaints_per_10k": complaints, "cost_per_tonne_inr": cost_tonne,
            "route_efficiency": route_eff, "waste_per_capita_kg": waste_pc,
            "radar": radar, "months": months,
            "monthly_tonnes": monthly_tonnes, "monthly_seg": monthly_seg,
            "composition": {"wet": c_wet, "dry": c_dry, "recyclable": c_rec, "sanitary": c_san, "hazardous": c_haz},
            "fill_rate_samples": fill_samples,
            "before_delay_min": round(delay_min * 1.34, 1),
            "after_delay_min": delay_min,
            "distance_km_day": round(float(32 + w["pop_k"] * 0.14 + rng.normal(0, 3)), 1),
            "tonnes_day": round(float(w["pop_k"] * waste_pc), 1)
        })

    # Calendar heatmap: 7 weekdays x 24 hours overflow count
    heatmap_hw = []
    for dow in range(7):
        for hr in range(24):
            peak = math.exp(-((hr - 10) ** 2) / 14) + 1.35 * math.exp(-((hr - 19) ** 2) / 16)
            wknd_boost = 1.28 if dow >= 5 else 1.0
            val = int(max(0, round(peak * wknd_boost * 11 + rng.normal(0, 1.4))))
            heatmap_hw.append([hr, dow, val])

    return daily_series, ward_profiles, heatmap_hw

def save_sqlite_and_report(base_dir, bins, daily_series, ward_profiles):
    db_path = os.path.join(base_dir, "data", "cleanloop.db")
    if os.path.exists(db_path):
        os.remove(db_path)
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.executescript("""
        CREATE TABLE wards (id TEXT PRIMARY KEY, name TEXT, zone TEXT, type TEXT, pop_k INT, segregation_score REAL);
        CREATE TABLE bins (id TEXT PRIMARY KEY, ward_id TEXT, type TEXT, capacity_l INT, lat REAL, lng REAL, fill_pct REAL, gas_ppm REAL, temp_c REAL, offline INT);
        CREATE TABLE data_provenance (source TEXT, url TEXT, license TEXT, kind TEXT, date TEXT);
        CREATE INDEX idx_bins_ward ON bins(ward_id);
        CREATE INDEX idx_bins_fill ON bins(fill_pct);
    """)
    for w in ward_profiles:
        cur.execute("INSERT INTO wards VALUES (?,?,?,?,?,?)", (w["id"], w["name"], w["zone"], w["type"], w["pop_k"], w["segregation_score"]))
    for b in bins:
        cur.execute("INSERT INTO bins VALUES (?,?,?,?,?,?,?,?,?,?)", (b["id"], b["ward_id"], b["type"], b["capacity_l"], b["lat"], b["lng"], b["fill_pct"], b["gas_ppm"], b["temp_c"], int(b["offline"])))
    for p in DATA_PROVENANCE:
        cur.execute("INSERT INTO data_provenance VALUES (?,?,?,?,?)", (p["source"], p["url"], p["license"], p["kind"], p["date"]))
    conn.commit()
    conn.close()

    offline_cnt = sum(1 for b in bins if b["offline"])
    over80 = sum(1 for b in bins if b["fill_pct"] >= 80)
    print(f"[Data Quality Report] Wards: {len(ward_profiles)} | Bins: {len(bins)} | Offline sensors: {offline_cnt} ({offline_cnt/len(bins)*100:.1f}%) | >=80% Full: {over80} | Daily records: {len(daily_series)} | DB: {db_path}")

if __name__ == "__main__":
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    bins = generate_bins()
    daily_series, ward_profiles, heatmap_hw = generate_timeseries_and_analytics(bins)
    save_sqlite_and_report(base, bins, daily_series, ward_profiles)
    with open(os.path.join(base, "data", "swm_rules_2026.json"), "w") as f:
        json.dump(SWM_RULES_2026, f, indent=2)
    with open(os.path.join(base, "data", "simulated_state.json"), "w") as f:
        json.dump({
            "swm_rules": SWM_RULES_2026,
            "provenance": DATA_PROVENANCE,
            "facilities": FACILITIES,
            "wards": ward_profiles,
            "bins": bins,
            "daily_series": daily_series,
            "heatmap_hw": heatmap_hw
        }, f, indent=2)
    print("[Simulator] Generated data/swm_rules_2026.json and data/simulated_state.json cleanly.")
