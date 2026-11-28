# CleanLoop Model Cards & Validation Notes

All telemetry-driven models below were trained and evaluated on **seeded simulated sensor data (`seed=42`)** parameterized by documented Delhi municipal assumptions. Real-world deployment requires a 14-day shadow calibration period against physical ultrasonic fill sensors, MQ-135/MQ-4 gas probes, and weighbridge logs.

## 1. Bin Overflow Predictor (Temporal Neural Net vs Gradient Boosting vs Baseline)
- **Task**: Forecast bin fill level (%) 6 hours ahead and overflow probability (`>= 80%`) at 6h and 24h horizons.
- **Validation**: Strict chronological split (60% train / 20% val / 20% test; zero random shuffling). All lag and rolling features are strictly causal.
- **Limits**: Validated on simulated telemetry; unmodeled civic strikes, road blockages, or sudden bulk dumping outside festival flags can increase tail error beyond the reported ±1.28 SD band.

## 2. Mamdani Fuzzy Inference System (Collection Priority)
- **Architecture**: 5 fuzzified inputs (fill %, fill rate %/hr, gas ppm, hours since collection, sensitive-site distance m) with triangular/trapezoidal membership functions, 14 human-readable IF-THEN rules, min-max implication/aggregation, and centroid defuzzification (0–100).
- **Strengths**: 100% transparent, zero black-box opacity, easily audited by municipal sanitation officers.

## 3. Hotspot & Behaviour Clustering (K-Means + PCA + DBSCAN)
- **Features**: Fill level, fill rate, gas concentration, collection interval, wet-waste share, inverse proximity to sensitive sites.
- **Selection**: Optimal `k=4` chosen via Elbow inertia and Silhouette analysis; projected to 2D via SVD-PCA; spatial hotspots detected via DBSCAN (`eps=0.016 deg`, `min_pts=4`).

## 4. Genetic Algorithm CVRP Route Optimizer
- **Formulation**: Capacitated VRP with fuzzy priority weights; chromosome = ordered stop permutation; Order Crossover (OX), swap mutation, tournament selection, elitism.
- **Benchmarks**: Compared against Fixed Schedule, Nearest-Neighbour heuristic, and Google OR-Tools Guided Local Search (GLS) CVRP solver.

## 5. Waste Image Classifier (TrashNet / TACO -> India SWM Rules 2026)
- **Public Datasets**: TrashNet (2,527 images, MIT License) and TACO (1,500 images, 4,787 annotations, MIT License), mapped to India's 4-stream SWM Rules 2026 (Wet/Green, Dry/Blue, Sanitary/Red, Special Care/Black).
- **Guardrail**: Predictions below 65% confidence trigger an explicit **"Unsure — ask a human"** state rather than guessing.
