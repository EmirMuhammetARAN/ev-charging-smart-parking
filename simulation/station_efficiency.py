"""Estimate how much a wait alert could improve the use of a charging station.

    python simulation/station_efficiency.py [--save results/station_efficiency.csv]

Cars arrive at random, charge, and then block the charger for a while. A driver who would have to
queue longer than PATIENCE leaves. The alert is modeled only as a shorter blocking time.
How strongly drivers react to an alert is not known, so it is an input here and not a result.
"""

import argparse
import csv
import heapq
import itertools
from pathlib import Path

import numpy as np

CHARGERS = (2, 4, 8)
LOADS = (0.7, 1.0, 1.3)  # demand relative to what the station can serve without alerts
CHARGE_MINUTES = (30, 45, 60)
REDUCTIONS = (0.25, 0.50, 0.75, 1.00)  # share of the blocking time that the alert removes
BLOCKING_MINUTES = (20, 35)  # assumed in the project proposal
PATIENCE = 30
DAYS = 200
SEED = 42


def simulate(arrivals, charge, blocking, chargers):
    """Return the served cars per day and the mean queueing time of the served cars in minutes."""
    free_at = [0.0] * chargers
    waits = []
    for arrival, charging, blocked in zip(arrivals, charge, blocking):
        start = max(arrival, free_at[0])
        if start - arrival > PATIENCE:
            continue
        heapq.heapreplace(free_at, start + charging + blocked)
        waits.append(start - arrival)
    return len(waits) / DAYS, float(np.mean(waits))


def run_scenario(chargers, load, minutes, seed):
    """Compare every alert strength with the same cars, so only the blocking time differs."""
    rng = np.random.default_rng(seed)
    per_minute = load * chargers / (minutes + np.mean(BLOCKING_MINUTES))
    count = rng.poisson(per_minute * DAYS * 24 * 60)
    arrivals = np.sort(rng.uniform(0, DAYS * 24 * 60, count))
    charge = minutes * rng.uniform(0.7, 1.3, count)
    blocking = rng.uniform(*BLOCKING_MINUTES, count)

    served, wait = simulate(arrivals, charge, blocking, chargers)
    for reduction in REDUCTIONS:
        new_served, new_wait = simulate(arrivals, charge, blocking * (1 - reduction), chargers)
        yield {
            "chargers": chargers,
            "load": load,
            "charge_minutes": minutes,
            "blocking_reduction": reduction,
            "served_per_day": round(served, 1),
            "served_per_day_alert": round(new_served, 1),
            "served_gain_percent": round(100 * (new_served / served - 1), 1),
            "queue_minutes": round(wait, 1),
            "queue_minutes_alert": round(new_wait, 1),
        }


def main():
    parser = argparse.ArgumentParser(description="Simulate the effect of wait alerts on a charging station")
    parser.add_argument("--save", type=Path, help="write every scenario to this CSV file")
    args = parser.parse_args()

    stations = itertools.product(CHARGERS, LOADS, CHARGE_MINUTES)
    rows = [row for i, station in enumerate(stations) for row in run_scenario(*station, seed=SEED + i)]

    print(f"{len(rows)} scenarios, {DAYS} days each. Gain in served cars: mean (lowest to highest)\n")
    print("Blocking time removed | " + " | ".join(f"load {load:.0%}" for load in LOADS))
    for reduction in REDUCTIONS:
        cells = []
        for load in LOADS:
            gains = [r["served_gain_percent"] for r in rows if r["blocking_reduction"] == reduction and r["load"] == load]
            cells.append(f"{np.mean(gains):.0f}% ({min(gains):.0f} to {max(gains):.0f})")
        print(f"{reduction:>21.0%} | " + " | ".join(cells))

    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        with open(args.save, "w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
