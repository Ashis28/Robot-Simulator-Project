import time
import csv
import requests
import os
import matplotlib.pyplot as plt

BASE = "http://localhost:5000"


def get_json(path):
    return requests.get(BASE + path).json()


def post_json(path, payload=None):
    return requests.post(BASE + path, json=(payload or {})).json()


def wait_for_runs_increment(target_increase, timeout=600):
    start = time.time()
    start_runs = get_json("/runs").get("runs_completed_total", 0)
    while time.time() - start < timeout:
        now = get_json("/runs").get("runs_completed_total", 0)
        if now - start_runs >= target_increase:
            return now - start_runs
        time.sleep(0.5)
    raise TimeoutError("Timed out waiting for runs increment")


def run_cycle(speed):
    # Reset counters & sim
    post_json("/reset")
    # Enable moving obstacles at given speed
    post_json("/obstacles/motion", {
        "enabled": True,
        "speed": speed,
        "bounce": True,
        "bounds": {"minX": -45, "maxX": 45, "minZ": -45, "maxZ": 45}
    })
    # Snapshot initial collisions
    c0 = get_json("/collisions").get("count", 0)
    # Wait for 4 runs (autopilot cycles corners automatically)
    wait_for_runs_increment(4, timeout=900)
    c1 = get_json("/collisions").get("count", 0)
    # Disable motion so next speed starts clean (optional)
    post_json("/obstacles/motion", {"enabled": False})
    return max(0, c1 - c0)  # collisions for the 4-goal cycle


def main():
    speeds = [0.02, 0.04, 0.06, 0.08, 0.10]
    rows = []
    for s in speeds:
        print(f"[sweep] speed={s}")
        collisions_cycle = run_cycle(s)
        avg_collisions = collisions_cycle / 4.0  # average per goal
        rows.append({"speed": s, "avg_collisions": avg_collisions})
        print(f" -> avg collisions: {avg_collisions:.2f}")

    # Save CSV
    csv_path = "speed_vs_avg_collisions.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["speed", "avg_collisions"])
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {csv_path}")

    # Plot
    xs = [r["speed"] for r in rows]
    ys = [r["avg_collisions"] for r in rows]
    plt.figure()
    plt.plot(xs, ys, marker="o")
    plt.title("Obstacle speed vs Avg. Collisions (per goal)")
    plt.xlabel("Obstacle speed (sim units)")
    plt.ylabel("Avg collisions")
    plt.grid(True)
    plt.tight_layout()
    out_png = "speed_vs_avg_collisions.png"
    plt.savefig(out_png, dpi=160)
    print(f"Saved {out_png}")


if __name__ == "__main__":
    main()


