import os
import csv
import sys

THETA_FILE  = "thetas.txt"
DATA_FILE   = "data.csv"

# ── Hyperparameters ────────────────────────────────────────────────────────────
LEARNING_RATE = 0.1
EPOCHS        = 1000


# ── Data loading ───────────────────────────────────────────────────────────────

def load_data(path: str) -> tuple[list[float], list[float]]:
    """Read km,price columns from a CSV file."""
    mileages, prices = [], []
    if not os.path.exists(path):
        sys.exit(f"Error: dataset file '{path}' not found.")
    try:
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                mileages.append(float(row["km"]))
                prices.append(float(row["price"]))
    except (KeyError, ValueError) as e:
        sys.exit(f"Error reading dataset: {e}. Expected columns: km, price")
    if len(mileages) < 2:
        sys.exit("Error: dataset must contain at least 2 rows.")
    return mileages, prices


# ── Normalisation ──────────────────────────────────────────────────────────────
# Gradient descent converges poorly when features have very large values (e.g.
# mileages in the hundreds of thousands). We normalise both km and price to
# zero-mean / unit-variance before training, then *denormalise* θ0 and θ1 back
# to the original scale before saving — so predict.py never needs to know.

def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs)

def std(xs: list[float], mu: float) -> float:
    variance = sum((x - mu) ** 2 for x in xs) / len(xs)
    return variance ** 0.5


def normalise(xs: list[float], mu: float, sigma: float) -> list[float]:
    return [(x - mu) / sigma for x in xs]


# ── Hypothesis ─────────────────────────────────────────────────────────────────

def estimate_price(mileage: float, theta0: float, theta1: float) -> float:
    return theta0 + (theta1 * mileage)


# ── Gradient descent ───────────────────────────────────────────────────────────

def gradient_descent(
    mileages: list[float],
    prices:   list[float],
    learning_rate: float,
    epochs: int,
) -> tuple[float, float, list[float]]:
    """
    Run batch gradient descent using the formulas:

        tmpθ0 = α * (1/m) * Σ (estimatePrice(km[i]) - price[i])
        tmpθ1 = α * (1/m) * Σ (estimatePrice(km[i]) - price[i]) * km[i]

    θ0 and θ1 are updated *simultaneously* at each epoch.
    Returns (theta0, theta1, cost_history).
    """
    m = len(mileages)
    theta0, theta1 = 0.0, 0.0
    cost_history = []

    for epoch in range(epochs):
        errors = [estimate_price(mileages[i], theta0, theta1) - prices[i]
                  for i in range(m)]

        tmp_theta0 = learning_rate * (1 / m) * sum(errors)
        tmp_theta1 = learning_rate * (1 / m) * sum(errors[i] * mileages[i]
                                                    for i in range(m))

        # Simultaneous update
        theta0 -= tmp_theta0
        theta1 -= tmp_theta1

        cost = sum(e ** 2 for e in errors) / (2 * m)
        cost_history.append(cost)

        if epoch % 100 == 0 or epoch == epochs - 1:
            print(f"  Epoch {epoch+1:>5}/{epochs}  |  cost = {cost:.6f}"
                  f"  |  θ0 = {theta0:+.5f}  θ1 = {theta1:+.5f}")

    return theta0, theta1, cost_history


# ── Denormalisation ────────────────────────────────────────────────────────────
# The model was trained on normalised values:
#   price_norm = θ0_n + θ1_n * km_norm
# Substituting back km_norm = (km - mu_km) / sigma_km and expanding gives the
# real-scale parameters:
#   θ1 = θ1_n * (sigma_price / sigma_km)
#   θ0 = mu_price + theta0_n * sigma_price - θ1 * mu_km

def denormalise_thetas(
    theta0_n: float, theta1_n: float,
    mu_km: float,    sigma_km: float,
    mu_p:  float,    sigma_p:  float,
) -> tuple[float, float]:
    theta1 = theta1_n * (sigma_p / sigma_km)
    theta0 = mu_p + theta0_n * sigma_p - theta1 * mu_km
    return theta0, theta1


# ── Saving ─────────────────────────────────────────────────────────────────────

def save_thetas(theta0: float, theta1: float) -> None:
    with open(THETA_FILE, "w") as f:
        f.write(f"{theta0},{theta1}")
    print(f"\nSaved to '{THETA_FILE}': θ0={theta0:.6f}, θ1={theta1:.8f}")


# ── Precision report ───────────────────────────────────────────────────────────

def r_squared(
    mileages: list[float], prices: list[float],
    theta0: float, theta1: float
) -> float:
    mean_p = mean(prices)
    ss_res = sum((prices[i] - estimate_price(mileages[i], theta0, theta1)) ** 2
                 for i in range(len(prices)))
    ss_tot = sum((p - mean_p) ** 2 for p in prices)
    return 1 - ss_res / ss_tot if ss_tot != 0 else 0.0


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    print(f"Loading dataset from '{DATA_FILE}'...")
    mileages, prices = load_data(DATA_FILE)
    m = len(mileages)
    print(f"  {m} records loaded.\n")

    # Compute normalisation statistics
    mu_km    = mean(mileages)
    sigma_km = std(mileages, mu_km)
    mu_p     = mean(prices)
    sigma_p  = std(prices, mu_p)

    km_norm = normalise(mileages, mu_km, sigma_km)
    p_norm  = normalise(prices,   mu_p,  sigma_p)

    print(f"Running gradient descent  (α={LEARNING_RATE}, epochs={EPOCHS})\n")
    theta0_n, theta1_n, costs = gradient_descent(km_norm, p_norm,
                                                 LEARNING_RATE, EPOCHS)

    # Convert back to original scale
    theta0, theta1 = denormalise_thetas(theta0_n, theta1_n,
                                        mu_km, sigma_km, mu_p, sigma_p)

    r2 = r_squared(mileages, prices, theta0, theta1)
    print(f"\nFinal model (original scale):")
    print(f"  θ0 = {theta0:.4f}")
    print(f"  θ1 = {theta1:.6f}")
    print(f"  R² = {r2:.4f}  ({'excellent' if r2 > 0.9 else 'good' if r2 > 0.7 else 'poor'} fit)")

    save_thetas(theta0, theta1)
    print("\nRun predict.py to estimate prices.")


if __name__ == "__main__":
    main()
