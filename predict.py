import os
import sys

THETA_FILE = "thetas.txt"


def load_thetas() -> tuple[float, float]:
    """Load theta0 and theta1 from file. Default to 0 if file not found."""
    if not os.path.exists(THETA_FILE):
        return 0.0, 0.0
    try:
        with open(THETA_FILE, "r") as f:
            line = f.read().strip()
            theta0, theta1 = map(float, line.split(","))
            return theta0, theta1
    except (ValueError, IOError):
        print(f"Warning: could not read '{THETA_FILE}'. Using θ0=0, θ1=0.")
        return 0.0, 0.0


def estimate_price(mileage: float, theta0: float, theta1: float) -> float:
    """Linear hypothesis: estimatePrice = θ0 + (θ1 * mileage)"""
    return theta0 + (theta1 * mileage)


def get_mileage() -> float:
    """Prompt the user for a mileage value and validate input."""
    while True:
        try:
            raw = input("Enter mileage (km): ").strip()
            mileage = float(raw)
            if mileage < 0:
                print("Mileage cannot be negative. Please try again.")
                continue
            return mileage
        except ValueError:
            print("Invalid input. Please enter a numeric value.")


def main():
    theta0, theta1 = load_thetas()

    trained = os.path.exists(THETA_FILE)
    if not trained:
        print("No trained model found — using θ0=0 and θ1=0 (all prices will be 0).")
        print("Run train.py first to train the model.\n")
    else:
        print(f"Model loaded: θ0={theta0:.4f}, θ1={theta1:.6f}\n")

    mileage = get_mileage()
    price = estimate_price(mileage, theta0, theta1)

    print(f"\nEstimated price for {mileage:,.0f} km: ${max(price, 0):,.2f}")


if __name__ == "__main__":
    main()
