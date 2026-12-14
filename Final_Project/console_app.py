import joblib
import pandas as pd

# ---------- Load the saved model bundle (created in 03_KNN.ipynb) ----------
bundle = joblib.load("knn_model.pkl")
model = bundle["model"]
scaler = bundle["scaler"]
columns = bundle["columns"]
locations = bundle["locations"]
condition_order = bundle["condition_order"]
best_k = bundle["best_k"]
X_train = bundle["X_train"]
y_train = bundle["y_train"]

loc_cols = [c for c in columns if c.startswith("Location_")]


# ---------- Input helpers ----------
def ask_number(msg, cast=float):
    while True:
        try:
            return cast(input(msg))
        except ValueError:
            print("  Invalid input, try again.")


def ask_choice(msg, options):
    lookup = {o.lower(): o for o in options}
    while True:
        value = input(msg).strip().lower()
        if value in lookup:
            return lookup[value]
        print(f"  Choose one of: {', '.join(options)}")


# ---------- Build a model-ready row from user input ----------
def build_row(area, bedrooms, bathrooms, floors, year, garage, condition, location):
    row = {
        "Area": area,
        "Bedrooms": bedrooms,
        "Bathrooms": bathrooms,
        "Floors": floors,
        "YearBuilt": year,
        "Garage": 1 if garage == "Yes" else 0,
        "Condition": condition_order[condition],
    }
    for col in loc_cols:
        row[col] = 1 if col == f"Location_{location}" else 0
    # same column order as training
    return pd.DataFrame([row]).reindex(columns=columns, fill_value=0)


def estimate(row_df):
    scaled = scaler.transform(row_df)
    price = model.predict(scaled)[0]
    _, idx = model.kneighbors(scaled)
    neighbors = X_train.iloc[idx[0]].copy()
    neighbors["Price"] = y_train.iloc[idx[0]].values
    return price, neighbors


def run_once():
    print("\n=== House Price Estimator ===")
    area = ask_number("Area: ")
    bedrooms = ask_number("Bedrooms: ", int)
    bathrooms = ask_number("Bathrooms: ", int)
    floors = ask_number("Floors: ", int)
    year = ask_number("Year built: ", int)
    garage = ask_choice("Garage (Yes/No): ", ["Yes", "No"])
    condition = ask_choice(
        "Condition (Poor/Fair/Good/Excellent): ", list(condition_order)
    )
    location = ask_choice(f"Location ({'/'.join(locations)}): ", locations)

    row_df = build_row(area, bedrooms, bathrooms, floors, year, garage, condition, location)
    price, neighbors = estimate(row_df)

    print(f"\nEstimated price: {price:,.2f}  (K = {best_k})")
    show = input("Show the most similar houses? (y/n): ").strip().lower()
    if show == "y":
        print(f"\nThe {best_k} most similar houses:")
        print(neighbors[["Area", "Bedrooms", "Bathrooms", "Floors", "YearBuilt", "Price"]]
              .to_string(index=False))


if __name__ == "__main__":
    print(f"Model loaded (K = {best_k})")
    while True:
        run_once()
        if input("\nEstimate another? (y/n): ").strip().lower() != "y":
            break
