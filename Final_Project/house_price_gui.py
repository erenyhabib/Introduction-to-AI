# =====================================================================
#  House Price Classifier - GUI (Tkinter) - KNN Model
#  1) Load the CSV   2) Train the KNN model   3) Enter a house and predict Cheap / Medium / Expensive
#  Needs: pip install pandas scikit-learn      (tkinter comes with Python)
# =====================================================================
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

CAT_COLS = ["Location", "Condition", "Garage"]
LABELS = ["Cheap", "Medium", "Expensive"]
CURRENT_YEAR = 2023


def add_features(d):
    d = d.copy()
    d["HouseAge"] = CURRENT_YEAR - d["YearBuilt"]
    d["AreaPerBedroom"] = d["Area"] / d["Bedrooms"].replace(0, np.nan)
    d["TotalRooms"] = d["Bedrooms"] + d["Bathrooms"]
    return d


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("House Price Classifier (KNN)")
        self.geometry("760x640")
        self.minsize(700, 600)
        self.df = None
        self.prep = None
        self.model = None
        self.best_k = None
        self.columns = None
        self.entries = {}
        self._build()

    # ------------------------------------------------------------ layout
    def _build(self):
        pad = {"padx": 10, "pady": 6}

        # --- Step 1: data
        f1 = ttk.LabelFrame(self, text="1. Data")
        f1.pack(fill="x", **pad)
        self.path_var = tk.StringVar(value="House_Price_cleaned.csv")
        ttk.Entry(f1, textvariable=self.path_var).pack(side="left", fill="x", expand=True, padx=8, pady=8)
        ttk.Button(f1, text="Browse...", command=self.browse).pack(side="left", padx=4)
        ttk.Button(f1, text="Load", command=self.load).pack(side="left", padx=(4, 8))

        # --- Step 2: train
        f2 = ttk.LabelFrame(self, text="2. Train the KNN model")
        f2.pack(fill="x", **pad)
        self.train_btn = ttk.Button(f2, text="Train (KNN, K=1..30)", command=self.train, state="disabled")
        self.train_btn.pack(side="left", padx=8, pady=8)
        self.status = tk.StringVar(value="Load a CSV file to begin.")
        ttk.Label(f2, textvariable=self.status).pack(side="left", padx=8)

        # --- Step 3: predict
        f3 = ttk.LabelFrame(self, text="3. Predict a house")
        f3.pack(fill="x", **pad)
        grid = ttk.Frame(f3)
        grid.pack(fill="x", padx=8, pady=8)
        fields = [
            ("Area (sq ft)", "Area", "2500"),
            ("Bedrooms", "Bedrooms", "3"),
            ("Bathrooms", "Bathrooms", "2"),
            ("Floors", "Floors", "2"),
            ("Year built", "YearBuilt", "2000"),
        ]
        for i, (label, key, default) in enumerate(fields):
            ttk.Label(grid, text=label).grid(row=i // 3, column=(i % 3) * 2, sticky="w", padx=6, pady=4)
            var = tk.StringVar(value=default)
            ttk.Entry(grid, textvariable=var, width=12).grid(row=i // 3, column=(i % 3) * 2 + 1, padx=6, pady=4)
            self.entries[key] = var

        options = {
            "Location": ["Downtown", "Suburban", "Urban", "Rural"],
            "Condition": ["Excellent", "Good", "Fair", "Poor"],
            "Garage": ["Yes", "No"],
        }
        for j, (key, vals) in enumerate(options.items()):
            ttk.Label(grid, text=key).grid(row=2, column=j * 2, sticky="w", padx=6, pady=4)
            var = tk.StringVar(value=vals[0])
            ttk.Combobox(grid, textvariable=var, values=vals, state="readonly", width=10)\
                .grid(row=2, column=j * 2 + 1, padx=6, pady=4)
            self.entries[key] = var

        self.predict_btn = ttk.Button(f3, text="Predict", command=self.predict, state="disabled")
        self.predict_btn.pack(pady=(0, 6))
        self.result = tk.StringVar(value="")
        ttk.Label(f3, textvariable=self.result, font=("Segoe UI", 14, "bold")).pack(pady=(0, 4))
        self.bars = ttk.Frame(f3)
        self.bars.pack(fill="x", padx=20, pady=(0, 10))
        self.bar_vars = {}
        for cls in LABELS:
            row = ttk.Frame(self.bars)
            row.pack(fill="x", pady=2)
            ttk.Label(row, text=cls, width=10).pack(side="left")
            v = tk.DoubleVar(value=0)
            ttk.Progressbar(row, variable=v, maximum=100).pack(side="left", fill="x", expand=True)
            lbl = tk.StringVar(value="0%")
            ttk.Label(row, textvariable=lbl, width=7).pack(side="left")
            self.bar_vars[cls] = (v, lbl)

        # --- report box
        f4 = ttk.LabelFrame(self, text="Model report")
        f4.pack(fill="both", expand=True, **pad)
        self.report = tk.Text(f4, height=10, font=("Consolas", 10), wrap="none")
        self.report.pack(fill="both", expand=True, padx=6, pady=6)

    # ------------------------------------------------------------ actions
    def browse(self):
        p = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv"), ("All files", "*.*")])
        if p:
            self.path_var.set(p)
            self.load()

    def load(self):
        try:
            df = pd.read_csv(self.path_var.get())
            needed = {
                "Area", "Bedrooms", "Bathrooms", "Floors", "YearBuilt",
                "Location", "Condition", "Garage", "Price",
            }
            missing = needed - set(df.columns)
            if missing:
                raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")
            self.df = df.dropna()
            self.status.set(f"Loaded {len(self.df)} rows.")
            self.train_btn.config(state="normal")
            self.prep = None
            self.model = None
            self.best_k = None
            self.predict_btn.config(state="disabled")
        except Exception as e:
            messagebox.showerror("Could not load file", str(e))

    def train(self):
        self.train_btn.config(state="disabled")
        self.status.set("Training KNN... please wait")
        threading.Thread(target=self._train_worker, daemon=True).start()

    def _train_worker(self):
        try:
            d = self.df.copy()
            d["PriceClass"] = pd.qcut(d["Price"], q=3, labels=LABELS)
            d = add_features(d)
            drop_cols = [c for c in ["Id", "Price", "PriceClass"] if c in d.columns]
            X = d.drop(columns=drop_cols)
            y = d["PriceClass"]

            num_cols = [c for c in X.columns if c not in CAT_COLS]
            X_tr, X_te, y_tr, y_te = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )

            prep = ColumnTransformer([
                ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
                ("num", StandardScaler(), num_cols),
            ], sparse_threshold=0)

            X_tr_scaled = prep.fit_transform(X_tr)
            X_te_scaled = prep.transform(X_te)

            best_k = 1
            best_acc = -1.0
            best_model = None
            for k in range(1, 31):
                knn = KNeighborsClassifier(n_neighbors=k).fit(X_tr_scaled, y_tr)
                acc = accuracy_score(y_te, knn.predict(X_te_scaled))
                if acc > best_acc:
                    best_acc = acc
                    best_k = k
                    best_model = knn

            pred = best_model.predict(X_te_scaled)
            text = (
                f"Model: KNN Classifier (Best K = {best_k})\n"
                f"Accuracy on test set: {best_acc:.3f}\n\n"
                f"{classification_report(y_te, pred, labels=LABELS)}\n"
                f"Confusion matrix (rows = real, cols = predicted)\n{LABELS}\n"
                f"{confusion_matrix(y_te, pred, labels=LABELS)}"
            )

            self.prep = prep
            self.model = best_model
            self.best_k = best_k
            self.columns = list(X.columns)
            self.after(0, lambda: self._train_done(text, best_acc, best_k))
        except Exception as e:
            self.after(0, lambda: (
                messagebox.showerror("Training failed", str(e)),
                self.train_btn.config(state="normal"),
            ))

    def _train_done(self, text, acc, best_k):
        self.report.delete("1.0", "end")
        self.report.insert("1.0", text)
        self.status.set(f"KNN trained (K={best_k}). Test accuracy: {acc:.1%}")
        self.train_btn.config(state="normal")
        self.predict_btn.config(state="normal")

    def predict(self):
        try:
            row = {k: self.entries[k].get() for k in self.entries}
            for k in ["Area", "Bedrooms", "Bathrooms", "Floors", "YearBuilt"]:
                row[k] = float(row[k])
            if row["Bedrooms"] <= 0:
                raise ValueError("Bedrooms must be at least 1.")
            x = add_features(pd.DataFrame([row]))[self.columns]
            x_scaled = self.prep.transform(x)
            probs = self.model.predict_proba(x_scaled)[0]
            classes = list(self.model.classes_)
            best = classes[probs.argmax()]
            self.result.set(f"Predicted price class (K={self.best_k}): {best}")
            for cls, p in zip(classes, probs):
                v, lbl = self.bar_vars[cls]
                v.set(p * 100)
                lbl.set(f"{p:.0%}")
        except ValueError as e:
            messagebox.showwarning("Check your input", f"Please enter valid numbers.\n{e}")


if __name__ == "__main__":
    App().mainloop()