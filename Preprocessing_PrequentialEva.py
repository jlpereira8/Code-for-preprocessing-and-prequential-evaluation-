import time
import psutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import SGDClassifier, Perceptron
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.base import clone

try:
    from river.drift import ADWIN
except ImportError:
    raise ImportError(
        "Missing dependency: river. Install it with: pip install river"
    )


PATH = "data.txt"

T_LOW, T_HIGH = 20.0, 26.0
feature_cols = ["temperature", "humidity", "light", "voltage"]
CLASSES = np.array([0, 1], dtype=int)

SAMPLE_EVERY = 500
MEM_SAMPLE_EVERY = 1000
WARMUP = 200

USE_ADWIN = True
RESET_MODEL_ON_DRIFT = True
RESET_SCALER_ON_DRIFT = False


ADWIN_DELTA = 1e-4
COOLDOWN = 20000


df = pd.read_csv(
    PATH,
    sep=r"\s+",
    header=None,
    names=["date", "time", "epoch", "moteid", "temperature", "humidity", "light", "voltage"],
    engine="python"
)

df["timestamp"] = pd.to_datetime(
    df["date"].astype(str) + " " + df["time"].astype(str),
    errors="coerce"
)

df = df[["timestamp", "moteid", "epoch", "temperature", "humidity", "light", "voltage"]]
df = df.dropna(subset=["timestamp", "temperature", "humidity", "light", "voltage"]).copy()
df = df.sort_values("timestamp").reset_index(drop=True)

df = df[
    (df["temperature"].between(-10, 50)) &
    (df["humidity"].between(0, 100)) &
    (df["voltage"].between(0, 5)) &
    (df["light"].between(0, 5000))
].copy()

df["y"] = ((df["temperature"] >= T_LOW) & (df["temperature"] <= T_HIGH)).astype(int)

print("\n=== DATASET AFTER PREPROCESSING ===")
print("N (rows):", len(df))
print("Time span:", df["timestamp"].min(), "->", df["timestamp"].max())
print("Sensors (unique moteid):", df["moteid"].nunique())
print("Comfort thresholds (C):", T_LOW, "to", T_HIGH)
print("Feature columns:", feature_cols)

vals, counts = np.unique(df["y"].to_numpy(dtype=int), return_counts=True)
print("Class distribution (label -> count):", dict(zip(vals, counts)))
print("Class distribution (%):", {int(v): round(100*c/len(df), 2) for v, c in zip(vals, counts)})

X = df[feature_cols].to_numpy(dtype=float)
y = df["y"].to_numpy(dtype=int)

models = {
    "NaiveBayes": GaussianNB(var_smoothing=1e-6),
    "SGD_LogReg": SGDClassifier(loss="log_loss", random_state=42),
    "Perceptron": Perceptron(random_state=42),
}


def f1_from_conf(tp, fp, fn):
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    return (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0


def run_prequential(
    base_model,
    X, y,
    sample_every=500,
    mem_sample_every=1000,
    warmup=200,
    use_adwin=False,
    reset_model_on_drift=True,
    reset_scaler_on_drift=False,
    adwin_delta=1e-4,
    cooldown=20000
):
    """
    Prequential evaluation (test-then-train).
    If use_adwin=True: ADWIN monitors online 0/1 error and can trigger drift.
    Policy: reset model (and optionally scaler) upon drift detection.
    Warmup: metrics not counted for first `warmup` samples after the model has been fitted.
    Cooldown: minimum distance between drift resets to reduce repeated triggering.
    """

    model = clone(base_model)
    base_model_fresh = clone(base_model)

    scaler = StandardScaler()
    scaler_fitted = False
    model_fitted = False

    tp = fp = tn = fn = 0

    pred_times = []
    learn_times = []

    process = psutil.Process()
    mem_samples = []

    steps, f1s = [], []

    adwin = ADWIN(delta=adwin_delta) if use_adwin else None
    drift_points = []
    last_drift = -10**9

    since_fit = 0

    for i in range(len(X)):
        x_i = X[i:i+1]
        y_i = int(y[i])

        x_pred = scaler.transform(x_i) if scaler_fitted else x_i

        t0 = time.perf_counter()
        if model_fitted:
            y_hat = int(model.predict(x_pred)[0])
        else:
            y_hat = 0
        t1 = time.perf_counter()
        pred_times.append(t1 - t0)

        if use_adwin and model_fitted:
            err = int(y_hat != y_i)
            adwin.update(err)

            if adwin.drift_detected and ((i + 1) - last_drift) >= cooldown:
                last_drift = i + 1
                drift_points.append(i + 1)

                if reset_model_on_drift:
                    model = clone(base_model_fresh)
                    model_fitted = False
                    since_fit = 0

                if reset_scaler_on_drift:
                    scaler = StandardScaler()
                    scaler_fitted = False

        if model_fitted:
            since_fit += 1

            if since_fit > warmup:
                if y_hat == 1 and y_i == 1: tp += 1
                elif y_hat == 1 and y_i == 0: fp += 1
                elif y_hat == 0 and y_i == 0: tn += 1
                else: fn += 1

                if (i + 1) % sample_every == 0:
                    f1 = f1_from_conf(tp, fp, fn)
                    steps.append(i + 1)
                    f1s.append(f1)

        if (i + 1) % mem_sample_every == 0:
            mem_samples.append(process.memory_info().rss / (1024 * 1024))

        t2 = time.perf_counter()
        scaler.partial_fit(x_i)
        scaler_fitted = True
        x_train = scaler.transform(x_i)

        if not model_fitted:
            model.partial_fit(x_train, [y_i], classes=CLASSES)
            model_fitted = True
            since_fit = 0
        else:
            model.partial_fit(x_train, [y_i])

        t3 = time.perf_counter()
        learn_times.append(t3 - t2)

    total = tp + tn + fp + fn
    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    mem_peak_mb = float(np.max(mem_samples)) if mem_samples else (process.memory_info().rss / (1024 * 1024))

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "pred_ms": 1000 * float(np.mean(pred_times)) if pred_times else 0.0,
        "learn_ms": 1000 * float(np.mean(learn_times)) if learn_times else 0.0,
        "mem_peak_mb": mem_peak_mb,
        "steps": steps,
        "f1s": f1s,
        "drift_points": drift_points
    }


results = []
series = {}
drifts_for_plot = {}

for name, model in models.items():
    out_base = run_prequential(
        model, X, y,
        sample_every=SAMPLE_EVERY,
        mem_sample_every=MEM_SAMPLE_EVERY,
        warmup=WARMUP,
        use_adwin=False
    )

    results.append({
        "model": name,
        "setting": "baseline",
        "accuracy": out_base["accuracy"],
        "precision": out_base["precision"],
        "recall": out_base["recall"],
        "f1": out_base["f1"],
        "pred_ms": out_base["pred_ms"],
        "learn_ms": out_base["learn_ms"],
        "mem_peak_mb": out_base["mem_peak_mb"],
        "n_drifts": 0
    })

    series[f"{name}-baseline"] = (out_base["steps"], out_base["f1s"])
    drifts_for_plot[f"{name}-baseline"] = []

    if USE_ADWIN:
        out_adwin = run_prequential(
            model, X, y,
            sample_every=SAMPLE_EVERY,
            mem_sample_every=MEM_SAMPLE_EVERY,
            warmup=WARMUP,
            use_adwin=True,
            reset_model_on_drift=RESET_MODEL_ON_DRIFT,
            reset_scaler_on_drift=RESET_SCALER_ON_DRIFT,
            adwin_delta=ADWIN_DELTA,
            cooldown=COOLDOWN
        )

        results.append({
            "model": name,
            "setting": "adwin_reset" if RESET_MODEL_ON_DRIFT else "adwin_only",
            "accuracy": out_adwin["accuracy"],
            "precision": out_adwin["precision"],
            "recall": out_adwin["recall"],
            "f1": out_adwin["f1"],
            "pred_ms": out_adwin["pred_ms"],
            "learn_ms": out_adwin["learn_ms"],
            "mem_peak_mb": out_adwin["mem_peak_mb"],
            "n_drifts": len(out_adwin["drift_points"])
        })

        series[f"{name}-adwin"] = (out_adwin["steps"], out_adwin["f1s"])
        drifts_for_plot[f"{name}-adwin"] = out_adwin["drift_points"]


res_df = pd.DataFrame(results).sort_values(["setting", "f1"], ascending=[True, False])
res_df.to_csv("results_summary_with_adwin.csv", index=False)

print("\n=== RESULTS (baseline vs ADWIN) ===")
print(res_df)

plt.figure()
for key, (steps, f1s) in series.items():
    if steps:
        plt.plot(steps, f1s, label=key)

plt.xlabel("Processed instances")
plt.ylabel(f"F1-score (sampled every {SAMPLE_EVERY})")
plt.legend()
plt.tight_layout()
plt.savefig("f1_over_time_with_adwin.png", dpi=300)
plt.close()

if USE_ADWIN:
    plt.figure()
    for key, (steps, f1s) in series.items():
        if "adwin" in key and steps:
            plt.plot(steps, f1s, label=key)

            dps = drifts_for_plot.get(key, [])
            if dps:
                plt.scatter(dps, [0.99] * len(dps), marker="|", s=20)

    plt.xlabel("Processed instances")
    plt.ylabel(f"F1-score (sampled every {SAMPLE_EVERY})")
    plt.legend()
    plt.tight_layout()
    plt.savefig("f1_over_time_adwin_with_drift_markers.png", dpi=300)
    plt.close()

def tradeoff_plot(df_subset, filename):
    plt.figure()
    x_lat = df_subset["pred_ms"].to_numpy()
    y_f1 = df_subset["f1"].to_numpy()
    sizes = (df_subset["mem_peak_mb"].to_numpy() + 1.0) * 10.0
    plt.scatter(x_lat, y_f1, s=sizes)

    for _, row in df_subset.iterrows():
        label = f'{row["model"]}'
        plt.annotate(label, (row["pred_ms"], row["f1"]), textcoords="offset points", xytext=(5, 5))

    plt.xlabel("Inference latency (ms/instance)")
    plt.ylabel("Overall F1-score (post-warmup)")
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()

tradeoff_plot(res_df[res_df["setting"] == "baseline"], "tradeoff_baseline.png")

if USE_ADWIN:
    tradeoff_plot(res_df[res_df["setting"] != "baseline"], "tradeoff_adwin.png")

print("\nSaved outputs:")
print("- results_summary_with_adwin.csv")
print("- f1_over_time_with_adwin.png")
if USE_ADWIN:
    print("- f1_over_time_adwin_with_drift_markers.png")
print("- tradeoff_baseline.png")
if USE_ADWIN:
    print("- tradeoff_adwin.png")
print(f"\nADWIN settings: delta={ADWIN_DELTA}, cooldown={COOLDOWN}, reset_model={RESET_MODEL_ON_DRIFT}, reset_scaler={RESET_SCALER_ON_DRIFT}")
