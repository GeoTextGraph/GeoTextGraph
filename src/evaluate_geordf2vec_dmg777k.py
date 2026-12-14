"""Node classification on kgbench dmg777k with a trained GeoRDF2Vec word2vec model.

Follows the GeoRDF2Vec paper (Table 2): embeddings as features, XGBoost tuned with
Bayesian search (Optuna TPE) on the validation split, scored on the test split with
accuracy, macro F1 and MCC. Logistic regression and the majority class are references.
Test-set uncertainty is a 95% bootstrap interval.

Needs gensim, xgboost and optuna (Python 3.12 environment):
    py -3.12 src/evaluate_geordf2vec_dmg777k.py
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from gensim.models import Word2Vec
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

REPO = Path("ignore/GeoRDF2Vec")
PAPER = {"GeoRDF2Vec": (0.6672, 0.6060, 0.5126), "RDF2Vec": (0.5882, 0.536, 0.4439), "TransGeo": (0.5132, 0.4901, 0.4219)}


def load_split(data, wv):
    tasks = {name: pd.read_csv(data / f"{name}.int.csv") for name in ("training", "validation", "testing")}
    wanted = set(pd.concat(tasks.values())["index"])
    labels = pd.concat(chunk[chunk["index"].isin(wanted)]
                       for chunk in pd.read_csv(data / "nodes.int.csv", usecols=["index", "label"], chunksize=50_000))
    result = {}
    for name, task in tasks.items():
        task = task.merge(labels, on="index")
        found = task["label"].isin(wv.key_to_index)
        result[name] = (np.stack([wv[label] for label in task["label"][found]]), task["class"][found].to_numpy(),
                        int(found.sum()), len(task))
    return result


def scores(y, predicted):
    return {"accuracy": accuracy_score(y, predicted), "macro_f1": f1_score(y, predicted, average="macro"),
            "mcc": matthews_corrcoef(y, predicted)}


def bootstrap(y, predicted, rounds=1000, seed=0):
    rng = np.random.default_rng(seed)
    samples = [scores(y[i], predicted[i]) for i in (rng.integers(len(y), size=len(y)) for _ in range(rounds))]
    return {key: [float(np.percentile([s[key] for s in samples], q)) for q in (2.5, 97.5)] for key in samples[0]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, default=REPO / "model/data/kgbench_dmg777k/"
                        "True_random_all_4_10_min_max_normalization/word2vec.model")
    parser.add_argument("--data", type=Path, default=REPO / "data/kgbench_dmg777k")
    parser.add_argument("--out", type=Path, default=Path("ignore/runs/geordf2vec_dmg777k"))
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--seeds", type=int, default=5)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    wv = Word2Vec.load(str(args.model)).wv
    split = load_split(args.data, wv)
    (x_train, y_train, *_), (x_valid, y_valid, *_), (x_test, y_test, *_) = split.values()
    coverage = {name: f"{found}/{total}" for name, (_, _, found, total) in split.items()}
    print("entities with a vector:", coverage, flush=True)

    results = {"model": str(args.model), "coverage": coverage, "paper_table_2": PAPER}
    majority = np.full_like(y_test, np.bincount(y_train).argmax())
    results["majority_class"] = scores(y_test, majority)

    scaler = StandardScaler().fit(x_train)
    logistic = LogisticRegression(max_iter=5000, C=1.0).fit(scaler.transform(x_train), y_train)
    predicted = logistic.predict(scaler.transform(x_test))
    results["logistic_regression"] = {**scores(y_test, predicted), "ci95": bootstrap(y_test, predicted)}

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 800, step=50),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
            "min_child_weight": trial.suggest_float("min_child_weight", 1, 10, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
        }
        model = XGBClassifier(**params, tree_method="hist", n_jobs=-1, random_state=0)
        model.fit(x_train, y_train)
        return matthews_corrcoef(y_valid, model.predict(x_valid))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=0))
    study.optimize(objective, n_trials=args.trials, show_progress_bar=False,
                   callbacks=[lambda s, t: print(f"trial {t.number + 1}/{args.trials} valid MCC {t.value:.4f} "
                                                 f"(best {s.best_value:.4f})", flush=True)])

    runs = []
    for seed in range(args.seeds):
        model = XGBClassifier(**study.best_params, tree_method="hist", n_jobs=-1, random_state=seed)
        model.fit(x_train, y_train)
        runs.append(scores(y_test, model.predict(x_test)))
    predicted = model.predict(x_test)
    results["xgboost"] = {
        "best_params": study.best_params, "valid_mcc": study.best_value,
        **{key: float(np.mean([r[key] for r in runs])) for key in runs[0]},
        "std_over_seeds": {key: float(np.std([r[key] for r in runs])) for key in runs[0]},
        "ci95": bootstrap(y_test, predicted),
    }
    results["created"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    (args.out / "results.json").write_text(json.dumps(results, indent=2))

    rows = {"GeoRDF2Vec (ours) + XGBoost": results["xgboost"],
            "GeoRDF2Vec (ours) + logistic regression": results["logistic_regression"],
            "majority class": results["majority_class"]}
    rows.update({f"paper: {name}": dict(zip(("accuracy", "macro_f1", "mcc"), values)) for name, values in PAPER.items()})
    print(pd.DataFrame(rows).T[["accuracy", "macro_f1", "mcc"]].round(4).to_string())


if __name__ == "__main__":
    main()
