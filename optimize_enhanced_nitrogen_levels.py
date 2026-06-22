import os, sys, json, math, warnings, argparse
from dataclasses import dataclass
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

os.chdir("D:/111课程实验")

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier, VotingClassifier, StackingClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import xgboost as xgb
import lightgbm as lgb

from corn_nitrogen_ai.train_ml import _indices_from_split_file, select_feature_columns, FEATURE_SETS
from nitrogen_level_classifier import (CLASS_NAMES, concentration_to_level, load_dataset, thresholds_from_train, DEFAULT_SPLITS)

OUTPUT_DIR = Path("outputs/nitrogen_level_classifier/enhanced_optimization")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

@dataclass(frozen=True)
class CandidateSpec:
    feature_set: str
    selector: str
    model_name: str

def build_model(model_name, seed, n_features=200):
    """Create classifier with given name."""
    tree_n = 300
    n_features = max(1, n_features)
    
    if model_name == "xgb_default":
        return xgb.XGBClassifier(n_estimators=tree_n, learning_rate=0.05, max_depth=4, subsample=0.85, colsample_bytree=0.8, reg_lambda=1.0, reg_alpha=0.1, random_state=seed, verbosity=0, n_jobs=1)
    elif model_name == "xgb_deep":
        return xgb.XGBClassifier(n_estimators=tree_n, learning_rate=0.03, max_depth=6, subsample=0.8, colsample_bytree=0.7, reg_lambda=2.0, reg_alpha=0.5, random_state=seed, verbosity=0, n_jobs=1)
    elif model_name == "xgb_shallow":
        return xgb.XGBClassifier(n_estimators=tree_n*2, learning_rate=0.08, max_depth=2, subsample=0.9, colsample_bytree=1.0, reg_lambda=0.5, reg_alpha=0.01, random_state=seed, verbosity=0, n_jobs=1)
    elif model_name == "lgb_default":
        return lgb.LGBMClassifier(n_estimators=tree_n, learning_rate=0.05, num_leaves=31, max_depth=4, subsample=0.85, colsample_bytree=0.8, reg_lambda=1.0, reg_alpha=0.1, random_state=seed, verbosity=-1, n_jobs=1)
    elif model_name == "lgb_shallow":
        return lgb.LGBMClassifier(n_estimators=tree_n*2, learning_rate=0.08, num_leaves=8, max_depth=2, subsample=0.9, colsample_bytree=1.0, reg_lambda=0.5, reg_alpha=0.01, random_state=seed, verbosity=-1, n_jobs=1)
    elif model_name == "lgb_deep":
        return lgb.LGBMClassifier(n_estimators=tree_n, learning_rate=0.03, num_leaves=63, max_depth=8, subsample=0.8, colsample_bytree=0.7, reg_lambda=2.0, reg_alpha=0.5, random_state=seed, verbosity=-1, n_jobs=1)
    elif model_name == "svc_rbf_c0_5":
        return SVC(C=0.5, gamma="scale", class_weight="balanced", random_state=seed, probability=False)
    elif model_name == "svc_rbf_c1":
        return SVC(C=1.0, gamma="scale", class_weight="balanced", random_state=seed, probability=False)
    elif model_name == "svc_rbf_c2":
        return SVC(C=2.0, gamma="scale", class_weight="balanced", random_state=seed, probability=False)
    elif model_name == "svc_rbf_c5":
        return SVC(C=5.0, gamma="scale", class_weight="balanced", random_state=seed, probability=False)
    elif model_name == "svc_rbf_c10":
        return SVC(C=10.0, gamma="scale", class_weight="balanced", random_state=seed, probability=False)
    elif model_name == "svc_rbf_c20":
        return SVC(C=20.0, gamma="scale", class_weight="balanced", random_state=seed, probability=False)
    elif model_name == "svc_poly_c1":
        return SVC(C=1.0, kernel="poly", degree=3, gamma="scale", class_weight="balanced", random_state=seed, probability=False)
    elif model_name == "svc_sigmoid_c1":
        return SVC(C=1.0, kernel="sigmoid", gamma="scale", class_weight="balanced", random_state=seed, probability=False)
    elif model_name == "logistic_c0_3":
        return LogisticRegression(C=0.3, class_weight="balanced", max_iter=3000, random_state=seed)
    elif model_name == "logistic_c1":
        return LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000, random_state=seed)
    elif model_name == "logistic_c3":
        return LogisticRegression(C=3.0, class_weight="balanced", max_iter=3000, random_state=seed)
    elif model_name == "rf":
        return RandomForestClassifier(n_estimators=tree_n, max_features="sqrt", min_samples_leaf=2, class_weight="balanced_subsample", random_state=seed, n_jobs=1)
    elif model_name == "et":
        return ExtraTreesClassifier(n_estimators=tree_n, max_features="sqrt", min_samples_leaf=2, class_weight="balanced", random_state=seed, n_jobs=1)
    elif model_name == "gb_depth2":
        return GradientBoostingClassifier(n_estimators=tree_n, learning_rate=0.035, max_depth=2, min_samples_leaf=5, subsample=0.85, random_state=seed)
    elif model_name == "mlp":
        return MLPClassifier(hidden_layer_sizes=(100, 50), activation="relu", alpha=0.001, max_iter=2000, random_state=seed)
    elif model_name == "knn":
        return KNeighborsClassifier(n_neighbors=15, weights="distance", p=2)
    elif model_name == "lda":
        return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    elif model_name == "nb":
        return GaussianNB(var_smoothing=1e-3)
    raise ValueError(f"Unknown model: {model_name}")

def needs_scaling(name):
    return any(name.startswith(p) for p in ["logistic", "svc", "mlp", "knn", "lda"])

def make_pipeline(model_name, selector, n_features, seed):
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if selector != "none":
        k = max(1, min(int(selector[1:]), n_features))
        steps.append(("selector", SelectKBest(score_func=f_classif, k=k)))
    if needs_scaling(model_name):
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", build_model(model_name, seed, n_features)))
    return Pipeline(steps)

def selectors_for(model_name):
    if "svc" in model_name:
        return ["f20", "f40", "f60", "f80", "f120", "f160"]
    elif model_name in ["xgb_default", "xgb_shallow", "lgb_default", "lgb_shallow"]:
        return ["none", "f80", "f160"]
    elif model_name in ["xgb_deep", "lgb_deep"]:
        return ["f20", "f40", "f60", "f80"]
    elif model_name in ["mlp", "knn"]:
        return ["f40", "f80", "f120"]
    elif model_name in ["rf", "et"]:
        return ["none", "f80", "f160"]
    elif model_name in ["logistic_c0_3", "logistic_c1", "logistic_c3"]:
        return ["none", "f40", "f80", "f160"]
    elif model_name in ["gb_depth2"]:
        return ["none", "f80"]
    else:
        return ["f40", "f80"]

def evaluate_labels(y_true, y_pred):
    return {"accuracy": float(accuracy_score(y_true, y_pred)), "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)), "macro_f1": float(f1_score(y_true, y_pred, average="macro"))}

def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force-features", action="store_true", help="Force rebuild features")
    args, _ = parser.parse_known_args()
    
    # Load data with forced feature rebuild
    ns_args = argparse.Namespace(
        image_root="image", phenotype_file=None, target=None,
        features_csv="outputs/nitrogen_level_classifier/enhanced_optimization/enhanced_features.csv",
        feature_set="all", view="R3", plant="1", seed=42,
        label_mode="quantile", force_features=args.force_features
    )
    
    print("Loading dataset...")
    df, _, target_col = load_dataset(ns_args)
    all_feature_cols = [c for c in df.columns if c.startswith("f_")]
    y_reg = df["target"].astype(float).to_numpy()
    print(f"Rows: {len(df)}, Features: {len(all_feature_cols)}")
    
    # Define search grid
    feature_sets = ["all", "color_texture", "color_vegetation_texture"]
    models = [
        "xgb_default", "xgb_shallow", "xgb_deep",
        "lgb_default", "lgb_shallow", "lgb_deep",
        "svc_rbf_c0_5", "svc_rbf_c1", "svc_rbf_c2", "svc_rbf_c5", "svc_rbf_c10", "svc_rbf_c20",
        "svc_poly_c1", "svc_sigmoid_c1",
        "logistic_c0_3", "logistic_c1", "logistic_c3",
        "rf", "et", "gb_depth2",
        "mlp", "knn", "lda"
    ]
    
    specs = []
    for fs in feature_sets:
        for mn in models:
            for sel in selectors_for(mn):
                specs.append(CandidateSpec(fs, sel, mn))
    
    print(f"Total candidates: {len(specs)}")
    fold_rows = []
    confusion_rows = []
    
    for spec_idx, spec in enumerate(specs):
        feature_cols = select_feature_columns(all_feature_cols, spec.feature_set)
        X = df[feature_cols]
        
        for fold in range(1, 6):
            split_csv = Path("outputs/splits/leaf_nitrogen_concentration_75_15_10") / f"fold_{fold}.csv"
            train_idx, val_idx, test_idx = _indices_from_split_file(df, split_csv, f"fold_{fold}")
            thresholds = thresholds_from_train(y_reg[train_idx], ns_args)
            y_train = concentration_to_level(y_reg[train_idx], *thresholds)
            y_val = concentration_to_level(y_reg[val_idx], *thresholds)
            y_test = concentration_to_level(y_reg[test_idx], *thresholds)
            
            model = make_pipeline(spec.model_name, spec.selector, len(feature_cols), 42 + fold * 100 + spec_idx)
            fitted = clone(model)
            try:
                fitted.fit(X.iloc[train_idx], y_train)
            except Exception as e:
                print(f"  Fold {fold} FAILED: {e}")
                continue
            
            pred_val = fitted.predict(X.iloc[val_idx])
            pred_test = fitted.predict(X.iloc[test_idx])
            val_metrics = evaluate_labels(y_val, pred_val)
            test_metrics = evaluate_labels(y_test, pred_test)
            
            fold_rows.append({
                "feature_set": spec.feature_set, "selector": spec.selector, "model": spec.model_name,
                "fold": fold, "features": len(feature_cols),
                "low_threshold": thresholds[0], "high_threshold": thresholds[1],
                **{f"val_{k}": v for k,v in val_metrics.items()},
                **{f"test_{k}": v for k,v in test_metrics.items()},
            })
            
            cm = confusion_matrix(y_test, pred_test, labels=[0,1,2])
            for ti in range(3):
                for pi in range(3):
                    confusion_rows.append({
                        "feature_set": spec.feature_set, "selector": spec.selector, "model": spec.model_name,
                        "fold": fold, "true_level": CLASS_NAMES[ti], "pred_level": CLASS_NAMES[pi], "count": int(cm[ti,pi])
                    })
        
        if (spec_idx + 1) % 5 == 0 or spec_idx == len(specs) - 1:
            print(f"Progress: {spec_idx+1}/{len(specs)}")
    
    # Results
    fold_df = pd.DataFrame(fold_rows)
    summary = fold_df.groupby(["feature_set","selector","model"]).agg(
        val_macro_f1=("val_macro_f1","mean"), val_accuracy=("val_accuracy","mean"),
        test_macro_f1=("test_macro_f1","mean"), test_accuracy=("test_accuracy","mean"),
        test_balanced_accuracy=("test_balanced_accuracy","mean")
    ).reset_index().sort_values("val_macro_f1", ascending=False)
    
    confusion = pd.DataFrame(confusion_rows)
    fold_df.to_csv(OUTPUT_DIR/"fold_results.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(OUTPUT_DIR/"candidate_summary.csv", index=False, encoding="utf-8-sig")
    confusion.to_csv(OUTPUT_DIR/"confusion_matrices.csv", index=False, encoding="utf-8-sig")
    
    # Build ensemble from top candidates
    top3 = summary.head(3)
    print("\nTop candidates:")
    print(top3[["feature_set","selector","model","val_macro_f1","test_accuracy","test_macro_f1"]].to_string(index=False))
    
    # Build ensemble
    ensemble_members = []
    for _, row in top3.iterrows():
        fc = select_feature_columns(all_feature_cols, row["feature_set"])
        final_thresholds = thresholds_from_train(y_reg, ns_args)
        y_final = concentration_to_level(y_reg, *final_thresholds)
        m = make_pipeline(row["model"], row["selector"], len(fc), 42)
        m.fit(df[fc], y_final)
        ensemble_members.append(m)
    
    final_thresholds = thresholds_from_train(y_reg, ns_args)
    y_final = concentration_to_level(y_reg, *final_thresholds)
    
    class EnsembleClassifier:
        def __init__(self, members, thresholds):
            self.members = members
            self.feature_cols_list = [select_feature_columns(all_feature_cols, row["feature_set"]) for _, row in top3.iterrows()]
            self.thresholds = thresholds
        def predict(self, X):
            preds = []
            for m, fc in zip(self.members, self.feature_cols_list):
                preds.append(np.asarray(m.predict(X[fc]), dtype=int))
            stacked = np.vstack(preds)
            votes = []
            for col in stacked.T:
                counts = np.bincount(col, minlength=3)
                votes.append(int(np.argmax(counts)))
            return np.asarray(votes, dtype=int)
    
    ensemble = EnsembleClassifier(ensemble_members, final_thresholds)
    
    # Evaluate ensemble on each fold
    ensemble_rows = []
    for fold in range(1, 6):
        split_csv = Path("outputs/splits/leaf_nitrogen_concentration_75_15_10") / f"fold_{fold}.csv"
        train_idx, val_idx, test_idx = _indices_from_split_file(df, split_csv, f"fold_{fold}")
        thresholds = thresholds_from_train(y_reg[train_idx], ns_args)
        y_test = concentration_to_level(y_reg[test_idx], *thresholds)
        ensemble_pred = ensemble.predict(df.iloc[test_idx])
        em = evaluate_labels(y_test, ensemble_pred)
        ensemble_rows.append({"fold": fold, **em})
    
    ensemble_summary = pd.DataFrame(ensemble_rows)
    ensemble_summary.loc["mean"] = ensemble_summary.mean(numeric_only=True)
    ensemble_summary.loc["std"] = ensemble_summary.std(numeric_only=True)
    ensemble_summary.to_csv(OUTPUT_DIR/"ensemble_summary.csv", index=False, encoding="utf-8-sig")
    
    print("\nEnsemble 5-fold summary:")
    print(ensemble_summary[["fold","accuracy","balanced_accuracy","macro_f1"]].to_string(index=False))
    
    # Final bundle
    bundle = {
        "model": ensemble, "feature_cols": list(all_feature_cols), "target_column": str(target_col),
        "label_mode": "quantile", "class_names": CLASS_NAMES,
        "thresholds": final_thresholds, "best_model": "enhanced_ensemble_top3",
        "feature_set": "ensemble(all)", "top_candidates": top3.to_dict("records"),
    }
    joblib.dump(bundle, OUTPUT_DIR/"final_model_bundle.joblib")
    
    result = {
        "target_column": str(target_col), "label_mode": "quantile", "view": "R3", "plant": "1",
        "rows": int(len(df)), "features": int(len(all_feature_cols)),
        "searched_candidates": int(len(specs)),
        "ensemble_mean": ensemble_summary.loc["mean", ["accuracy","balanced_accuracy","macro_f1"]].to_dict(),
        "top_candidates": top3[["model","feature_set","selector","val_macro_f1","test_macro_f1"]].to_dict("records"),
    }
    (OUTPUT_DIR/"run_summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    run()
