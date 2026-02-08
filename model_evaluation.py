import json
from pathlib import Path
import re
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score, classification_report,
    ConfusionMatrixDisplay, roc_curve, auc, roc_auc_score
)

from sklearn.model_selection import cross_val_predict, cross_val_score, learning_curve
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

from sklearn.calibration import CalibratedClassifierCV
from sklearn.inspection import permutation_importance
from IPython.display import display, HTML
show_html = lambda html: display(HTML(html))

def basic(model, grid=None, cv=None, scoring=None, name="NOM_MODEL", label_names=None, x_train=None, x_test=None, y_train=None, y_test=None, save=False, dir_name="experimentation", version="v1"):
    """ 
    Genera la evaluació per el model donat
    model: Model entrenat
    grid: Resultat del gridsearch, per mostrar els hiperparametres
    label_names: Son els string del districte
    SAVE = True => Guarda el model i les seves metriques al directori "dir_name"
                Es guarda en un json individual, metriques, classification report i el millor hiperparametres
                dir_name: Nome de la carpeta pare (default = experimentation)
                version: Per afegir la version, evitar sobrescriure
    """

    if save:
        name_x = re.sub(r"\s+", "_", name)
        dir_path=dir_name+"/"+name_x+"_Results"+version

        path = Path(dir_path)
        path.mkdir(parents=True, exist_ok=True)

    if label_names is not None:
        classes = np.arange(len(label_names))
        clases_names = list(label_names)
    else:
        classes = np.array(sorted(pd.Series(y_train).unique()))
        clases_names = [str(v) for v in classes]

    y_pred = model.predict(x_test)
    acc = accuracy_score(y_test, y_pred)
    bacc = balanced_accuracy_score(y_test, y_pred)
    f1m = f1_score(y_test, y_pred, average='macro')

    print(f"\n {name} --- Classification report:")

    if grid is not None:
        print("Parametros escojidos: ", grid.best_params_)

    print(f"Accuracy: {acc:.4f} | Balanced Acc: {bacc:.4f} | Macro-F1: {f1m:.4f}")
    classification_report_dict = classification_report(y_test, y_pred, zero_division=0, target_names=clases_names, output_dict=True)
    print(classification_report(y_test, y_pred,target_names=clases_names, zero_division=0))

    y_cv_score = cross_val_score(model, x_train, y_train, cv=cv, scoring=scoring)
    if "SVM" in name: 
        model_calibrated = CalibratedClassifierCV(model, method="sigmoid", cv=5)
        y_cv_cross = cross_val_predict(model_calibrated, x_train, y_train, cv=cv, method="predict_proba")
    else:
        y_cv_cross = cross_val_predict(model, x_train, y_train, cv=cv, method="predict_proba")
    print(f"Cross Validation => {scoring}: {y_cv_score.mean():.4f} error std {y_cv_score.std():.4f}")


    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=clases_names)
    disp.plot()
    plt.xticks(rotation=40)  
    plt.tight_layout()  
    if save:
        plt.savefig(f"{dir_path}/confusion_matrix.png", bbox_inches="tight") 
    plt.show()

    plt.title(f"ROC curve for {name}")
    Y_train_bin = label_binarize(y_train, classes=classes)
    auc_per_class = {}
    for i, c in enumerate(classes):
        fpr, tpr, _ = roc_curve(Y_train_bin[:, i], y_cv_cross[:, i])
        roc_auc_val = auc(fpr, tpr)
        auc_per_class[c] = roc_auc_val
        plt.plot(fpr, tpr, lw=2, label=f"Clase {clases_names[i]} (AUC={roc_auc_val:.3f})")
    if save:
        plt.savefig(f"{path}/roc_curve.png", bbox_inches="tight")
    plt.legend()

    auc_macro_ovr = roc_auc_score(y_train, y_cv_cross, multi_class="ovr", average="macro")
    auc_weighted_ovr = roc_auc_score(y_train, y_cv_cross, multi_class="ovr", average="weighted")
    print(f"AUC macro OvR: {auc_macro_ovr:.4f} | AUC weighted OvR: {auc_weighted_ovr:.4f}")

    if save: 
        metrics = {
            "accuracy": acc,
            "balanced_accuracy": bacc,
            "macro_f1": f1m,
            "cv_mean": y_cv_score.mean(),
            "cv_std": y_cv_score.std(),
            "auc_macro_ovr": auc_macro_ovr,
            "auc_weighted_ovr": auc_weighted_ovr
        }

        with open(f"{dir_path}/metrics.json", "w") as f:
            json.dump(metrics, f, indent=4)
            
        if grid is not None:
            with open(f"{path}/best_params.json", "w") as f:
                json.dump(grid.best_params_, f, indent=4)
        
        with open(f"{dir_path}/classification_report.json", "w") as f:
            json.dump(classification_report_dict, f, indent=4)
        



def final(model, grid=None, cv=None, scoring=None, name="NOM_MODEL", label_names=None, x_train=None, x_test=None, y_train=None, y_test=None, save=False, dir_name="first_results", version="v1"):
    """ 
    Igual que basic pero afegeix:
        - Llista de parametres dels millors models
        - Plot de la corva de aprenantatge
    """

    if save:
        name_x = re.sub(r"\s+", "_", name)
        dir_path=dir_name+"/"+name_x+"_Results_"+version

        path = Path(dir_path)
        path.mkdir(parents=True, exist_ok=True)

    if label_names is not None:
        classes = np.arange(len(label_names))
        clases_names = list(label_names)
    else:
        classes = np.array(sorted(pd.Series(y_train).unique()))
        clases_names = [str(v) for v in classes]

    y_pred = model.predict(x_test)
    acc = accuracy_score(y_test, y_pred)
    bacc = balanced_accuracy_score(y_test, y_pred)
    f1m = f1_score(y_test, y_pred, average='macro')

    print(f"\n {name} --- Classification report:")

    if grid is not None:
        show_html(pd.DataFrame(grid.cv_results_).loc[:,['params', 'mean_test_score','rank_test_score']].sort_values(by='rank_test_score').head().to_html())

    print(f"Accuracy: {acc:.4f} | Balanced Acc: {bacc:.4f} | Macro-F1: {f1m:.4f}")
    classification_report_dict = classification_report(y_test, y_pred, zero_division=0, target_names=clases_names, output_dict=True)
    print(classification_report(y_test, y_pred,target_names=clases_names, zero_division=0))

    y_cv_score = cross_val_score(model, x_train, y_train, cv=cv, scoring=scoring)
    if "SVM" in name: 
        model_calibrated = CalibratedClassifierCV(model, method="sigmoid", cv=5)
        y_cv_cross = cross_val_predict(model_calibrated, x_train, y_train, cv=cv, method="predict_proba")
    else:
        y_cv_cross = cross_val_predict(model, x_train, y_train, cv=cv, method="predict_proba")
    print(f"Cross Validation => {scoring}: {y_cv_score.mean():.4f} error std {y_cv_score.std():.4f}")

    # CORVA DE APRENANTGE
    cv_lc = cv if cv is not None else 5
    train_sizes = np.linspace(0.1, 1.0, 6)

    train_sizes_abs, train_scores, val_scores = learning_curve(
        model,
        x_train,
        y_train,
        cv=cv_lc,
        scoring=scoring,
        train_sizes=train_sizes,
        n_jobs=-1,
        shuffle=True,
        random_state=33,
    )

    train_mean = train_scores.mean(axis=1)
    train_std = train_scores.std(axis=1)
    val_mean = val_scores.mean(axis=1)
    val_std = val_scores.std(axis=1)

    plt.figure(figsize=(8, 5))
    plt.title(f"Learning Curve - {name}")
    plt.xlabel("Training examples")
    plt.ylabel(scoring if scoring is not None else "Score")
    plt.grid(True, alpha=0.3)

    plt.plot(train_sizes_abs, train_mean, "o-", label="Train")
    plt.fill_between(train_sizes_abs, train_mean - train_std, train_mean + train_std, alpha=0.15)

    plt.plot(train_sizes_abs, val_mean, "o-", label="CV")
    plt.fill_between(train_sizes_abs, val_mean - val_std, val_mean + val_std, alpha=0.15)

    plt.legend(loc="best")
    plt.tight_layout()
    if save:
        plt.savefig(f"{dir_path}/learning_curve.png", dpi=200, bbox_inches="tight")
    plt.show()
    # --- end learning curve ---

    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=clases_names)
    disp.plot()
    plt.xticks(rotation=40)  
    plt.tight_layout()

    if save:
        plt.savefig(f"{dir_path}/confusion_matrix.png", bbox_inches="tight") 
    plt.show()

    plt.title(f"ROC curve for {name}")
    Y_train_bin = label_binarize(y_train, classes=classes)
    auc_per_class = {}
    for i, c in enumerate(classes):
        fpr, tpr, _ = roc_curve(Y_train_bin[:, i], y_cv_cross[:, i])
        roc_auc_val = auc(fpr, tpr)
        auc_per_class[c] = roc_auc_val
        plt.plot(fpr, tpr, lw=2, label=f"Clase {clases_names[i]} (AUC={roc_auc_val:.3f})")
    if save:
        plt.savefig(f"{path}/roc_curve.png", bbox_inches="tight")
    plt.legend()

    auc_macro_ovr = roc_auc_score(y_train, y_cv_cross, multi_class="ovr", average="macro")
    auc_weighted_ovr = roc_auc_score(y_train, y_cv_cross, multi_class="ovr", average="weighted")
    print(f"AUC macro OvR: {auc_macro_ovr:.4f} | AUC weighted OvR: {auc_weighted_ovr:.4f}")

    if save: 
        metrics = {
            "accuracy": acc,
            "balanced_accuracy": bacc,
            "macro_f1": f1m,
            "cv_mean": y_cv_score.mean(),
            "cv_std": y_cv_score.std(),
            "auc_macro_ovr": auc_macro_ovr,
            "auc_weighted_ovr": auc_weighted_ovr
        }

        with open(f"{dir_path}/metrics.json", "w") as f:
            json.dump(metrics, f, indent=4)
            
        if grid is not None:
            with open(f"{path}/best_params.json", "w") as f:
                json.dump(grid.best_params_, f, indent=4)
        
        with open(f"{dir_path}/classification_report.json", "w") as f:
            json.dump(classification_report_dict, f, indent=4)


def do_perm_importance(model=None, x_test=None, y_test=None, scoring=None, name="NOM MODEL", save=True, version="v1", dir_name="first_results"):
    if save:
        name_x = re.sub(r"\s+", "_", name)
        dir_path=dir_name+"/"+name_x+"_Results_"+version

        path = Path(dir_path)
        path.mkdir(parents=True, exist_ok=True)

    perm = permutation_importance(model, x_test, y_test, n_repeats=50, random_state=33, scoring=scoring, n_jobs=-1)

    pi = (
    pd.DataFrame(
    {
        "feature": x_test.columns,
        "importance_mean": perm.importances_mean,
        "importance_std": perm.importances_std,
    }
    )
    .sort_values("importance_mean", ascending=False)
    .reset_index(drop=True)
    )

    display(pi.head(10))

    if save:
        top_json_path = f"{dir_path}/permutation_importance.json"
        with open(top_json_path, "w", encoding="utf-8") as f:
            json.dump(pi.head(10).to_dict(orient="records"), f, indent=2, ensure_ascii=False)

    topk = 15
    plt.figure(figsize=(10, 6))
    plt.barh(
        pi.loc[: topk - 1, "feature"][::-1],
        pi.loc[: topk - 1, "importance_mean"][::-1],
        xerr=pi.loc[: topk - 1, "importance_std"][::-1],
    )
    plt.title(f"Permutation importance — {name} — scoring={scoring}")
    plt.tight_layout()
    if save: 
        plt.savefig(f"{dir_path}/permutation_importance.png", dpi=200, bbox_inches="tight")
    plt.show()


def do_learning_curve(model=None,x_train=None, y_train=None, name="NOM_MODEL", cv=5, scoring="balanced_accuracy", dir_name="learning_curves", version="v1", save=True):
    if save:
        name_x = re.sub(r"\s+", "_", name)
        dir_path=dir_name+"/"+name_x+"_Results_"+version

        path = Path(dir_path)
        path.mkdir(parents=True, exist_ok=True)


    cv_lc = cv if cv is not None else 5
    train_sizes = np.linspace(0.1, 1.0, 6)

    train_sizes_abs, train_scores, val_scores = learning_curve(
        model,
        x_train,
        y_train,
        cv=cv_lc,
        scoring=scoring,
        train_sizes=train_sizes,
        n_jobs=-1,
        shuffle=True,
        random_state=33,
    )

    train_mean = train_scores.mean(axis=1)
    train_std = train_scores.std(axis=1)
    val_mean = val_scores.mean(axis=1)
    val_std = val_scores.std(axis=1)

    plt.figure(figsize=(8, 5))
    plt.title(f"Learning Curve - {name}")
    plt.xlabel("Training examples")
    plt.ylabel(scoring if scoring is not None else "Score")
    plt.grid(True, alpha=0.3)

    plt.plot(train_sizes_abs, train_mean, "o-", label="Train")
    plt.fill_between(train_sizes_abs, train_mean - train_std, train_mean + train_std, alpha=0.15)

    plt.plot(train_sizes_abs, val_mean, "o-", label="CV")
    plt.fill_between(train_sizes_abs, val_mean - val_std, val_mean + val_std, alpha=0.15)

    plt.legend(loc="best")
    plt.tight_layout()
    if save:
        plt.savefig(f"{dir_path}/{name}_learning_curve.png", dpi=200, bbox_inches="tight")
    plt.show()