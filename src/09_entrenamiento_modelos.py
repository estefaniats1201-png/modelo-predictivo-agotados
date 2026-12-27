"""Etapa 09: entrenamiento por grupos (común, ACA 1, proyecto de grado).
SOLO lee entrenamiento y validación de la etapa 08. No abre prueba.
Los umbrales de clasificación maximizan F1 en validación; empate: mayor umbral.
Los modelos y preprocesadores ajustados son privados. No son probabilidades calibradas.
"""
import argparse
import csv
import json
import os
import tempfile
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
    f1_score, mean_absolute_error, mean_squared_error, precision_recall_curve,
    precision_score, r2_score, recall_score, roc_auc_score)

RAIZ = Path(__file__).resolve().parent.parent
PRIV = RAIZ / "datos_privados" / "procesados"
EVID = RAIZ / "evidencias"
SEED = 42
HILOS = min(4, os.cpu_count() or 1)
CAMPOS = ["modelo", "tarea", "particion", "registros", "roc_auc", "average_precision",
          "exactitud", "precision", "sensibilidad", "f1", "especificidad", "vn", "fp", "fn", "vp",
          "umbral", "tipo_puntuacion", "mae_pp", "rmse_pp", "r2",
          "predicciones_fuera_0_100", "segundos_ajuste", "advertencias_convergencia"]


def cargar(tarea, parte):
    # Protección explícita contra consultar prueba en esta fase.
    if parte not in ("entrenamiento", "validacion"):
        raise ValueError("La etapa 09 no consulta prueba.")
    with np.load(PRIV / f"08_{tarea}_{parte}.npz", allow_pickle=False) as f:
        X, y, base = f["X"], f["y"], f["baseline"]
        q = f["quincena_objetivo"]
    if X.shape[0] != len(y) or len(base) != len(y) or not len(y):
        raise ValueError("Dimensiones de entrada no válidas.")
    if not (np.isfinite(X).all() and np.isfinite(y).all() and np.isfinite(base).all()):
        raise ValueError("Datos no finitos.")
    a, b = (2, 42) if parte == "entrenamiento" else (43, 52)
    if not np.all((q >= f"Q{a:03d}") & (q <= f"Q{b:03d}")):
        raise ValueError("Particion temporal inconsistente.")
    if tarea == "clasificacion" and set(np.unique(y)) != {0, 1}:
        raise ValueError("Se requieren ambas clases.")
    return X, y, base


def umbral_f1(y, score):
    p, r, thr = precision_recall_curve(y, score)
    p, r = p[:-1], r[:-1]
    f = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) > 0)
    # Precision-recall_curve ordena los umbrales de menor a mayor.
    i = np.flatnonzero(np.isclose(f, f.max(), rtol=0, atol=1e-12))[-1]
    return float(thr[i])


def metricas_clas(nombre, y, score, umbral, tipo, segundos=0, avisos=0):
    pred = (score >= umbral).astype(np.int8)
    vn, fp, fn, vp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(modelo=nombre, tarea="clasificacion", particion="validacion", registros=len(y),
                roc_auc=roc_auc_score(y, score), average_precision=average_precision_score(y, score),
                exactitud=accuracy_score(y, pred), precision=precision_score(y, pred, zero_division=0),
                sensibilidad=recall_score(y, pred, zero_division=0), f1=f1_score(y, pred, zero_division=0),
                especificidad=vn / (vn + fp), vn=int(vn), fp=int(fp), fn=int(fn), vp=int(vp),
                umbral=umbral, tipo_puntuacion=tipo, segundos_ajuste=round(segundos, 3),
                advertencias_convergencia=avisos)


def metricas_reg(nombre, y, pred, segundos=0, avisos=0):
    return dict(modelo=nombre, tarea="regresion_ACA", particion="validacion", registros=len(y),
                mae_pp=mean_absolute_error(y, pred), rmse_pp=np.sqrt(mean_squared_error(y, pred)),
                r2=r2_score(y, pred), predicciones_fuera_0_100=int(((pred < 0) | (pred > 100)).sum()),
                segundos_ajuste=round(segundos, 3), advertencias_convergencia=avisos)


def ajustar(modelo, X, y):
    inicio = time.perf_counter()
    with warnings.catch_warnings(record=True) as capturadas:
        warnings.simplefilter("always")
        modelo.fit(X, y)
    cantidad = sum(issubclass(w.category, ConvergenceWarning) for w in capturadas)
    for w in capturadas:
        print(f"AVISO {w.category.__name__}: {w.message}")
    return time.perf_counter() - inicio, cantidad


def modelos_clas(grupo, y):
    if grupo == "comun":
        return [
            ("regresion_logistica", LogisticRegression(C=1.0, solver="lbfgs",
             class_weight="balanced", max_iter=1500, random_state=SEED),
             "predict_proba", {"C": 1.0, "solver": "lbfgs", "class_weight": "balanced", "max_iter": 1500}),
            ("random_forest", RandomForestClassifier(n_estimators=100, max_depth=12,
             min_samples_leaf=20, class_weight="balanced", random_state=SEED, n_jobs=HILOS),
             "predict_proba", {"n_estimators": 100, "max_depth": 12, "min_samples_leaf": 20,
                              "class_weight": "balanced", "n_jobs": HILOS}),
        ]
    if grupo == "aca":
        return [("svm_lineal", LinearSVC(C=1.0, dual=False, class_weight="balanced",
                 max_iter=5000, random_state=SEED), "decision_function",
                 {"C": 1.0, "dual": False, "class_weight": "balanced", "max_iter": 5000})]
    from xgboost import XGBClassifier
    peso = float((y == 0).sum() / (y == 1).sum())
    parametros = dict(n_estimators=200, max_depth=4, learning_rate=0.05, min_child_weight=5,
        subsample=0.85, colsample_bytree=0.9, objective="binary:logistic", eval_metric="logloss",
        scale_pos_weight=peso, tree_method="hist", random_state=SEED, n_jobs=HILOS)
    return [("xgboost", XGBClassifier(**parametros), "predict_proba", parametros)]


def imprimir(r):
    if r["tarea"] == "clasificacion":
        print(f'{r["modelo"]}: AUC={r["roc_auc"]:.6f} | AP={r["average_precision"]:.6f} | '
              f'F1={r["f1"]:.6f} | precision={r["precision"]:.6f} | sensibilidad={r["sensibilidad"]:.6f} | '
              f'umbral={r["umbral"]:.6f} | segundos={r["segundos_ajuste"]:.3f}')
    else:
        print(f'{r["modelo"]}: MAE={r["mae_pp"]:.6f} pp | RMSE={r["rmse_pp"]:.6f} pp | '
              f'R2={r["r2"]:.6f} | fuera de 0-100={r["predicciones_fuera_0_100"]}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--grupo", choices=["comun", "aca", "grado"], default="comun")
    grupo = parser.parse_args().grupo
    nombres = {"comun": ["regresion_logistica", "random_forest"],
               "aca": ["svm_lineal", "regresion_lineal"], "grado": ["xgboost"]}[grupo]
    reporte = EVID / f"09_validacion_{grupo}.csv"
    config = EVID / f"09_configuracion_{grupo}.json"
    destino = {f"09_modelo_{n}.joblib": PRIV / f"09_modelo_{n}.joblib" for n in nombres}
    destino[reporte.name] = reporte
    destino[config.name] = config
    if any(p.exists() for p in destino.values()):
        raise FileExistsError("Ya existe una salida de este grupo. No se sobrescribe.")
    print(f"INICIANDO ENTRENAMIENTO GRUPO {grupo.upper()} (SIN ABRIR PRUEBA)")
    X, y, _ = cargar("clasificacion", "entrenamiento")
    Xv, yv, basev = cargar("clasificacion", "validacion")
    if X.shape[1] != Xv.shape[1]:
        raise ValueError("Columnas inconsistentes.")
    filas = []
    configuraciones = {"grupo": grupo, "semilla": SEED, "criterio_umbral": "max_F1_validacion",
                        "desempate": "mayor_umbral", "modelos": {}}
    if grupo == "comun":
        filas.extend([metricas_clas("baseline_persistencia", yv, basev, 0.5, "estado_actual"),
                      metricas_clas("baseline_mayoritaria", yv, np.full(len(yv), y.mean()),
                                   0.5, "prevalencia_entrenamiento")])
        for row in filas:
            imprimir(row)
    with tempfile.TemporaryDirectory(prefix=f"09_{grupo}_", dir=PRIV) as td:
        temp = Path(td)
        for nombre, modelo, metodo, parametros in modelos_clas(grupo, y):
            print(f"Entrenando {nombre} con {len(y):,} registros...", flush=True)
            segundos, avisos = ajustar(modelo, X, y)
            if not np.array_equal(modelo.classes_, [0, 1]):
                raise ValueError("Orden de clases inesperado.")
            score = modelo.predict_proba(Xv)[:, 1] if metodo == "predict_proba" else modelo.decision_function(Xv)
            if not np.isfinite(score).all():
                raise ValueError("Puntuaciones no finitas.")
            umbral = umbral_f1(yv, score)
            row = metricas_clas(nombre, yv, score, umbral, metodo, segundos, avisos)
            filas.append(row)
            imprimir(row)
            bundle = dict(modelo=modelo, tarea="clasificacion", metodo_puntuacion=metodo,
                          umbral=umbral, columnas=X.shape[1], parametros=parametros)
            joblib.dump(bundle, temp / f"09_modelo_{nombre}.joblib")
            configuraciones["modelos"][nombre] = {"parametros": parametros, "umbral_validacion": umbral,
                                                   "tipo_puntuacion": metodo, "convergencia_avisos": avisos}
        if grupo == "aca":
            Xr, yr, _ = cargar("regresion_ACA", "entrenamiento")
            Xrv, yrv, brv = cargar("regresion_ACA", "validacion")
            if Xr.shape[1] != Xrv.shape[1]:
                raise ValueError("Columnas inconsistentes en regresión.")
            print(f"Entrenando regresion_lineal con {len(yr):,} registros...", flush=True)
            modelo = LinearRegression()
            segundos, avisos = ajustar(modelo, Xr, yr)
            pred = modelo.predict(Xrv)  # sin recorte: evaluar regresión lineal original
            nuevas = [metricas_reg("baseline_tasa_actual", yrv, brv),
                      metricas_reg("baseline_media_entrenamiento", yrv, np.full(len(yrv), yr.mean())),
                      metricas_reg("regresion_lineal", yrv, pred, segundos, avisos)]
            for row in nuevas:
                filas.append(row)
                imprimir(row)
            joblib.dump(dict(modelo=modelo, tarea="regresion_ACA", columnas=Xr.shape[1],
                             media_entrenamiento=float(yr.mean()), parametros={"fit_intercept": True}),
                        temp / "09_modelo_regresion_lineal.joblib")
            configuraciones["modelos"]["regresion_lineal"] = {"parametros":{"fit_intercept":True},
                                                               "predicciones_recortadas":False}
        with (temp / reporte.name).open("x", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=CAMPOS, delimiter=";")
            w.writeheader()
            w.writerows(filas)
        with (temp / config.name).open("x", encoding="utf-8") as f:
            json.dump(configuraciones, f, indent=2, ensure_ascii=False)
        for n, p in destino.items():
            (temp / n).rename(p)
    print("RESULTADO: MODELOS AJUSTADOS Y UMBRALES FIJADOS CON VALIDACION")
    print("No se abrio ni evaluo el conjunto de prueba.")
    print(f"Evidencias: {reporte.name}, {config.name}. Modelos PRIVADOS.")


if __name__ == "__main__":
    main()
