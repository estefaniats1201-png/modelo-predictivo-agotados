"""Etapa 08 — Proyecto de grado + ACA 1; regresión exclusivamente ACA 1.
Cortes fijos por quincena OBJETIVO: entrenamiento Q002-Q042,
validación Q043-Q052, prueba Q053-Q065. No se entrenan modelos aquí.
Los transformadores y la decisión de excluir el rezago inmediato se ajustan
solo con entrenamiento. No se rebalancean ni se modifican los objetivos.
Todos los artefactos de datos/preprocesadores se guardan en datos_privados.
"""
import csv
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RAIZ = Path(__file__).resolve().parent.parent
PRIV = RAIZ / "datos_privados" / "procesados"
EVID = RAIZ / "evidencias"
REF = EVID / "07_distribucion_objetivos_quincena.csv"

# Regla metodológica fijada antes de inspeccionar el entrenamiento individual.
UMBRAL_AUSENCIA = 0.90
TAREAS = {
    "clasificacion": {
        "entrada": PRIV / "07_matriz_clasificacion_privada.parquet",
        "llaves": ["pdv_id", "sku_id", "quincena_t"],
        "features": ["categoria_t", "estado_t", "n_obs_4q", "tasa_agotados_4q",
                     "quincenas_desde_agotado", "estado_t_1"],
        "categoricas": ["categoria_t"], "rezago": "estado_t_1",
        "objetivo": "objetivo_agotado", "metadatos": ["pdv_id", "sku_id", "quincena_t", "quincena_objetivo"],
        "baseline": "estado_t",
    },
    "regresion_ACA": {
        "entrada": PRIV / "07_matriz_regresion_ACA_privada.parquet",
        "llaves": ["pdv_id", "quincena_t"],
        "features": ["tasa_agotados_t", "productos_observados_t", "tasa_agotados_4q",
                     "observaciones_4q", "quincenas_observadas_4q", "tasa_agotados_t_1"],
        "categoricas": [], "rezago": "tasa_agotados_t_1",
        "objetivo": "objetivo_tasa_agotados_pct",
        "metadatos": ["pdv_id", "quincena_t", "quincena_objetivo"], "baseline": "tasa_agotados_t",
    },
}
PARTES = {"entrenamiento": (2, 42), "validacion": (43, 52), "prueba": (53, 65)}
REPORTE = EVID / "08_particion_temporal.csv"
VARIABLES = EVID / "08_preprocesamiento_variables.csv"


def escribir_csv(ruta, campos, filas):
    with ruta.open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(campos)
        w.writerows(filas)


def q_num(col):
    if not col.str.fullmatch(r"Q[0-9]{3}").all():
        raise ValueError("Identificador temporal inválido.")
    return col.str[1:].astype(int)


def validar_por_quincena(df, nombre, ref, objetivo):
    grupo = df.groupby("quincena_objetivo", observed=True)[objetivo]
    cantidad = grupo.size().reindex(ref.index, fill_value=0)
    campo = "clas_total" if nombre == "clasificacion" else "reg_total"
    if not np.array_equal(cantidad.to_numpy(), ref[campo].to_numpy()):
        raise ValueError(f"No concilia el volumen por quincena: {nombre}.")
    if nombre == "clasificacion":
        positivos = grupo.sum().reindex(ref.index, fill_value=0)
        if not np.array_equal(positivos.to_numpy(), ref["clas_agotados"].to_numpy()):
            raise ValueError("No concilia la clase positiva por quincena.")


def ejecutar_tarea(nombre, cfg, ref, temp, resumen, detalle):
    df = pd.read_parquet(cfg["entrada"])
    ycol = cfg["objetivo"]
    q = q_num(df["quincena_objetivo"])
    t = q_num(df["quincena_t"])
    if not ((q == t + 1) & q.between(2, 65)).all():
        raise ValueError("Objetivo no consecutivo o fuera del periodo.")
    if df.duplicated(cfg["llaves"]).any():
        raise ValueError("Claves duplicadas.")
    y = df[ycol].to_numpy(dtype=float)
    if not np.isfinite(y).all():
        raise ValueError("Objetivos ausentes o no finitos.")
    if nombre == "clasificacion" and not np.isin(y, [0, 1]).all():
        raise ValueError("Objetivo no binario.")
    if nombre != "clasificacion" and ((y < 0) | (y > 100)).any():
        raise ValueError("Tasa objetivo fuera del intervalo 0-100.")
    validar_por_quincena(df, nombre, ref, ycol)
    conjuntos = {p: df.loc[q.between(a, b)] for p, (a, b) in PARTES.items()}
    if sum(map(len, conjuntos.values())) != len(df):
        raise ValueError("La partición no concilia.")
    if any(len(d) == 0 for d in conjuntos.values()):
        raise ValueError("Existe una partición vacía.")
    train = conjuntos["entrenamiento"]
    if nombre == "clasificacion" and any(d[ycol].nunique() != 2 for d in conjuntos.values()):
        raise ValueError("Alguna partición de clasificación no contiene ambas clases.")

    # La exclusión se decide SOLO usando ausencias de entrenamiento.
    faltantes = train[cfg["features"]].isna().mean()
    quitar = cfg["rezago"] if faltantes[cfg["rezago"]] > UMBRAL_AUSENCIA else None
    features = [c for c in cfg["features"] if c != quitar]
    cats = [c for c in cfg["categoricas"] if c in features]
    nums = [c for c in features if c not in cats]
    if not 5 <= len(features) <= 10:
        raise ValueError("Número de variables fuera del requisito ACA.")
    for c in nums:
        # Las variables numéricas originales son no negativas; -1 distingue ausencia.
        valores = train[c].dropna().to_numpy(dtype=float)
        if not np.isfinite(valores).all() or (valores < 0).any():
            raise ValueError(f"Valores numéricos inesperados: {c}.")
    if cats and train[cats].isna().any().any():
        raise ValueError("Categoría ausente en entrenamiento.")

    transformadores = [
        ("num", Pipeline([
            ("imputacion", SimpleImputer(strategy="constant", fill_value=-1, add_indicator=True)),
            ("escala", StandardScaler()),
        ]), nums),
    ]
    if cats:
        transformadores.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cats))
    prep = ColumnTransformer(transformadores, remainder="drop", verbose_feature_names_out=True)
    prep.fit(train[features])
    cols = list(prep.get_feature_names_out())
    print(f"\n{nombre.upper()}: ajuste SOLO en entrenamiento, {len(features)} variables -> {len(cols)} columnas.")
    print(f"Rezago inmediato excluido: {quitar or 'ninguno'}")

    joblib.dump({"preprocesador": prep, "features": features, "columnas": cols},
                temp / f"08_{nombre}_preprocesador.joblib")
    for c in cfg["features"]:
        tratamiento = ("excluida_por_ausencia_entrenamiento" if c == quitar else
                       "one_hot" if c in cats else "imputacion_constante_-1_y_escalado")
        detalle.append((nombre, c, round(100 * float(faltantes[c]), 4),
                        int(c in features), tratamiento))
    for c in cols:
        detalle.append((nombre, c, "", "", "columna_transformada"))

    for parte, d in conjuntos.items():
        X = prep.transform(d[features]).astype(np.float32)
        yy = d[ycol].to_numpy(dtype=np.int8 if nombre == "clasificacion" else np.float64)
        if X.shape != (len(d), len(cols)) or not np.isfinite(X).all():
            raise ValueError("Matriz transformada no válida.")
        if cats:
            desconocidas = sum(int((~d[c].isin(train[c].unique())).sum()) for c in cats)
        else:
            desconocidas = 0
        extra = {c: d[c].to_numpy(dtype=str) for c in cfg["metadatos"]}
        np.savez_compressed(temp / f"08_{nombre}_{parte}.npz", X=X, y=yy,
                            baseline=d[cfg["baseline"]].to_numpy(dtype=float),
                            **extra)
        positivos = int(yy.sum()) if nombre == "clasificacion" else ""
        negativos = (len(d) - positivos) if nombre == "clasificacion" else ""
        tasa = round(100 * positivos / len(d), 4) if nombre == "clasificacion" else ""
        periodo = d["quincena_objetivo"]
        resumen.append((nombre, parte, len(d), positivos, negativos, tasa,
                        periodo.min(), periodo.max(), len(features), len(cols), desconocidas))
        print(f"{parte}: {len(d):,} filas | {X.shape[1]} columnas | positivos: {positivos}")


def main():
    ref = pd.read_csv(REF, sep=";", encoding="utf-8-sig").set_index("quincena_objetivo")
    if list(ref.index) != [f"Q{i:03d}" for i in range(2, 66)]:
        raise ValueError("La evidencia 07 no contiene los periodos esperados.")
    nombres = [f"08_{t}_{p}.npz" for t in TAREAS for p in PARTES]
    nombres += [f"08_{t}_preprocesador.joblib" for t in TAREAS]
    destinos = {n: PRIV / n for n in nombres}
    destinos.update({REPORTE.name: REPORTE, VARIABLES.name: VARIABLES})
    if any(p.exists() for p in destinos.values()):
        raise FileExistsError("Ya existe una salida 08; no se sobrescribe.")
    resumen, detalle = [], []
    print("INICIANDO PARTICION TEMPORAL Y PREPROCESAMIENTO")
    with tempfile.TemporaryDirectory(prefix="08_", dir=PRIV) as td:
        temp = Path(td)
        for nombre, cfg in TAREAS.items():
            ejecutar_tarea(nombre, cfg, ref, temp, resumen, detalle)
        escribir_csv(temp / REPORTE.name,
                     ["tarea", "particion", "registros", "agotados", "disponibles",
                      "tasa_agotados_pct", "primera_quincena_objetivo_observada",
                      "ultima_quincena_objetivo_observada", "features_entrada",
                      "columnas_transformadas", "categorias_desconocidas"], resumen)
        escribir_csv(temp / VARIABLES.name,
                     ["tarea", "variable", "ausencia_entrenamiento_pct", "incluida", "tratamiento"],
                     detalle)
        for n, destino in destinos.items():
            (temp / n).rename(destino)
    print("\nRESULTADO: PARTICIONES CONCILIADAS Y PREPROCESAMIENTO AJUSTADO SOLO EN ENTRENAMIENTO")
    print("No se entrenaron modelos. Validacion y prueba no ajustaron transformadores.")
    print("Matrices y transformadores: PRIVADOS.")
    print("Evidencias: 08_particion_temporal.csv, 08_preprocesamiento_variables.csv")


if __name__ == "__main__":
    main()
