"""Etapa 07: matrices supervisadas PRIVADAS, sin imputación ni entrenamiento.
Clasificación: proyecto de grado + ACA 1; regresión: solo ACA 1.
Cada objetivo corresponde exactamente a Q(t+1), observado para esa unidad.
Las variables se calculan exclusivamente con información disponible hasta t.
Entradas y salidas de datos siguen siendo privadas. Requiere pyarrow.
"""
import csv
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq

RAIZ = Path(__file__).resolve().parent.parent
PRIV = RAIZ / "datos_privados" / "procesados"
EVID = RAIZ / "evidencias"
BASE = PRIV / "05_base_analitica_privada.parquet"
REF = EVID / "06_resumen_eda.csv"
DEST = {
    "clas": PRIV / "07_matriz_clasificacion_privada.parquet",
    "reg": PRIV / "07_matriz_regresion_ACA_privada.parquet",
    "resumen": EVID / "07_ingenieria_caracteristicas.csv",
    "periodos": EVID / "07_distribucion_objetivos_quincena.csv",
}
BASE_CAMPOS = ["pdv_id", "sku_id", "categoria_id", "quincena_id", "estado_agotado"]
CAMPOS_CLAS = [
    ("pdv_id", pa.string()), ("sku_id", pa.string()),
    ("quincena_t", pa.string()), ("quincena_objetivo", pa.string()),
    ("categoria_t", pa.string()), ("estado_t", pa.int8()),
    ("n_obs_4q", pa.int8()), ("tasa_agotados_4q", pa.float64()),
    ("quincenas_desde_agotado", pa.int16()), ("estado_t_1", pa.int8()),
    ("objetivo_agotado", pa.int8()),
]
CAMPOS_REG = [
    ("pdv_id", pa.string()), ("quincena_t", pa.string()),
    ("quincena_objetivo", pa.string()),
    ("tasa_agotados_t", pa.float64()), ("productos_observados_t", pa.int32()),
    ("tasa_agotados_4q", pa.float64()), ("observaciones_4q", pa.int32()),
    ("quincenas_observadas_4q", pa.int8()), ("tasa_agotados_t_1", pa.float64()),
    ("objetivo_tasa_agotados_pct", pa.float64()),
]
LIMITE = 20000


def qid(q):
    return f"Q{q:03d}"


def escribir_csv(ruta, campos, filas):
    with ruta.open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(campos)
        w.writerows(filas)


def vaciar(writer, filas, schema):
    if filas:
        tabla = pa.Table.from_arrays(
            [pa.array(col, type=campo.type) for col, campo in zip(zip(*filas), schema)],
            schema=schema,
        )
        writer.write_table(tabla)
        filas.clear()


def comprobar(ref, k, n):
    if int(ref[k]) != n:
        raise ValueError(f"No concilia la etapa 06: {k}.")


def main():
    if any(p.exists() for p in DEST.values()):
        raise FileExistsError("Existe al menos una salida 07; no se sobrescribe.")
    with REF.open(encoding="utf-8-sig", newline="") as f:
        ref = {r["indicador"]: r["resultado"] for r in csv.DictReader(f, delimiter=";")}
    if int(ref["clave_duplicada_detectada"]) != 0:
        raise ValueError("La etapa 06 registra duplicados.")
    print("INICIANDO INGENIERIA DE CARACTERISTICAS COMUN Y ACA 1")
    # Un registro por par: periodo, último agotado observado, historia de 4q, features.
    pares = {}
    # Cada agregado PDV/quincena: [n productos observados, n agotados].
    agregados = defaultdict(lambda: [0, 0])
    trans = Counter()
    conteos_q = defaultdict(Counter)
    total = agotados = n_clas = n_reg = 0
    falta_ultimo_agotado = falta_previo = falta_reg_previa = 0
    anterior_orden = None
    schema_c = pa.schema(CAMPOS_CLAS)
    schema_r = pa.schema(CAMPOS_REG)
    with tempfile.TemporaryDirectory(prefix="07_", dir=PRIV) as td:
        tmp = {k: Path(td) / v.name for k, v in DEST.items()}
        filas = []
        pf = pq.ParquetFile(BASE)
        try:
            if pf.schema_arrow.names != BASE_CAMPOS:
                raise ValueError("Esquema de entrada no corresponde a etapa 05A.")
            with pq.ParquetWriter(tmp["clas"], schema_c, compression="snappy") as writer:
                for lote in pf.iter_batches(batch_size=65536):
                    columnas = lote.to_pydict()
                    for pdv, sku, cat, qstr, estado in zip(
                        *(columnas[k] for k in BASE_CAMPOS)
                    ):
                        if not pdv or not sku or not cat or not qstr or estado not in (0, 1):
                            raise ValueError("Observacion invalida en la base 05A.")
                        q = int(qstr[1:])
                        if qstr != qid(q) or not 1 <= q <= 65:
                            raise ValueError("Periodo invalido.")
                        orden = (q, pdv, sku)
                        if anterior_orden is not None and orden <= anterior_orden:
                            raise ValueError("Orden inesperado o clave duplicada.")
                        anterior_orden = orden
                        total += 1
                        agotados += estado
                        if total % 500000 == 0:
                            print(f"Observaciones analizadas: {total:,}")
                        grup = agregados[(q, pdv)]
                        grup[0] += 1
                        grup[1] += estado
                        key = (pdv, sku)
                        previo = pares.get(key)
                        historia = ()
                        ultimo_agotado = None
                        estado_previo = None
                        if previo is not None:
                            q_previo, ultimo_agotado, historia, feats = previo
                            # Solo etiquetar t si existe observación del MISMO par en t+1.
                            if q == q_previo + 1:
                                estado_previo = feats[1]
                                filas.append((pdv, sku, qid(q_previo), qstr, *feats, estado))
                                n_clas += 1
                                trans[(estado_previo, estado)] += 1
                                conteos_q[q]["clas_total"] += 1
                                conteos_q[q]["clas_agotados"] += estado
                                falta_ultimo_agotado += feats[4] is None
                                falta_previo += feats[5] is None
                                if len(filas) >= LIMITE:
                                    vaciar(writer, filas, schema_c)
                        historia = tuple((h, e) for h, e in historia if h >= q - 3) + ((q, estado),)
                        if estado == 1:
                            ultimo_agotado = q
                        feats = (
                            cat, estado, len(historia),
                            sum(e for _, e in historia) / len(historia),
                            q - ultimo_agotado if ultimo_agotado is not None else None,
                            estado_previo,
                        )
                        pares[key] = (q, ultimo_agotado, historia, feats)
                vaciar(writer, filas, schema_c)
        finally:
            pf.close()

        comprobar(ref, "registros_finales", total)
        comprobar(ref, "agotados", agotados)
        comprobar(ref, "disponibles", total - agotados)
        comprobar(ref, "pares_pdv_sku_distintos", len(pares))
        comprobar(ref, "transiciones_consecutivas_observadas", n_clas)
        for k, nombre in [
            ((1, 1), "agotado_a_agotado"), ((1, 0), "agotado_a_disponible"),
            ((0, 1), "disponible_a_agotado"), ((0, 0), "disponible_a_disponible"),
        ]:
            comprobar(ref, nombre, trans[k])
        if n_clas == 0:
            raise ValueError("No hay ejemplos de clasificación etiquetados.")
        n_pares = len(pares)
        pares.clear()
        print("Clasificacion conciliada con las transiciones EDA.")
        print("Construyendo objetivo continuo de tasa observada por PDV (ACA 1)...")

        # Tasas de regresión en escala 0–100. La tasa histórica es ponderada por observaciones.
        # No se presupone disponibilidad en periodos sin registros.
        with pq.ParquetWriter(tmp["reg"], schema_r, compression="snappy") as writer:
            for (q, pdv), (n, a) in sorted(agregados.items()):
                siguiente = agregados.get((q + 1, pdv))
                if siguiente is None:
                    continue
                historico = [agregados[(j, pdv)] for j in range(max(1, q - 3), q + 1)
                             if (j, pdv) in agregados]
                n_hist = sum(p[0] for p in historico)
                a_hist = sum(p[1] for p in historico)
                previa = agregados.get((q - 1, pdv))
                tasa_previa = 100 * previa[1] / previa[0] if previa is not None else None
                objetivo = 100 * siguiente[1] / siguiente[0]
                filas.append((pdv, qid(q), qid(q + 1), 100 * a / n, n,
                    100 * a_hist / n_hist, n_hist, len(historico), tasa_previa, objetivo))
                n_reg += 1
                falta_reg_previa += tasa_previa is None
                conteos_q[q + 1]["reg_total"] += 1
                if len(filas) >= LIMITE:
                    vaciar(writer, filas, schema_r)
            vaciar(writer, filas, schema_r)

        if n_reg == 0:
            raise ValueError("No hay ejemplos de regresión etiquetados.")
        for k, esquema, n in [("clas", schema_c, n_clas), ("reg", schema_r, n_reg)]:
            meta = pq.ParquetFile(tmp[k])
            try:
                if meta.metadata.num_rows != n or not meta.schema_arrow.equals(esquema):
                    raise ValueError("El archivo de salida no concilia.")
            finally:
                meta.close()

        positivos = trans[(0, 1)] + trans[(1, 1)]
        resumen = [
            ("registros_base_analitica", total),
            ("pares_pdv_sku_distintos", n_pares),
            ("clas_registros_etiquetados", n_clas),
            ("clas_observaciones_sin_objetivo_t1", total - n_clas),
            ("clas_objetivo_agotado_1", positivos),
            ("clas_objetivo_disponible_0", n_clas - positivos),
            ("clas_tasa_objetivo_agotado_pct", round(100 * positivos / n_clas, 4)),
            ("clas_features_antes_codificacion", 6),
            ("clas_sin_agotado_previo_observado", falta_ultimo_agotado),
            ("clas_sin_estado_en_t_menos_1", falta_previo),
            ("pdv_quincenas_observadas", len(agregados)),
            ("reg_registros_etiquetados", n_reg),
            ("reg_pdv_quincenas_sin_objetivo_t1", len(agregados) - n_reg),
            ("reg_features_antes_codificacion", 6),
            ("reg_sin_tasa_en_t_menos_1", falta_reg_previa),
            ("conciliacion_eda_clasificacion", 1),
        ]
        escribir_csv(tmp["resumen"], ["indicador", "resultado"], resumen)
        escribir_csv(tmp["periodos"], ["quincena_objetivo", "clas_total",
            "clas_agotados", "clas_disponibles", "reg_total"],
            ((qid(q), conteos_q[q]["clas_total"], conteos_q[q]["clas_agotados"],
              conteos_q[q]["clas_total"] - conteos_q[q]["clas_agotados"],
              conteos_q[q]["reg_total"]) for q in range(2, 66)))
        for k in DEST:
            tmp[k].rename(DEST[k])

    print("\n" + "=" * 58)
    print("RESUMEN INGENIERIA DE CARACTERISTICAS")
    print("=" * 58)
    for k, v in resumen:
        print(f"{k}: {v:,}" if isinstance(v, int) else f"{k}: {v}")
    print("RESULTADO: MATRICES CONCILIADAS; SIN IMPUTACION NI ENTRENAMIENTO")
    print("Matrices PRIVADAS: clasificacion (ambos) y regresion (solo ACA 1).")
    print("Evidencias: 07_ingenieria_caracteristicas.csv, 07_distribucion_objetivos_quincena.csv")
    print("La base 05A permanece intacta.")


if __name__ == "__main__":
    main()
