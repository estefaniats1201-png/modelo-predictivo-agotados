"""Etapa 05A — Proyecto de grado y ACA 1: conversión privada y validación.
No modifica el CSV ni cambia la desidentificación. Requiere pyarrow.
Comprueba igualdad de los cinco campos, fila a fila y en el mismo orden,
por lotes, además de los conteos contra la evidencia de la etapa 05.
"""
import csv
import sys
import tempfile
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as acsv
import pyarrow.parquet as pq

RAIZ = Path(__file__).resolve().parent.parent
PRIVADOS = RAIZ / "datos_privados" / "procesados"
EVIDENCIAS = RAIZ / "evidencias"
CSV = PRIVADOS / "05_base_analitica_privada.csv"
PARQUET = PRIVADOS / "05_base_analitica_privada.parquet"
REF = EVIDENCIAS / "05_limpieza_y_desidentificacion.csv"
REPORTE = EVIDENCIAS / "05A_conversion_parquet.csv"
ESQUEMA = pa.schema([
    ("pdv_id", pa.string()), ("sku_id", pa.string()),
    ("categoria_id", pa.string()), ("quincena_id", pa.string()),
    ("estado_agotado", pa.int8()),
])
BLOQUE = 4 * 1024 * 1024


def lector():
    return acsv.open_csv(
        CSV,
        read_options=acsv.ReadOptions(block_size=BLOQUE),
        convert_options=acsv.ConvertOptions(
            column_types=ESQUEMA, strings_can_be_null=True,
            null_values=[""],
        ),
    )


def main():
    if PARQUET.exists() or REPORTE.exists():
        raise FileExistsError("Ya existe una salida 05A. No se sobrescribe.")
    with REF.open(encoding="utf-8-sig", newline="") as f:
        ref = {r["indicador"]: int(r["resultado"]) for r in csv.DictReader(f)}
    if ref["conciliacion_correcta"] != 1:
        raise ValueError("La etapa 05 no está conciliada.")
    with CSV.open(encoding="utf-8-sig", newline="") as f:
        if next(csv.reader(f)) != ESQUEMA.names:
            raise ValueError("Encabezados del CSV no coinciden con la etapa 05.")
    tam_csv = CSV.stat().st_size
    total = agotados = lotes = 0
    print("INICIANDO CONVERSION Y VALIDACION PARQUET")
    # Directorio temporal privado: los archivos incompletos no se publican.
    with tempfile.TemporaryDirectory(prefix="05A_", dir=PRIVADOS) as td:
        temporal = Path(td) / "base.parquet"
        with lector() as reader, pq.ParquetWriter(
            temporal, ESQUEMA, compression="snappy", use_dictionary=True
        ) as writer:
            for lote in reader:
                if not lote.schema.equals(ESQUEMA):
                    raise ValueError("El esquema del lote es inesperado.")
                if any(col.null_count for col in lote.columns):
                    raise ValueError("Se detectaron valores nulos; revisar etapa 05.")
                estados = lote.column(4)
                if len(estados) == 0:
                    continue
                if pc.min(estados).as_py() < 0 or pc.max(estados).as_py() > 1:
                    raise ValueError("Estado distinto de 0 o 1.")
                total += lote.num_rows
                agotados += pc.sum(estados).as_py()
                writer.write_batch(lote, row_group_size=lote.num_rows)
                lotes += 1

        if total == 0 or (total, agotados, total - agotados) != (
            ref["registros_finales"], ref["agotados_finales"],
            ref["disponibles_finales"],
        ):
            raise ValueError("Conteos distintos de la evidencia de etapa 05.")

        print("Verificando cada fila, campo y orden con una segunda lectura...")
        revisados = grupos = 0
        pf = pq.ParquetFile(temporal)
        try:
            if not pf.schema_arrow.equals(ESQUEMA):
                raise ValueError("Esquema Parquet inesperado.")
            if pf.metadata.num_rows != total or pf.num_row_groups != lotes:
                raise ValueError("Conteo de filas o grupos no coincide.")
            with lector() as reader:
                for lote in reader:
                    if not lote.num_rows:
                        continue
                    esperado = pa.Table.from_batches([lote])
                    obtenido = pf.read_row_group(grupos)
                    if not esperado.equals(obtenido):
                        raise ValueError("Diferencia de contenido entre CSV y Parquet.")
                    revisados += lote.num_rows
                    grupos += 1
        finally:
            pf.close()
        if revisados != total or grupos != lotes:
            raise ValueError("Validación incompleta.")
        tam_parquet = temporal.stat().st_size
        indicadores = [
            ("registros_csv", total),
            ("registros_parquet", revisados),
            ("diferencia_registros", total - revisados),
            ("agotados", agotados),
            ("disponibles", total - agotados),
            ("columnas", len(ESQUEMA)),
            ("filas_verificadas_campo_a_campo", revisados),
            ("equivalencia_contenido_y_orden", 1),
            ("bytes_csv", tam_csv),
            ("bytes_parquet", tam_parquet),
            ("reduccion_espacio_pct", round(100 * (1 - tam_parquet / tam_csv), 4)),
            ("compresion", "snappy"),
            ("version_python", sys.version.split()[0]),
            ("version_pyarrow", pa.__version__),
        ]
        # El informe solo contiene datos agregados; revisar antes de publicar.
        temporal.rename(PARQUET)
        try:
            with REPORTE.open("x", encoding="utf-8-sig", newline="") as f:
                w = csv.writer(f, delimiter=";")
                w.writerow(["indicador", "resultado"])
                w.writerows(indicadores)
        except Exception:
            PARQUET.unlink()
            raise

    print("\n" + "=" * 55)
    print("RESUMEN CONVERSION PARQUET")
    print("=" * 55)
    for clave, valor in indicadores:
        print(f"{clave}: {valor}")
    print("RESULTADO: EQUIVALENCIA CORRECTA")
    print("Parquet PRIVADO generado. CSV original conservado.")
    print("Evidencia agregada: 05A_conversion_parquet.csv")


if __name__ == "__main__":
    main()
