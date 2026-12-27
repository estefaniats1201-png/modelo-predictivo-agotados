"""
Modelo predictivo de agotados - Etapa 3: perfilamiento de calidad.
Lee el consolidado PRIVADO sin modificarlo. Emite métricas agregadas.
Las reglas de inclusión son provisionales hasta revisión del equipo.
Emplea SQLite temporal local para verificar duplicados sin cargar toda
la base en memoria. Requiere espacio local libre; no publica datos.
"""

import csv
from configuracion import cargar_configuracion, meses_del_periodo
import sqlite3
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from decimal import Decimal, InvalidOperation

RAIZ = Path(__file__).resolve().parent.parent
CONFIG = cargar_configuracion(RAIZ)
PRIVADOS = RAIZ / "datos_privados" / "procesados"
EVIDENCIAS = RAIZ / "evidencias"
ORIGEN = PRIVADOS / "02_consolidado_normalizado.csv"

CAMPOS = [
    "pdv_original", "fecha_observacion", "producto_original",
    "estado_original", "categoria_original", "causal_original",
    "indicador_agotado", "codigo_producto_original", "quincena_powerbi",
]
PROCEDENCIA = ["archivo_origen", "fila_origen"]
REFERENCIAS = CONFIG["referencias"]
LOTE = 10_000
QUINCENAS = {f"Q{i:03d}" for i in range(1, 66)}


def texto(x):
    return (x or "").strip()


def estado_binario(value, causal):
    v, c = texto(value).casefold(), texto(causal).casefold()
    if v == "false" and c == "agotado":
        return 1, "incluido_agotado"
    if v == "true" and c == "":
        return 0, "incluido_disponible"
    if c not in ("", "agotado"):
        return None, "excluido_otras_causales"
    if v not in ("true", "false"):
        return None, "excluido_value_invalido"
    return None, "excluido_contradiccion_value_causal"


def indicador_binario(x):
    x = texto(x)
    if not x:
        return None, "faltante"
    try:
        n = Decimal(x)
        if n == 0 or n == 1:
            return int(n), "valido"
    except (InvalidOperation, ValueError):
        pass
    return None, "no_binario"


def escribir_csv(ruta, filas, campos):
    with ruta.open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=campos, delimiter=";")
        w.writeheader()
        w.writerows(filas)


def resumen_duplicados(con):
    columnas = ", ".join(f"c{i}" for i in range(len(CAMPOS)))
    return con.execute(f"""
        SELECT COUNT(*), COALESCE(SUM(n),0), COALESCE(SUM(n-1),0)
        FROM (SELECT COUNT(*) n FROM obs GROUP BY {columnas}
              HAVING COUNT(*) > 1)
    """).fetchone()


def resumen_clave(con, producto):
    # producto se selecciona solo de dos columnas internas fijas.
    assert producto in ("codigo", "nombre")
    return con.execute(f"""
        SELECT COUNT(*), COALESCE(SUM(n),0), COALESCE(SUM(n-1),0),
               COALESCE(SUM(CASE WHEN minimo<>maximo THEN 1 ELSE 0 END),0)
        FROM (SELECT COUNT(*) n, MIN(estado) minimo, MAX(estado) maximo
              FROM obs
              WHERE pdv<>'' AND {producto}<>'' AND q<>''
              GROUP BY pdv,{producto},q HAVING COUNT(*)>1)
    """).fetchone()


def main():
    if not ORIGEN.is_file():
        raise SystemExit("No se encuentra el consolidado privado de la etapa 02.")
    EVIDENCIAS.mkdir(parents=True, exist_ok=True)
    salidas = [
        EVIDENCIAS / "03_perfilamiento_resumen.csv",
        EVIDENCIAS / "03_perfilamiento_faltantes.csv",
        EVIDENCIAS / "03_perfilamiento_quincenas.csv",
    ]
    if any(p.exists() for p in salidas):
        raise SystemExit("Ya existe evidencia 03. Conserva la anterior antes de repetir.")

    conteos = Counter()
    faltantes_total, faltantes_validos = Counter(), Counter()
    periodos = defaultdict(Counter)
    pdvs, codigos, nombres, categorias = set(), set(), set(), set()
    nombre_codigos, codigo_nombres, codigo_categorias = (
        defaultdict(set), defaultdict(set), defaultdict(set)
    )
    lote = []

    # Base temporal bajo la carpeta privada: solo registros incluidos.
    # Se retira al terminar normalmente, incluso ante excepciones.
    with tempfile.TemporaryDirectory(prefix="perfil_temp_", dir=PRIVADOS) as td:
        con = sqlite3.connect(Path(td) / "perfil.sqlite")
        try:
            con.execute("PRAGMA journal_mode=OFF")
            con.execute("PRAGMA synchronous=OFF")
            con.execute("PRAGMA temp_store=FILE")
            cols = ", ".join(f"c{i} TEXT NOT NULL" for i in range(len(CAMPOS)))
            con.execute(
                f"CREATE TABLE obs ({cols}, pdv TEXT, codigo TEXT, "
                "nombre TEXT, q TEXT, estado INTEGER)"
            )
            insertar = "INSERT INTO obs VALUES (" + ",".join("?" for _ in range(14)) + ")"

            print("INICIANDO PERFILAMIENTO DE CALIDAD", flush=True)
            with ORIGEN.open(encoding="utf-8-sig", newline="") as f:
                lector = csv.DictReader(f)
                if lector.fieldnames != CAMPOS + PROCEDENCIA:
                    raise ValueError("La estructura del consolidado no coincide con la etapa 02.")
                for r in lector:
                    if None in r or any(r.get(c) is None for c in CAMPOS + PROCEDENCIA):
                        raise ValueError("Se encontró una fila CSV con estructura inválida.")
                    conteos["registros_totales"] += 1
                    for c in CAMPOS:
                        if not texto(r[c]):
                            faltantes_total[c] += 1

                    q = texto(r["quincena_powerbi"]).upper()
                    q_periodo = q if q in QUINCENAS else "QUINCENA_INVALIDA"
                    periodos[q_periodo]["registros_totales"] += 1
                    y, motivo = estado_binario(r["estado_original"], r["causal_original"])
                    conteos[motivo] += 1
                    periodos[q_periodo][motivo] += 1

                    if y is None:
                        conteos["registros_excluidos"] += 1
                        continue
                    conteos["registros_incluidos"] += 1
                    conteos["agotados" if y == 1 else "disponibles"] += 1
                    for c in CAMPOS:
                        if not texto(r[c]):
                            faltantes_validos[c] += 1

                    pdv, codigo, nombre, cat = (
                        texto(r["pdv_original"]),
                        texto(r["codigo_producto_original"]),
                        texto(r["producto_original"]),
                        texto(r["categoria_original"]),
                    )
                    if not pdv or not codigo or not cat:
                        conteos["incluidos_algun_identificador_faltante"] += 1
                    if pdv:
                        pdvs.add(pdv)
                    if codigo:
                        codigos.add(codigo)
                    if nombre:
                        nombres.add(nombre)
                    if cat:
                        categorias.add(cat)
                    if nombre and codigo:
                        nombre_codigos[nombre].add(codigo)
                        codigo_nombres[codigo].add(nombre)
                    if codigo and cat:
                        codigo_categorias[codigo].add(cat)

                    binario, tipo = indicador_binario(r["indicador_agotado"])
                    if tipo == "faltante":
                        conteos["indicador_agotado_faltante_en_incluidos"] += 1
                    elif tipo != "valido":
                        conteos["indicador_agotado_no_binario_en_incluidos"] += 1
                    elif binario != y:
                        conteos["indicador_agotado_contradictorio_en_incluidos"] += 1

                    lote.append(tuple(r[c] for c in CAMPOS) + (pdv, codigo, nombre, q, y))
                    if len(lote) >= LOTE:
                        con.executemany(insertar, lote)
                        con.commit()
                        lote.clear()
                    if conteos["registros_incluidos"] % 500_000 == 0:
                        print(f"Registros incluidos revisados: {conteos['registros_incluidos']:,}", flush=True)

            if lote:
                con.executemany(insertar, lote)
                con.commit()

            if conteos["registros_totales"] != REFERENCIAS["registros_totales"]:
                raise ValueError("El total del consolidado no coincide con la etapa 02.")

            print("Calculando duplicados exactos y combinaciones repetidas...", flush=True)
            grupos, involucrados, exceso = resumen_duplicados(con)
            conteos["grupos_duplicados_exactos_incluidos"] = grupos
            conteos["filas_en_grupos_duplicados_exactos_incluidos"] = involucrados
            conteos["duplicados_exactos_excedentes_incluidos"] = exceso

            for producto in ("codigo", "nombre"):
                grupos, involucrados, exceso, mixtos = resumen_clave(con, producto)
                prefijo = f"clave_pdv_{producto}_quincena"
                conteos[f"{prefijo}_grupos_repetidos"] = grupos
                conteos[f"{prefijo}_filas_en_grupos_repetidos"] = involucrados
                conteos[f"{prefijo}_filas_excedentes"] = exceso
                conteos[f"{prefijo}_grupos_con_ambos_estados"] = mixtos
        finally:
            con.close()

    conteos.update({
        "pdv_distintos": len(pdvs),
        "codigos_producto_distintos": len(codigos),
        "nombres_producto_distintos": len(nombres),
        "categorias_distintas": len(categorias),
        "incluidos_categoria_faltante": faltantes_validos["categoria_original"],
        "nombres_asociados_a_multiples_codigos": sum(len(v) > 1 for v in nombre_codigos.values()),
        "codigos_asociados_a_multiples_nombres": sum(len(v) > 1 for v in codigo_nombres.values()),
        "codigos_asociados_a_multiples_categorias": sum(len(v) > 1 for v in codigo_categorias.values()),
    })

    # Mostrar también las métricas cero.
    claves_fijas = [
        "incluido_agotado", "incluido_disponible", "excluido_otras_causales",
        "excluido_value_invalido", "excluido_contradiccion_value_causal",
        "incluidos_algun_identificador_faltante",
        "indicador_agotado_faltante_en_incluidos",
        "indicador_agotado_no_binario_en_incluidos",
        "indicador_agotado_contradictorio_en_incluidos",
    ]
    resumen = []
    for clave in dict.fromkeys(list(REFERENCIAS) + claves_fijas + list(conteos)):
        ref = REFERENCIAS.get(clave)
        resumen.append({
            "indicador": clave, "resultado": conteos[clave],
            "referencia_powerbi": "" if ref is None else ref,
            "diferencia": "" if ref is None else conteos[clave] - ref,
        })

    escribir_csv(salidas[0], resumen, ["indicador", "resultado", "referencia_powerbi", "diferencia"])
    escribir_csv(salidas[1], [
        {"variable": c, "faltantes_total": faltantes_total[c],
         "faltantes_incluidos": faltantes_validos[c]}
        for c in CAMPOS
    ], ["variable", "faltantes_total", "faltantes_incluidos"])
    filas_q = []
    for q, n in sorted(periodos.items()):
        a, d = n["incluido_agotado"], n["incluido_disponible"]
        filas_q.append({
            "quincena": q, "registros_totales": n["registros_totales"],
            "agotados": a, "disponibles": d, "incluidos": a+d,
            "excluidos": n["registros_totales"]-a-d,
        })
    escribir_csv(salidas[2], filas_q,
                 ["quincena", "registros_totales", "agotados", "disponibles", "incluidos", "excluidos"])

    print("\n" + "=" * 54)
    print("RESUMEN DE PERFILAMIENTO (SIN ELIMINAR REGISTROS)")
    print("=" * 54)
    for r in resumen:
        ref = r["referencia_powerbi"]
        sufijo = f" | diferencia con Power BI: {r['diferencia']:,}" if ref != "" else ""
        print(f"{r['indicador']}: {r['resultado']:,}{sufijo}")
    diferencias = [c for c, v in REFERENCIAS.items() if conteos[c] != v]
    print("REFERENCIAS:", "REVISAR DIFERENCIAS" if diferencias else "COINCIDEN")
    print("Evidencias agregadas generadas:", ", ".join(p.name for p in salidas))
    print("No se modifico el consolidado. No se eliminaron filas.")


if __name__ == "__main__":
    main()
