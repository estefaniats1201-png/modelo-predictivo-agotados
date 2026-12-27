"""
Modelo predictivo de agotados - Etapa 5: limpieza y desidentificación.

Clave operativa confirmada por el equipo: nombre normalizado de producto.
Categoría: atributo observado en la última fecha válida de cada quincena.
Empates contradictorios de estado o categoría: cuarentena, sin imputación.

Entrada y correspondencias: PRIVADAS. No publicar los datos ni los mapas.
No modifica el consolidado ni los Excel originales.
Solo requiere la biblioteca estándar de Python.
"""

import csv
from configuracion import cargar_configuracion, meses_del_periodo
import re
import secrets
import sqlite3
import tempfile
import unicodedata
from collections import Counter
from datetime import date, datetime
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
CONFIG = cargar_configuracion(RAIZ)
PRIVADOS = RAIZ / "datos_privados" / "procesados"
MAPAS = RAIZ / "datos_privados" / "correspondencias"
EVIDENCIAS = RAIZ / "evidencias"
ORIGEN = PRIVADOS / "02_consolidado_normalizado.csv"
AUDITORIA = EVIDENCIAS / "04_validacion_producto_y_temporal.csv"

DESTINOS = {
    "base": PRIVADOS / "05_base_analitica_privada.csv",
    "cuarentena": PRIVADOS / "05_cuarentena_claves_privada.csv",
    "mapa": MAPAS / "05_correspondencias_privadas.csv",
    "resumen": EVIDENCIAS / "05_limpieza_y_desidentificacion.csv",
    "periodos": EVIDENCIAS / "05_distribucion_quincenas.csv",
}

CAMPOS = [
    "pdv_original", "fecha_observacion", "producto_original",
    "estado_original", "categoria_original", "causal_original",
    "indicador_agotado", "codigo_producto_original", "quincena_powerbi",
]
PROCEDENCIA = ["archivo_origen", "fila_origen"]
Q_VALIDAS = {f"Q{i:03d}" for i in range(1, 66)}
INICIO, FIN = CONFIG["inicio"], CONFIG["fin"]
LOTE = 10_000


def texto(x):
    return (x or "").strip()


def normalizar_nombre(x):
    return " ".join(unicodedata.normalize("NFC", x or "").split()).casefold()


def estado_binario(value, causal):
    v, c = texto(value).casefold(), texto(causal).casefold()
    if v == "false" and c == "agotado":
        return 1
    if v == "true" and c == "":
        return 0
    return None


def interpretar_momento(x):
    s = texto(x)
    try:
        if not s:
            return None
        dt = datetime.fromisoformat(s)
        return dt if dt.tzinfo is None else None
    except ValueError:
        pass
    s = re.sub(r"(?i)a\.?\s*m\.?", "AM", s)
    s = re.sub(r"(?i)p\.?\s*m\.?", "PM", s)
    for fmt in (
        "%d/%m/%Y %H:%M:%S", "%d/%m/%Y %H:%M",
        "%d/%m/%Y %I:%M:%S %p", "%d/%m/%Y %I:%M %p",
        "%d/%m/%Y", "%d/%m/%y"
    ):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            pass
    return None


def quincena(dt):
    n = ((dt.year-INICIO.year)*12 + dt.month-1)*2 + (1 if dt.day<=15 else 2)
    return f"Q{n:03d}"


def leer_referencia():
    if not AUDITORIA.is_file():
        raise ValueError("Falta 04_validacion_producto_y_temporal.csv.")
    with AUDITORIA.open(encoding="utf-8-sig", newline="") as f:
        return {r["indicador"]: int(r["resultado"])
                for r in csv.DictReader(f, delimiter=";")}


def comprobar(ref, clave, valor):
    if clave not in ref or ref[clave] != valor:
        raise ValueError(f"No coincide la evidencia 04: {clave}. Revisar antes de continuar.")


def escribir(ruta, columnas, filas):
    with ruta.open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(columnas)
        w.writerows(filas)


def mapa_aleatorio(con, columna, prefijo):
    assert columna in ("pdv", "nombre", "categoria")
    claves = [r[0] for r in con.execute(
        f"SELECT DISTINCT {columna} FROM obs ORDER BY {columna}"
    )]
    numeros = list(range(1, len(claves) + 1))
    secrets.SystemRandom().shuffle(numeros)
    ancho = max(4, len(str(len(claves))))
    return {clave: f"{prefijo}_{n:0{ancho}d}"
            for clave, n in zip(claves, numeros)}


def main():
    if not ORIGEN.is_file():
        raise ValueError("No se encuentra el consolidado privado de etapa 02.")
    ref = leer_referencia()
    for directorio in (PRIVADOS, MAPAS, EVIDENCIAS):
        directorio.mkdir(parents=True, exist_ok=True)
    if any(p.exists() for p in DESTINOS.values()):
        raise ValueError("Ya existe al menos una salida 05. No se sobrescriben las evidencias ni los mapas.")

    c = Counter()
    lote = []
    print("INICIANDO LIMPIEZA Y DESIDENTIFICACION", flush=True)

    # Ficheros temporales, SQLite y mapas intermedios en almacenamiento PRIVADO.
    with tempfile.TemporaryDirectory(prefix="limpieza_temp_", dir=PRIVADOS) as td:
        tmp = Path(td)
        salidas = {k: tmp / p.name for k, p in DESTINOS.items()}
        con = sqlite3.connect(tmp / "limpieza.sqlite")
        try:
            con.execute("PRAGMA journal_mode=OFF")
            con.execute("PRAGMA synchronous=OFF")
            con.execute("PRAGMA temp_store=FILE")
            raw = ", ".join(f"r{i} TEXT NOT NULL" for i in range(9))
            con.execute(f"CREATE TABLE obs (pdv TEXT, nombre TEXT, categoria TEXT, q TEXT, fecha TEXT, estado INTEGER, {raw})")
            insertar = "INSERT INTO obs VALUES (" + ",".join("?" for _ in range(15)) + ")"

            with ORIGEN.open(encoding="utf-8-sig", newline="") as f:
                lector = csv.DictReader(f)
                if lector.fieldnames != CAMPOS + PROCEDENCIA:
                    raise ValueError("Estructura del consolidado no reconocida.")
                for r in lector:
                    if None in r or any(r.get(k) is None for k in CAMPOS + PROCEDENCIA):
                        raise ValueError("Fila con estructura inválida.")
                    c["registros_originales"] += 1
                    y = estado_binario(r["estado_original"], r["causal_original"])
                    if y is None:
                        c["excluidos_por_estado"] += 1
                        continue
                    c["incluidos_por_estado"] += 1
                    if c["incluidos_por_estado"] % 500_000 == 0:
                        print(f"Observaciones de estado revisadas: {c['incluidos_por_estado']:,}", flush=True)

                    pdv = texto(r["pdv_original"])
                    nombre = normalizar_nombre(r["producto_original"])
                    categoria = normalizar_nombre(r["categoria_original"])
                    q = texto(r["quincena_powerbi"]).upper()
                    dt = interpretar_momento(r["fecha_observacion"])

                    # Motivos por precedencia, mutuamente excluyentes.
                    if not pdv:
                        c["excluidos_pdv_faltante"] += 1
                        continue
                    if not nombre:
                        c["excluidos_nombre_faltante"] += 1
                        continue
                    if not categoria:
                        c["excluidos_categoria_faltante"] += 1
                        continue
                    if (dt is None or not INICIO <= dt.date() <= FIN
                        or q not in Q_VALIDAS or q != quincena(dt)):
                        c["excluidos_fecha_o_quincena_invalida"] += 1
                        continue

                    # La etapa 04 verificó que no hay precisión horaria distinta
                    # de medianoche. Si cambia el insumo se exige nueva revisión.
                    if dt.time() != datetime.min.time():
                        raise ValueError("Fecha con hora no prevista por la decisión metodológica. Revisar.")
                    c["candidatos_antes_duplicados"] += 1
                    lote.append((pdv, nombre, categoria, q, dt.date().isoformat(), y)
                                + tuple(r[k] for k in CAMPOS))
                    if len(lote) >= LOTE:
                        con.executemany(insertar, lote)
                        con.commit()
                        lote.clear()
            if lote:
                con.executemany(insertar, lote)
                con.commit()

            c["excluidos_por_calidad"] = sum(c[k] for k in (
                "excluidos_pdv_faltante", "excluidos_nombre_faltante",
                "excluidos_categoria_faltante", "excluidos_fecha_o_quincena_invalida"
            ))
            comprobar(ref, "registros_totales", c["registros_originales"])
            comprobar(ref, "incluidos_por_estado", c["incluidos_por_estado"])
            comprobar(ref, "candidatos_no_aptos_para_esta_prueba", c["excluidos_por_calidad"])
            comprobar(ref, "filas_candidatas_antes_deduplicacion", c["candidatos_antes_duplicados"])

            # Duplicados exactos = igualdad de las nueve variables originales.
            # Los campos derivados son funciones deterministas de esas variables.
            print("Eliminando duplicados exactos en la copia temporal...", flush=True)
            con.execute("CREATE TABLE unicas AS SELECT DISTINCT * FROM obs")
            c["filas_sin_exceso_exacto"] = con.execute(
                "SELECT COUNT(*) FROM unicas").fetchone()[0]
            c["duplicados_exactos_eliminados"] = c["candidatos_antes_duplicados"] - c["filas_sin_exceso_exacto"]
            comprobar(ref, "duplicados_exactos_excedentes_en_candidatos", c["duplicados_exactos_eliminados"])

            print("Resolviendo la ultima fecha por PDV, producto y quincena...", flush=True)
            con.execute("CREATE INDEX idx_unicas ON unicas(pdv,nombre,q,fecha)")
            con.execute("""
                CREATE TABLE resolucion AS
                WITH maxima AS (
                    SELECT pdv,nombre,q,MAX(fecha) fecha
                    FROM unicas GROUP BY pdv,nombre,q
                )
                SELECT u.pdv,u.nombre,u.q,COUNT(*) n_ultima,
                       MIN(u.estado) estado_min, MAX(u.estado) estado_max,
                       MIN(u.categoria) categoria_min, MAX(u.categoria) categoria_max
                FROM maxima m JOIN unicas u
                  ON u.pdv=m.pdv AND u.nombre=m.nombre
                  AND u.q=m.q AND u.fecha=m.fecha
                GROUP BY u.pdv,u.nombre,u.q
            """)
            c["claves_agrupadas"] = con.execute(
                "SELECT COUNT(*) FROM resolucion").fetchone()[0]
            comprobar(ref, "claves_candidatas_pdv_nombre_quincena", c["claves_agrupadas"])
            c["filas_reducidas_al_agrupamiento_temporal"] = c["filas_sin_exceso_exacto"] - c["claves_agrupadas"]
            c["claves_excluidas_estado_contradictorio"] = con.execute(
                "SELECT COUNT(*) FROM resolucion WHERE estado_min<>estado_max").fetchone()[0]
            comprobar(ref, "claves_empate_ultimo_momento_estado_contradictorio",
                      c["claves_excluidas_estado_contradictorio"])
            # Prioridad al conflicto de estado: no contar dos veces.
            c["claves_excluidas_categoria_contradictoria"] = con.execute("""
                SELECT COUNT(*) FROM resolucion
                WHERE estado_min=estado_max AND categoria_min<>categoria_max
            """).fetchone()[0]
            c["registros_finales"] = (
                c["claves_agrupadas"] - c["claves_excluidas_estado_contradictorio"]
                - c["claves_excluidas_categoria_contradictoria"]
            )
            if c["registros_finales"] <= 0:
                raise ValueError("No existen observaciones aptas para la base final.")

            # No asigna identificadores por orden alfabético ni publica la
            # correspondencia. Conservar los mapas para futuras ejecuciones.
            print("Generando identificadores ficticios aleatorios y estables en esta version...", flush=True)
            mapas = {
                "PDV": mapa_aleatorio(con, "pdv", "PDV"),
                "SKU": mapa_aleatorio(con, "nombre", "SKU"),
                "CAT": mapa_aleatorio(con, "categoria", "CAT"),
            }
            escribir(salidas["mapa"],
                     ["tipo", "clave_original_normalizada", "id_ficticio"],
                     ((tipo, clave, fic) for tipo, mapa in mapas.items()
                      for clave, fic in mapa.items()))

            for tipo, mapa in mapas.items():
                con.execute(f"CREATE TABLE mapa_{tipo} (original TEXT PRIMARY KEY, ficticio TEXT UNIQUE)")
                con.executemany(f"INSERT INTO mapa_{tipo} VALUES (?,?)", mapa.items())

            # La salida solo contiene cinco atributos; la categoría es la de la
            # última fecha, siempre que en esa fecha sea inequívoca.
            consulta = """
                SELECT p.ficticio,s.ficticio,t.ficticio,r.q,r.estado_min
                FROM resolucion r JOIN mapa_PDV p ON p.original=r.pdv
                JOIN mapa_SKU s ON s.original=r.nombre
                JOIN mapa_CAT t ON t.original=r.categoria_min
                WHERE r.estado_min=r.estado_max AND r.categoria_min=r.categoria_max
                ORDER BY r.q,p.ficticio,s.ficticio
            """
            periodo = {}
            pdvs, skus, categorias = set(), set(), set()
            c["agotados_finales"] = c["disponibles_finales"] = 0
            with salidas["base"].open("x", encoding="utf-8-sig", newline="") as f:
                w = csv.writer(f)
                w.writerow(["pdv_id", "sku_id", "categoria_id", "quincena_id", "estado_agotado"])
                for pdv, sku, cat, q, estado in con.execute(consulta):
                    w.writerow((pdv,sku,cat,q,estado))
                    c["agotados_finales" if estado==1 else "disponibles_finales"] += 1
                    periodo.setdefault(q, Counter())[estado] += 1
                    pdvs.add(pdv); skus.add(sku); categorias.add(cat)

            cuarentena = """
                SELECT p.ficticio,s.ficticio,r.q,
                       CASE WHEN r.estado_min<>r.estado_max
                            THEN 'ESTADO_CONTRADICTORIO'
                            ELSE 'CATEGORIA_CONTRADICTORIA' END,
                       r.n_ultima
                FROM resolucion r JOIN mapa_PDV p ON p.original=r.pdv
                JOIN mapa_SKU s ON s.original=r.nombre
                WHERE r.estado_min<>r.estado_max OR r.categoria_min<>r.categoria_max
                ORDER BY r.q,p.ficticio,s.ficticio
            """
            escribir(salidas["cuarentena"],
                     ["pdv_id","sku_id","quincena_id","motivo","observaciones_ultima_fecha_deduplicadas"],
                     con.execute(cuarentena))

            # Controles de conciliación: sin doble descuento de conflictos.
            consistencia = (
                c["registros_originales"] == c["excluidos_por_estado"] + c["incluidos_por_estado"] and
                c["incluidos_por_estado"] == c["excluidos_por_calidad"] + c["candidatos_antes_duplicados"] and
                c["candidatos_antes_duplicados"] == c["duplicados_exactos_eliminados"] + c["filas_sin_exceso_exacto"] and
                c["filas_sin_exceso_exacto"] == c["filas_reducidas_al_agrupamiento_temporal"] + c["claves_agrupadas"] and
                c["registros_finales"] == c["agotados_finales"] + c["disponibles_finales"]
            )
            if not consistencia:
                raise ValueError("Los conteos de limpieza no concilian.")
            c["pdv_finales_distintos"] = len(pdvs)
            c["sku_operativos_finales_distintos"] = len(skus)
            c["categorias_finales_distintas"] = len(categorias)
            c["quincenas_con_observaciones_finales"] = len(periodo)
            c["observaciones_reducidas_o_excluidas_total"] = c["registros_originales"] - c["registros_finales"]
            c["conciliacion_correcta"] = 1

        finally:
            con.close()

        claves = [
            "registros_originales", "excluidos_por_estado", "incluidos_por_estado",
            "excluidos_pdv_faltante", "excluidos_nombre_faltante",
            "excluidos_categoria_faltante", "excluidos_fecha_o_quincena_invalida",
            "excluidos_por_calidad", "candidatos_antes_duplicados",
            "duplicados_exactos_eliminados", "filas_sin_exceso_exacto",
            "filas_reducidas_al_agrupamiento_temporal", "claves_agrupadas",
            "claves_excluidas_estado_contradictorio", "claves_excluidas_categoria_contradictoria",
            "registros_finales", "agotados_finales", "disponibles_finales",
            "pdv_finales_distintos", "sku_operativos_finales_distintos",
            "categorias_finales_distintas", "quincenas_con_observaciones_finales",
            "observaciones_reducidas_o_excluidas_total", "conciliacion_correcta",
        ]
        escribir(salidas["resumen"], ["indicador", "resultado"], ((k,c[k]) for k in claves))
        escribir(salidas["periodos"], ["quincena_id","agotados","disponibles","total"],
                 ((q,periodo.get(q,Counter())[1],periodo.get(q,Counter())[0],
                   sum(periodo.get(q,Counter()).values())) for q in sorted(Q_VALIDAS)))

        # Publicar de manera controlada solo tras superar las verificaciones.
        for k in ("mapa","cuarentena","base","resumen","periodos"):
            salidas[k].rename(DESTINOS[k])

    print("\n" + "="*58)
    print("RESUMEN LIMPIEZA Y DESIDENTIFICACION")
    print("="*58)
    for k in claves:
        print(f"{k}: {c[k]:,}")
    print("RESULTADO: CONCILIACION CORRECTA")
    print("Base, cuarentena y correspondencias: PRIVADAS.")
    print("Evidencias agregadas:", DESTINOS["resumen"].name, DESTINOS["periodos"].name)


if __name__ == "__main__":
    try:
        main()
    except ValueError as error:
        raise SystemExit(str(error))
    except KeyboardInterrupt:
        raise SystemExit("Proceso interrumpido. Revisar las salidas antes de repetir.")
