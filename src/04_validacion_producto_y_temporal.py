"""
Modelo predictivo de agotados - Etapa 4.
Validación de la clave candidata de producto y de las observaciones temporales.
Solo diagnóstico: no elimina ni modifica las filas del consolidado privado.
La evidencia de salida contiene exclusivamente conteos agregados.
"""

import csv
from configuracion import cargar_configuracion, meses_del_periodo
import re
import sqlite3
import tempfile
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, date
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
CONFIG = cargar_configuracion(RAIZ)
PRIVADO = RAIZ / "datos_privados" / "procesados"
EVIDENCIAS = RAIZ / "evidencias"
ORIGEN = PRIVADO / "02_consolidado_normalizado.csv"
SALIDA = EVIDENCIAS / "04_validacion_producto_y_temporal.csv"
TOTAL_REFERENCIA = CONFIG["referencias"]["registros_totales"]
INCLUIDOS_REFERENCIA = CONFIG["referencias"]["registros_incluidos"]
INICIO, FIN = CONFIG["inicio"], CONFIG["fin"]
CAMPOS = [
    "pdv_original", "fecha_observacion", "producto_original",
    "estado_original", "categoria_original", "causal_original",
    "indicador_agotado", "codigo_producto_original", "quincena_powerbi",
]
PROCEDENCIA = ["archivo_origen", "fila_origen"]
LOTE = 10_000
Q_VALIDAS = {f"Q{i:03d}" for i in range(1, 66)}


def texto(x):
    return (x or "").strip()


def normalizar_nombre(x):
    # No elimina números, tamaños, acentos ni palabras. No hace uniones difusas.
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
        # No supone una zona horaria para datos sin ella ni convierte fechas.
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


def main():
    if not ORIGEN.is_file():
        raise SystemExit("No se encuentra el consolidado privado de la etapa 02.")
    EVIDENCIAS.mkdir(parents=True, exist_ok=True)
    if SALIDA.exists():
        raise SystemExit("Ya existe evidencia 04. Conserva la anterior antes de repetir.")

    c = Counter()
    raw_names = set()
    nombre_variantes = defaultdict(set)
    nombre_categorias = defaultdict(set)
    nombre_codigos = defaultdict(set)
    codigo_categorias = defaultdict(set)
    # No se imprimen ni se escriben estas tablas de correspondencia.
    codigo_formatos = set()
    lote = []

    with tempfile.TemporaryDirectory(prefix="diagnostico_temp_", dir=PRIVADO) as td:
        con = sqlite3.connect(Path(td) / "diagnostico.sqlite")
        try:
            con.execute("PRAGMA journal_mode=OFF")
            con.execute("PRAGMA synchronous=OFF")
            con.execute("PRAGMA temp_store=FILE")
            raw = ", ".join(f"r{i} TEXT NOT NULL" for i in range(9))
            con.execute(f"CREATE TABLE obs (pdv TEXT, nombre TEXT, q TEXT, momento TEXT, estado INTEGER, {raw})")
            insertar = "INSERT INTO obs VALUES (" + ",".join("?" for _ in range(14)) + ")"

            print("INICIANDO VALIDACION DE PRODUCTOS Y OBSERVACIONES TEMPORALES", flush=True)
            with ORIGEN.open(encoding="utf-8-sig", newline="") as f:
                lector = csv.DictReader(f)
                if lector.fieldnames != CAMPOS + PROCEDENCIA:
                    raise ValueError("La estructura no corresponde al consolidado de etapa 02.")

                for r in lector:
                    if None in r or any(r.get(k) is None for k in CAMPOS + PROCEDENCIA):
                        raise ValueError("Fila con estructura inválida.")
                    c["registros_totales"] += 1
                    y = estado_binario(r["estado_original"], r["causal_original"])
                    if y is None:
                        continue
                    c["incluidos_por_estado"] += 1
                    if c["incluidos_por_estado"] % 500_000 == 0:
                        print(f"Registros incluidos revisados: {c['incluidos_por_estado']:,}", flush=True)
                    raw_name = texto(r["producto_original"])
                    nombre = normalizar_nombre(raw_name)
                    pdv = texto(r["pdv_original"])
                    codigo = texto(r["codigo_producto_original"])
                    categoria = normalizar_nombre(r["categoria_original"])
                    q = texto(r["quincena_powerbi"]).upper()

                    if raw_name:
                        raw_names.add(raw_name)
                    if nombre:
                        nombre_variantes[nombre].add(raw_name)
                        if categoria:
                            nombre_categorias[nombre].add(categoria)
                        if codigo:
                            nombre_codigos[nombre].add(codigo)
                    if codigo and categoria:
                        codigo_categorias[codigo].add(categoria)
                    if codigo and codigo not in codigo_formatos:
                        codigo_formatos.add(codigo)
                        if re.fullmatch(r"[+-]?\d+(?:\.\d+)?[eE][+-]?\d+", codigo):
                            c["codigos_distintos_en_notacion_cientifica"] += 1
                        elif codigo.isdigit():
                            c["codigos_distintos_solo_digitos"] += 1
                            if len(codigo) > 15:
                                c["codigos_distintos_mas_de_15_digitos"] += 1
                            if len(codigo)>1 and codigo.startswith("0"):
                                c["codigos_distintos_con_cero_inicial"] += 1
                        else:
                            c["codigos_distintos_otro_formato"] += 1

                    if not nombre:
                        c["incluidos_nombre_faltante"] += 1
                    if not pdv:
                        c["incluidos_pdv_faltante"] += 1
                    if not categoria:
                        c["incluidos_categoria_faltante"] += 1
                    dt = interpretar_momento(r["fecha_observacion"])
                    valid_dt = dt is not None and INICIO <= dt.date() <= FIN
                    if not valid_dt:
                        c["incluidos_momento_invalido"] += 1
                    elif dt.time() == datetime.min.time():
                        c["incluidos_hora_medianoche_o_sin_precision"] += 1
                    if q not in Q_VALIDAS or (valid_dt and q != quincena(dt)):
                        c["incluidos_quincena_inconsistente"] += 1
                    if not (nombre and pdv and categoria and valid_dt
                            and q in Q_VALIDAS and q == quincena(dt)):
                        c["candidatos_no_aptos_para_esta_prueba"] += 1
                        continue
                    c["filas_candidatas_antes_deduplicacion"] += 1
                    lote.append((pdv, nombre, q, dt.isoformat(timespec="microseconds"), y)
                                + tuple(r[k] for k in CAMPOS))
                    if len(lote) >= LOTE:
                        con.executemany(insertar, lote)
                        con.commit()
                        lote.clear()

            if lote:
                con.executemany(insertar, lote)
                con.commit()
            if (c["registros_totales"] != TOTAL_REFERENCIA or
                c["incluidos_por_estado"] != INCLUIDOS_REFERENCIA):
                raise ValueError("Los conteos no coinciden con las etapas anteriores.")

            print("Comprobando identidad candidata, duplicados y el ultimo registro observado...", flush=True)
            cols = ",".join(f"r{i}" for i in range(9))
            dup = con.execute(f"""
                SELECT COUNT(*), COALESCE(SUM(n-1),0) FROM
                (SELECT COUNT(*) n FROM obs GROUP BY {cols} HAVING COUNT(*)>1)
            """).fetchone()
            c["grupos_duplicados_exactos_en_candidatos"] = dup[0]
            c["duplicados_exactos_excedentes_en_candidatos"] = dup[1]
            c["filas_candidatas_sin_exceso_exacto_teorico"] = (
                c["filas_candidatas_antes_deduplicacion"] - dup[1]
            )
            con.execute("CREATE INDEX idx_clave ON obs(pdv,nombre,q,momento)")
            c["claves_candidatas_pdv_nombre_quincena"] = con.execute(
                "SELECT COUNT(*) FROM (SELECT 1 FROM obs GROUP BY pdv,nombre,q)"
            ).fetchone()[0]
            rep = con.execute("""
                SELECT COUNT(*), COALESCE(SUM(CASE WHEN lo<>hi THEN 1 ELSE 0 END),0)
                FROM (SELECT COUNT(*) n, MIN(estado) lo, MAX(estado) hi
                      FROM obs GROUP BY pdv,nombre,q HAVING COUNT(*)>1)
            """).fetchone()
            c["claves_candidatas_repetidas"] = rep[0]
            c["claves_candidatas_ambos_estados_en_quincena"] = rep[1]
            ultimo = con.execute("""
                WITH maxima AS (
                    SELECT pdv,nombre,q,MAX(momento) momento
                    FROM obs GROUP BY pdv,nombre,q
                ), ultimas AS (
                    SELECT o.pdv,o.nombre,o.q,COUNT(*) n,MIN(o.estado) lo,MAX(o.estado) hi
                    FROM maxima m JOIN obs o ON o.pdv=m.pdv AND o.nombre=m.nombre
                    AND o.q=m.q AND o.momento=m.momento
                    GROUP BY o.pdv,o.nombre,o.q
                )
                SELECT COUNT(*),
                       COALESCE(SUM(CASE WHEN n>1 AND lo=hi THEN 1 ELSE 0 END),0),
                       COALESCE(SUM(CASE WHEN lo<>hi THEN 1 ELSE 0 END),0)
                FROM ultimas
            """).fetchone()
            c["claves_con_ultimo_momento_identificado"] = ultimo[0]
            c["claves_empate_ultimo_momento_mismo_estado"] = ultimo[1]
            c["claves_empate_ultimo_momento_estado_contradictorio"] = ultimo[2]
        finally:
            con.close()

    c["nombres_distintos_originales_recortados"] = len(raw_names)
    c["nombres_distintos_normalizados"] = len(nombre_variantes)
    c["nombres_normalizados_con_variantes_de_escritura"] = sum(
        len(v)>1 for v in nombre_variantes.values())
    c["nombres_normalizados_asociados_a_multiples_categorias"] = sum(
        len(v)>1 for v in nombre_categorias.values())
    c["nombres_normalizados_asociados_a_multiples_codigos"] = sum(
        len(v)>1 for v in nombre_codigos.values())
    c["codigos_asociados_a_multiples_categorias_normalizadas"] = sum(
        len(v)>1 for v in codigo_categorias.values())
    c["codigos_distintos_revisados"] = len(codigo_formatos)

    claves = [
        "registros_totales", "incluidos_por_estado",
        "nombres_distintos_originales_recortados", "nombres_distintos_normalizados",
        "nombres_normalizados_con_variantes_de_escritura",
        "nombres_normalizados_asociados_a_multiples_categorias",
        "nombres_normalizados_asociados_a_multiples_codigos",
        "codigos_distintos_revisados", "codigos_distintos_solo_digitos",
        "codigos_distintos_en_notacion_cientifica", "codigos_distintos_mas_de_15_digitos",
        "codigos_distintos_con_cero_inicial", "codigos_distintos_otro_formato",
        "codigos_asociados_a_multiples_categorias_normalizadas",
        "incluidos_nombre_faltante", "incluidos_pdv_faltante", "incluidos_categoria_faltante",
        "incluidos_momento_invalido", "incluidos_hora_medianoche_o_sin_precision",
        "incluidos_quincena_inconsistente",
        "candidatos_no_aptos_para_esta_prueba", "filas_candidatas_antes_deduplicacion",
        "grupos_duplicados_exactos_en_candidatos", "duplicados_exactos_excedentes_en_candidatos",
        "filas_candidatas_sin_exceso_exacto_teorico",
        "claves_candidatas_pdv_nombre_quincena", "claves_candidatas_repetidas",
        "claves_candidatas_ambos_estados_en_quincena",
        "claves_con_ultimo_momento_identificado",
        "claves_empate_ultimo_momento_mismo_estado",
        "claves_empate_ultimo_momento_estado_contradictorio",
    ]
    with SALIDA.open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["indicador", "resultado"])
        for k in claves:
            w.writerow([k, c[k]])
    print("\n" + "="*55)
    print("RESUMEN VALIDACION DE PRODUCTO Y TIEMPO")
    print("="*55)
    for k in claves:
        print(f"{k}: {c[k]:,}")
    print("Evidencia agregada:", SALIDA.name)
    print("No se modificaron los datos ni se eliminaron filas.")


if __name__ == "__main__":
    main()
