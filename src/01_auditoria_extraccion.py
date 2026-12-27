"""
Modelo predictivo de agotados - Especialización en Analítica de Datos.
Etapa 1: auditoría de la extracción histórica (solo lectura).

Ubicación: Proyecto_Grado/src/01_auditoria_extraccion.py
Entrada:   Proyecto_Grado/datos_privados/originales/YYYY_MM.xlsx
Salida:    Proyecto_Grado/evidencias/01_auditoria_extraccion.csv

No modifica los Excel ni exporta valores individuales.
"""

import csv
from configuracion import cargar_configuracion, meses_del_periodo
from datetime import date, datetime
from pathlib import Path

from openpyxl import load_workbook

RAIZ = Path(__file__).resolve().parent.parent
CONFIG = cargar_configuracion(RAIZ)
DATOS = RAIZ / "datos_privados" / "originales"
EVIDENCIAS = RAIZ / "evidencias"
INICIO, FIN = CONFIG["inicio"], CONFIG["fin"]
TOTAL_REFERENCIA = CONFIG["referencias"]["registros_totales"]

COLUMNAS = [
    "POS External ID",
    "Fecha",
    "Product: Name",
    "Value",
    "Product: Category Name.",
    "Causal",
    "Agotado_#",
    "Product: Product Code",
    "Quincena_ID",
]

MESES = meses_del_periodo(CONFIG["inicio"], CONFIG["fin"])


def encabezado(valor):
    return " ".join(str(valor or "").strip().split())


def vacio(valor):
    return valor is None or (
        isinstance(valor, str) and not valor.strip()
    )


def interpretar_fecha(valor):
    if isinstance(valor, datetime):
        return valor.date()
    if isinstance(valor, date):
        return valor
    if isinstance(valor, str):
        texto = valor.strip().split(" ")[0]
        for formato in ("%d/%m/%Y", "%d/%m/%y", "%Y-%m-%d"):
            try:
                return datetime.strptime(texto, formato).date()
            except ValueError:
                pass
    return None


def quincena(fecha):
    meses = (fecha.year - INICIO.year) * 12 + fecha.month - 1
    numero = meses * 2 + (1 if fecha.day <= 15 else 2)
    return f"Q{numero:03d}"


def auditar(anio, mes):
    nombre = f"{anio}_{mes:02d}.xlsx"
    ruta = DATOS / nombre
    r = {
        "archivo": nombre,
        "registros": 0,
        "fecha_minima": "",
        "fecha_maxima": "",
        "hojas": 0,
        "columnas_faltantes": "",
        "columnas_duplicadas": "",
        "columnas_adicionales": "",
        "fechas_invalidas": 0,
        "fuera_del_periodo": 0,
        "fuera_del_mes": 0,
        "quincenas_inconsistentes": 0,
        "estado": "PENDIENTE",
    }

    if not ruta.is_file():
        r["estado"] = "ARCHIVO FALTANTE"
        return r

    libro = None
    try:
        libro = load_workbook(ruta, read_only=True, data_only=True)
        r["hojas"] = len(libro.worksheets)
        hoja = libro.worksheets[0]
        hoja.reset_dimensions()
        filas = iter(hoja.values)
        nombres = [encabezado(x) for x in next(filas, ())]
        faltantes = [c for c in COLUMNAS if c not in nombres]
        duplicadas = [c for c in COLUMNAS if nombres.count(c) > 1]
        adicionales = [c for c in nombres if c and c not in COLUMNAS]

        r["columnas_faltantes"] = "; ".join(faltantes)
        r["columnas_duplicadas"] = "; ".join(duplicadas)
        # No escribir encabezados inesperados: podrían contener datos.
        r["columnas_adicionales"] = str(len(adicionales))

        if faltantes or duplicadas:
            r["estado"] = "REVISAR ENCABEZADOS"
            return r

        i_fecha = nombres.index("Fecha")
        i_q = nombres.index("Quincena_ID")
        fmin = fmax = None

        for fila in filas:
            if all(vacio(x) for x in fila):
                continue

            r["registros"] += 1
            valor_fecha = fila[i_fecha] if i_fecha < len(fila) else None
            fecha = interpretar_fecha(valor_fecha)
            if fecha is None:
                r["fechas_invalidas"] += 1
                continue

            fmin = fecha if fmin is None else min(fmin, fecha)
            fmax = fecha if fmax is None else max(fmax, fecha)

            if (fecha.year, fecha.month) != (anio, mes):
                r["fuera_del_mes"] += 1

            if not INICIO <= fecha <= FIN:
                r["fuera_del_periodo"] += 1
                continue

            valor_q = fila[i_q] if i_q < len(fila) else None
            q_origen = str(valor_q or "").strip().upper()
            if q_origen != quincena(fecha):
                r["quincenas_inconsistentes"] += 1

        r["fecha_minima"] = fmin.isoformat() if fmin else ""
        r["fecha_maxima"] = fmax.isoformat() if fmax else ""

        problemas = sum(r[k] for k in (
            "fechas_invalidas",
            "fuera_del_periodo",
            "fuera_del_mes",
            "quincenas_inconsistentes",
        ))
        r["estado"] = (
            "VALIDADO"
            if problemas == 0 and r["registros"] > 0
            and r["hojas"] == 1 and not adicionales
            else "REQUIERE REVISION"
        )

    except Exception as error:
        # Solo publicar el tipo de error, no rutas o datos.
        r["estado"] = f"ERROR: {type(error).__name__}"
    finally:
        if libro is not None:
            libro.close()

    return r


def main():
    if not DATOS.is_dir():
        raise SystemExit(
            "No existe datos_privados/originales. "
            "Comprueba la estructura de carpetas."
        )

    EVIDENCIAS.mkdir(parents=True, exist_ok=True)
    resultados = []
    print(f"INICIANDO AUDITORIA DE {len(MESES)} ARCHIVOS", flush=True)

    for anio, mes in MESES:
        r = auditar(anio, mes)
        resultados.append(r)
        print(
            f"{r['archivo']} | {r['registros']:,} registros | "
            f"{r['estado']}",
            flush=True,
        )

    ruta_reporte = EVIDENCIAS / "01_auditoria_extraccion.csv"
    with ruta_reporte.open("w", newline="", encoding="utf-8-sig") as f:
        escritor = csv.DictWriter(
            f, fieldnames=list(resultados[0]), delimiter=";"
        )
        escritor.writeheader()
        escritor.writerows(resultados)

    esperados = {r["archivo"] for r in resultados}
    adicionales = [
        p.name for p in DATOS.glob("*.xlsx")
        if p.name not in esperados and not p.name.startswith("~$")
    ]
    total = sum(r["registros"] for r in resultados)
    validados = sum(r["estado"] == "VALIDADO" for r in resultados)
    faltantes = sum(r["estado"] == "ARCHIVO FALTANTE" for r in resultados)

    print("\n" + "=" * 50)
    print("RESUMEN DE LA AUDITORIA")
    print("=" * 50)
    print("Archivos esperados:", len(MESES))
    print("Archivos validados:", validados)
    print("Archivos faltantes:", faltantes)
    print("Archivos adicionales:", len(adicionales))
    print(f"Registros encontrados: {total:,}")
    print(f"Referencia Power BI: {TOTAL_REFERENCIA:,}")
    print(f"Diferencia: {total - TOTAL_REFERENCIA:,}")
    if validados == len(MESES) and total == TOTAL_REFERENCIA and not adicionales:
        print("RESULTADO: CONCILIACION INICIAL CORRECTA")
    else:
        print("RESULTADO: REQUIERE REVISION")
    print("Evidencia generada:", ruta_reporte.name)


if __name__ == "__main__":
    main()
