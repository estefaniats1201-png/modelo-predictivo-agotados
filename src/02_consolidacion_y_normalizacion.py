"""
Modelo predictivo de agotados - Especialización en Analítica de Datos.
Etapa 2: consolidación de Excel y normalización de nombres.

Requiere la auditoría 01 completa y conciliada.
No elimina observaciones, no desidentifica, no modifica archivos originales.
El CSV consolidado contiene identificadores y fechas originales: es PRIVADO.
No subir el CSV ni la carpeta datos_privados a GitHub.
"""

import csv
from configuracion import cargar_configuracion, meses_del_periodo
from datetime import date, datetime, time
from pathlib import Path

from openpyxl import load_workbook

RAIZ = Path(__file__).resolve().parent.parent
CONFIG = cargar_configuracion(RAIZ)
ORIGEN = RAIZ / "datos_privados" / "originales"
PROCESADOS = RAIZ / "datos_privados" / "procesados"
EVIDENCIAS = RAIZ / "evidencias"
AUDITORIA = EVIDENCIAS / "01_auditoria_extraccion.csv"
DESTINO = PROCESADOS / "02_consolidado_normalizado.csv"
REPORTE = EVIDENCIAS / "02_consolidacion_y_normalizacion.csv"
TOTAL_REFERENCIA = CONFIG["referencias"]["registros_totales"]

MAPEO = {
    "POS External ID": "pdv_original",
    "Fecha": "fecha_observacion",
    "Product: Name": "producto_original",
    "Value": "estado_original",
    "Product: Category Name.": "categoria_original",
    "Causal": "causal_original",
    "Agotado_#": "indicador_agotado",
    "Product: Product Code": "codigo_producto_original",
    "Quincena_ID": "quincena_powerbi",
}

ARCHIVOS = [f"{anio}_{mes:02d}.xlsx" for anio, mes in meses_del_periodo(CONFIG["inicio"], CONFIG["fin"])]
CAMPOS = list(MAPEO.values()) + ["archivo_origen", "fila_origen"]


def encabezado(x):
    return " ".join(str(x or "").strip().split())


def vacio(x):
    return x is None or (isinstance(x, str) and not x.strip())


def serializar(x):
    # Conserva textos sin alteraciones. Las fechas nativas se representan
    # en ISO sin descartar la hora. No rellena ceros ni valores faltantes.
    if x is None:
        return ""
    if isinstance(x, (datetime, date, time)):
        return x.isoformat()
    return str(x)


def leer_auditoria():
    if not AUDITORIA.is_file():
        raise ValueError("Falta el CSV de auditoria 01.")
    with AUDITORIA.open(encoding="utf-8-sig", newline="") as f:
        filas = list(csv.DictReader(f, delimiter=";"))
    if len(filas) != len(ARCHIVOS):
        raise ValueError("La auditoria no contiene todos los meses esperados.")
    if {r["archivo"] for r in filas} != set(ARCHIVOS):
        raise ValueError("Los nombres de los archivos no coinciden.")
    if any(r["estado"] != "VALIDADO" for r in filas):
        raise ValueError("Hay archivos pendientes de validacion.")
    conteos = {r["archivo"]: int(r["registros"]) for r in filas}
    if sum(conteos.values()) != TOTAL_REFERENCIA:
        raise ValueError("La auditoria no concilia con Power BI.")
    return conteos


def copiar_archivo(nombre, escritor):
    ruta = ORIGEN / nombre
    if not ruta.is_file():
        raise ValueError(f"Falta el archivo mensual {nombre}.")
    libro = load_workbook(ruta, read_only=True, data_only=True)
    try:
        if len(libro.worksheets) != 1:
            raise ValueError(f"Revisar cantidad de hojas: {nombre}.")
        hoja = libro.worksheets[0]
        hoja.reset_dimensions()
        filas = iter(hoja.values)
        cabeceras = [encabezado(x) for x in next(filas, ())]
        if any(cabeceras.count(c) != 1 for c in MAPEO):
            raise ValueError(f"Revisar encabezados: {nombre}.")
        if any(c and c not in MAPEO for c in cabeceras):
            raise ValueError(f"Hay columnas adicionales: {nombre}.")
        indices = {c: cabeceras.index(c) for c in MAPEO}
        total = 0

        for numero, fila in enumerate(filas, start=2):
            if all(vacio(v) for v in fila):
                continue
            registro = {
                nuevo: serializar(fila[indices[original]]
                                  if indices[original] < len(fila) else None)
                for original, nuevo in MAPEO.items()
            }
            registro["archivo_origen"] = nombre
            registro["fila_origen"] = numero
            escritor.writerow(registro)
            total += 1
        return total
    finally:
        libro.close()


def main():
    try:
        esperados = leer_auditoria()
        presentes = {
            p.name for p in ORIGEN.glob("*.xlsx")
            if not p.name.startswith("~$")
        }
        if presentes != set(ARCHIVOS):
            raise ValueError("Los archivos originales no coinciden con la auditoria.")
    except (OSError, ValueError, KeyError) as error:
        # No imprimir mensajes de errores del sistema con rutas privadas.
        if isinstance(error, ValueError):
            raise SystemExit(str(error))
        raise SystemExit(f"Error en la auditoria: {type(error).__name__}")

    PROCESADOS.mkdir(parents=True, exist_ok=True)
    EVIDENCIAS.mkdir(parents=True, exist_ok=True)
    parcial = DESTINO.with_suffix(".csv.part")
    parcial_reporte = REPORTE.with_suffix(".csv.part")
    if any(p.exists() for p in (DESTINO, REPORTE, parcial, parcial_reporte)):
        raise SystemExit(
            "Ya existe una salida o archivo parcial. "
            "Conserva la evidencia anterior y revisa antes de repetir."
        )

    resumen = []
    print("INICIANDO CONSOLIDACION DE ARCHIVOS", flush=True)

    try:
        with parcial.open("x", newline="", encoding="utf-8-sig") as f:
            escritor = csv.DictWriter(f, fieldnames=CAMPOS)
            escritor.writeheader()
            for nombre in ARCHIVOS:
                encontrados = copiar_archivo(nombre, escritor)
                diferencia = encontrados - esperados[nombre]
                resumen.append({
                    "archivo": nombre,
                    "registros_auditados": esperados[nombre],
                    "registros_consolidados": encontrados,
                    "diferencia": diferencia,
                    "estado": "COINCIDE" if diferencia == 0 else "REVISAR",
                })
                print(f"{nombre} | {encontrados:,} | diferencia: {diferencia:,}",
                      flush=True)
                if diferencia != 0:
                    raise ValueError(f"Conteo no coincide: {nombre}.")

        total = sum(r["registros_consolidados"] for r in resumen)
        if total != TOTAL_REFERENCIA:
            raise ValueError("El total consolidado no coincide con Power BI.")

        with parcial_reporte.open("x", newline="", encoding="utf-8-sig") as f:
            escritor = csv.DictWriter(
                f, fieldnames=list(resumen[0]), delimiter=";"
            )
            escritor.writeheader()
            escritor.writerows(resumen)

        parcial.rename(DESTINO)
        parcial_reporte.rename(REPORTE)

    except BaseException as error:
        parcial.unlink(missing_ok=True)
        parcial_reporte.unlink(missing_ok=True)
        # Si se alcanzó a publicar solo uno de los dos archivos, no lo
        # borra silenciosamente; se conserva para revisión del equipo.
        if isinstance(error, KeyboardInterrupt):
            raise SystemExit("Proceso interrumpido; no se completó la consolidación.")
        if isinstance(error, ValueError):
            raise SystemExit(str(error))
        raise SystemExit(f"Error de consolidacion: {type(error).__name__}")

    print("\n" + "=" * 50)
    print("RESUMEN DE CONSOLIDACION Y NORMALIZACION")
    print("=" * 50)
    print("Archivos consolidados:", len(resumen))
    print(f"Registros consolidados: {total:,}")
    print(f"Referencia Power BI: {TOTAL_REFERENCIA:,}")
    print(f"Diferencia: {total - TOTAL_REFERENCIA:,}")
    print("Variables de origen normalizadas:", len(MAPEO))
    print("Campos tecnicos de trazabilidad:", 2)
    print("RESULTADO: CONCILIACION CORRECTA")
    print("Base PRIVADA generada:", DESTINO.name)
    print("Evidencia generada:", REPORTE.name)


if __name__ == "__main__":
    main()
