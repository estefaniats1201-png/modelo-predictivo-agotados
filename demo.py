"""Prueba funcional opcional, EXCLUSIVAMENTE con datos artificiales.

No reproduce cifras ni características de la fuente empresarial. Ejecutar
en una copia nueva. No genera resultados válidos para la investigación.
"""
import argparse
import json
import random
import subprocess
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path
from openpyxl import Workbook

RAIZ = Path(__file__).resolve().parent
PRIV = RAIZ / "datos_privados"
EVID = RAIZ / "evidencias"
RESULTADOS = RAIZ / "resultados"

def generar():
    if any(r.exists() for r in (PRIV, EVID, RESULTADOS)):
        raise SystemExit("Use una copia limpia: ya existe un directorio de datos o resultados.")
    originales = PRIV / "originales"
    originales.mkdir(parents=True)
    rng = random.Random(1307)
    inicio = date(2010, 1, 1)
    fin = date(2012, 9, 15)
    filas = defaultdict(list)
    header = ["POS External ID", "Fecha", "Product: Name", "Value",
              "Product: Category Name.", "Causal", "Agotado_#",
              "Product: Product Code", "Quincena_ID"]
    estados = {}
    positivos = total = 0
    pdvs, productos, cats = set(), set(), set()
    for q in range(1, 66):
        mes_idx = (q - 1) // 2
        y, m = inicio.year + mes_idx // 12, 1 + mes_idx % 12
        dia = 5 if q % 2 else 20
        momento = date(y, m, dia)
        for p in range(18):
            for s in range(14):
                key = (p, s)
                previo = estados.get(key, 0)
                # Proceso arbitrario, no parametrizado con datos reales.
                riesgo = 0.68 if previo else 0.13 + 0.025 * (s % 3)
                estado = int(rng.random() < riesgo)
                estados[key] = estado
                if rng.random() < 0.16:
                    continue
                pdv, prod, cat = f"DEMO_P{p}", f"DEMO_PRODUCTO_{s}", f"DEMO_CAT_{s % 3}"
                codigo = str(900000 + s)
                filas[(y,m)].append([pdv,momento,prod,"false" if estado else "true",
                    cat,"Agotado" if estado else "",estado,codigo,f"Q{q:03d}"])
                pdvs.add(pdv); productos.add(codigo); cats.add(cat)
                total += 1; positivos += estado
    for (y,m), datos in filas.items():
        wb = Workbook(write_only=True)
        ws = wb.create_sheet("DEMO_ARTIFICIAL")
        ws.append(header)
        for fila in datos:
            ws.append(fila)
        wb.save(originales / f"{y}_{m:02d}.xlsx")
    cfg = {"inicio":inicio.isoformat(), "fin":fin.isoformat(), "referencias":{
        "registros_totales":total, "registros_incluidos":total,
        "agotados":positivos,"disponibles":total-positivos,"registros_excluidos":0,
        "pdv_distintos":len(pdvs),"codigos_producto_distintos":len(productos),
        "categorias_distintas":len(cats),"incluidos_categoria_faltante":0}}
    (PRIV/"configuracion_local.json").write_text(json.dumps(cfg,indent=2),encoding="utf-8")
    (PRIV/"SOLO_DEMOSTRACION_SINTETICA.txt").write_text(
        "Datos totalmente artificiales; no corresponden al proyecto real.",encoding="utf-8")
    print("DEMOSTRACION ARTIFICIAL: insumos generados localmente.")

def ejecutar(hasta):
    if not (PRIV/"SOLO_DEMOSTRACION_SINTETICA.txt").is_file():
        raise SystemExit("No hay marcador de demostración. No se procesará información de origen real.")
    etapas = ["01_auditoria_extraccion.py","02_consolidacion_y_normalizacion.py",
        "03_perfilamiento_calidad.py","04_validacion_producto_y_temporal.py",
        "05_limpieza_y_desidentificacion.py","05A_conversion_parquet.py",
        "06_analisis_exploratorio.py","07_ingenieria_caracteristicas.py",
        "08_particion_temporal_y_preprocesamiento.py"]
    for nombre in etapas:
        subprocess.run([sys.executable,str(RAIZ/"src"/nombre)],check=True,cwd=RAIZ)
    if hasta == "08": return
    for grupo in ("comun","aca","grado"):
        subprocess.run([sys.executable,str(RAIZ/"src"/"09_entrenamiento_modelos.py"),"--grupo",grupo],
                       check=True,cwd=RAIZ)
    for nombre in ("10_evaluacion_final.py","11_preparacion_tablero_powerbi.py"):
        subprocess.run([sys.executable,str(RAIZ/"src"/nombre)],check=True,cwd=RAIZ)
    print("PRUEBA FUNCIONAL ARTIFICIAL COMPLETADA. No son resultados de investigación.")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ejecutar", choices=["08","11"], help="Genera y procesa una copia limpia hasta la etapa indicada")
    args = ap.parse_args()
    generar()
    if args.ejecutar: ejecutar(args.ejecutar)
