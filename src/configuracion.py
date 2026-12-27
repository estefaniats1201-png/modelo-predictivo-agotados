"""Lectura de referencias locales: nunca se incluyen los valores reales en Git."""
import json
from datetime import date

CLAVES = (
    "registros_totales", "registros_incluidos", "agotados", "disponibles",
    "registros_excluidos", "pdv_distintos", "codigos_producto_distintos",
    "categorias_distintas", "incluidos_categoria_faltante",
)

def meses_del_periodo(inicio, fin):
    return [(y, m) for y in range(inicio.year, fin.year + 1)
            for m in range(1, 13)
            if (inicio.year, inicio.month) <= (y, m) <= (fin.year, fin.month)]

def cargar_configuracion(raiz):
    ruta = raiz / "datos_privados" / "configuracion_local.json"
    if not ruta.is_file():
        raise FileNotFoundError("Falta datos_privados/configuracion_local.json. Consulte el README.")
    with ruta.open(encoding="utf-8-sig") as f:
        cfg = json.load(f)
    cfg["inicio"] = date.fromisoformat(cfg["inicio"])
    cfg["fin"] = date.fromisoformat(cfg["fin"])
    if ((cfg["inicio"].month, cfg["inicio"].day) != (1, 1)
        or cfg["fin"] != date(cfg["inicio"].year + 2, 9, 15)):
        raise ValueError("El diseño reproducido requiere 65 quincenas desde el 1 de enero.")
    ref = cfg["referencias"]
    if set(ref) != set(CLAVES) or any(type(n) is not int or n < 0 for n in ref.values()):
        raise ValueError("Complete las referencias locales con conteos enteros no negativos.")
    if (ref["registros_totales"] != ref["registros_incluidos"] + ref["registros_excluidos"]
        or ref["registros_incluidos"] != ref["agotados"] + ref["disponibles"]):
        raise ValueError("Las referencias locales no concilian.")
    return cfg
