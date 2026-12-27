"""
Modelo predictivo de agotados - Etapa 6: análisis exploratorio (EDA).
Lee exclusivamente la base de cinco campos desidentificada y privada.
Verifica unicidad y conciliación; no modifica datos ni entrena modelos.
Las tasas se refieren a observaciones válidas, no al surtido esperado.
Los gráficos y las tablas permanecen sujetos a revisión de divulgación.
Solo utiliza biblioteca estándar de Python.
"""
import csv
import math
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from xml.sax.saxutils import escape

RAIZ = Path(__file__).resolve().parent.parent
PRIVADOS = RAIZ / "datos_privados" / "procesados"
EVIDENCIAS = RAIZ / "evidencias"
GRAFICOS = RAIZ / "resultados" / "06_eda"
BASE = PRIVADOS / "05_base_analitica_privada.csv"
REPORTE5 = EVIDENCIAS / "05_limpieza_y_desidentificacion.csv"
CAMPOS = ["pdv_id","sku_id","categoria_id","quincena_id","estado_agotado"]
QUINCENAS = [f"Q{i:03d}" for i in range(1,66)]
QVALIDAS = set(QUINCENAS)
SALIDAS = {
    "resumen": EVIDENCIAS / "06_resumen_eda.csv",
    "quincenas": EVIDENCIAS / "06_eda_quincenas.csv",
    "categorias": EVIDENCIAS / "06_eda_categorias.csv",
    "transiciones": EVIDENCIAS / "06_eda_transiciones.csv",
    "sku": PRIVADOS / "06_tasas_por_sku_privado.csv",
    "pdv": PRIVADOS / "06_tasas_por_pdv_privado.csv",
    "tasa": GRAFICOS / "06_tasa_agotados_por_quincena.svg",
    "volumen": GRAFICOS / "06_volumen_por_quincena.svg",
    "categoria": GRAFICOS / "06_tasa_por_categoria.svg",
}


def tasa(c):
    n = c[0] + c[1]
    return c[1] / n if n else None


def pct(x):
    return "" if x is None else f"{100*x:.4f}"


def escribir_csv(ruta, campos, filas):
    with ruta.open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(campos)
        w.writerows(filas)


def lectura_referencia():
    with REPORTE5.open(encoding="utf-8-sig", newline="") as f:
        return {r["indicador"]:int(r["resultado"]) for r in csv.DictReader(f)}


def comprobar(ref, k, n):
    if ref.get(k) != n:
        raise ValueError(f"No coincide la etapa 05: {k}.")


def svg_text(x,y,s,size=12,anchor="start",weight="normal",color="#233B50"):
    return (f'<text x="{x}" y="{y}" font-family="Arial,sans-serif" font-size="{size}" '
            f'font-weight="{weight}" text-anchor="{anchor}" fill="{color}">{escape(str(s))}</text>')


def svg_inicio(w,h):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
            f'<rect width="{w}" height="{h}" fill="white"/>']


def svg_guardar(ruta, partes):
    with ruta.open("x",encoding="utf-8") as f:
        f.write("\n".join(partes+["</svg>"]))


def grafico_temporal(ruta, datos, titulo, unidad, porcentaje):
    w,h = 1120, 420
    l,r,t,b = 85, 38, 70, 76
    pw,ph = w-l-r,h-t-b
    valores = [v for v in datos if v is not None]
    maximo = max(valores, default=0)
    # Escala con cinco intervalos y cero visible.
    escala = 5 if porcentaje else 10_000
    techo = max(escala, math.ceil(maximo/escala)*escala)
    if not porcentaje:
        techo = max(5*escala, math.ceil(maximo/(5*escala))*5*escala)
    pasos = 5
    partes = svg_inicio(w,h)
    partes.append(svg_text(l,32,titulo,22,weight="bold"))
    partes.append(svg_text(l,53,unidad,13,color="#415766"))
    xs = [l+pw*i/(len(datos)-1) for i in range(len(datos))]
    def y(v): return t+ph*(1-v/techo)
    for i in range(pasos+1):
        valor = techo*i/pasos
        yy = y(valor)
        partes.append(f'<line x1="{l}" x2="{w-r}" y1="{yy}" y2="{yy}" stroke="#D8E0E6" stroke-width="1"/>')
        etiqueta = f"{valor:g} %" if porcentaje else f"{valor:,.0f}".replace(",",".")
        partes.append(svg_text(l-9,yy+4,etiqueta,12,"end"))
    if porcentaje:
        segmento = []
        for xx,v in zip(xs,datos):
            if v is None:
                if segmento:
                    partes.append(f'<polyline points="{" ".join(segmento)}" fill="none" stroke="#27677C" stroke-width="2.5"/>')
                    segmento=[]
            else:
                segmento.append(f"{xx:.2f},{y(v):.2f}")
        if segmento:
            partes.append(f'<polyline points="{" ".join(segmento)}" fill="none" stroke="#27677C" stroke-width="2.5"/>')
        for xx,v in zip(xs,datos):
            if v is not None:
                partes.append(f'<circle cx="{xx:.2f}" cy="{y(v):.2f}" r="2.4" fill="#27677C"/>')
    else:
        bw = pw/len(datos)*0.72
        for xx,v in zip(xs,datos):
            if v is not None:
                partes.append(f'<rect x="{xx-bw/2:.2f}" y="{y(v):.2f}" width="{bw:.2f}" height="{t+ph-y(v):.2f}" fill="#52829B"/>')
    for i,xx in enumerate(xs):
        if i%8==0 or i==len(xs)-1:
            partes.append(svg_text(xx,t+ph+21,QUINCENAS[i],11,"middle"))
    partes.append(svg_text(w/2,h-18,"Quincena transformada",13,"middle"))
    svg_guardar(ruta,partes)


def grafico_categorias(ruta, categorias):
    w = 1050
    items = sorted(categorias.items())
    h = 110 + 32*len(items)
    l,r = 110,245
    pw=w-l-r
    vals=[100*tasa(c) for _,c in items]
    techo=max(5,math.ceil(max(vals,default=0)/5)*5)
    partes=svg_inicio(w,h)
    partes.append(svg_text(25,32,"Tasa observada de agotados por categoría",22,weight="bold"))
    partes.append(svg_text(25,54,"Porcentaje de observaciones válidas; n = denominador",12))
    for i,(cat,c) in enumerate(items):
        y=72+i*32; v=100*tasa(c); n=c[0]+c[1]
        partes.append(svg_text(l-12,y+14,cat,13,"end"))
        partes.append(f'<rect x="{l}" y="{y}" width="{pw*v/techo:.2f}" height="20" fill="#27677C"/>')
        etiqueta=f"{v:.2f} % | n={n:,}".replace(",",".")
        partes.append(svg_text(l+pw*v/techo+8,y+14,etiqueta,12))
    svg_guardar(ruta,partes)


def main():
    if not BASE.is_file() or not REPORTE5.is_file():
        raise ValueError("Falta la base privada o la evidencia de la etapa 05.")
    GRAFICOS.mkdir(parents=True,exist_ok=True)
    if any(p.exists() for p in SALIDAS.values()):
        raise ValueError("Ya existen salidas 06. Conserva la versión anterior antes de repetir.")

    ref=lectura_referencia()
    total=Counter()
    qs, cats, skus, pdvs=(defaultdict(Counter) for _ in range(4))
    q_pdvs,q_skus,q_cats=(defaultdict(set) for _ in range(3))
    ultimo={}
    trans=Counter()
    pares_multiples=0
    anterior=None
    n=0

    print("INICIANDO VALIDACION Y ANALISIS EXPLORATORIO",flush=True)
    with BASE.open(encoding="utf-8-sig",newline="") as f:
        lector=csv.DictReader(f)
        if lector.fieldnames!=CAMPOS:
            raise ValueError("La base no contiene exactamente las cinco variables esperadas.")
        for r in lector:
            n+=1
            if None in r or any(r.get(k) is None for k in CAMPOS):
                raise ValueError("Fila con estructura CSV inválida.")
            p,s,c,q,y=[r[k] for k in CAMPOS]
            if (not re.fullmatch(r"PDV_\d{4,}",p) or not re.fullmatch(r"SKU_\d{4,}",s)
                or not re.fullmatch(r"CAT_\d{4,}",c) or q not in QVALIDAS or y not in ("0","1")):
                raise ValueError("Identificador, periodo o estado no válido; revisar etapa 05.")
            clave=(q,p,s)
            if anterior is not None and clave<=anterior:
                raise ValueError("Clave duplicada o archivo desordenado; revisar etapa 05.")
            anterior=clave
            y=int(y); qn=int(q[1:])
            total[y]+=1; qs[q][y]+=1; cats[c][y]+=1; skus[s][y]+=1; pdvs[p][y]+=1
            q_pdvs[q].add(p);q_skus[q].add(s);q_cats[q].add(c)
            par=(p,s)
            previo=ultimo.get(par)
            if previo is None:
                ultimo[par]=(qn,y,1)
            else:
                q_previo,y_previo,veces=previo
                if veces==1:
                    pares_multiples+=1
                if qn==q_previo+1:
                    trans[(y_previo,y)]+=1
                ultimo[par]=(qn,y,veces+1)
            if n%500_000==0:
                print(f"Observaciones analizadas: {n:,}",flush=True)

    for k,v in (
        ("registros_finales",n),("agotados_finales",total[1]),
        ("disponibles_finales",total[0]),("pdv_finales_distintos",len(pdvs)),
        ("sku_operativos_finales_distintos",len(skus)),
        ("categorias_finales_distintas",len(cats)),
        ("quincenas_con_observaciones_finales",len(qs)),
    ):
        comprobar(ref,k,v)

    resumen=[
        ("registros_finales",n),("agotados",total[1]),("disponibles",total[0]),
        ("tasa_agotado_porcentaje",pct(tasa(total))),("pdv_distintos",len(pdvs)),
        ("sku_operativos_distintos",len(skus)),("categorias_distintas",len(cats)),
        ("quincenas_observadas",len(qs)),("clave_duplicada_detectada",0),
        ("pares_pdv_sku_distintos",len(ultimo)),
        ("pares_observados_en_multiples_quincenas",pares_multiples),
        ("transiciones_consecutivas_observadas",sum(trans.values())),
        ("agotado_a_agotado",trans[(1,1)]),("agotado_a_disponible",trans[(1,0)]),
        ("disponible_a_agotado",trans[(0,1)]),("disponible_a_disponible",trans[(0,0)]),
        ("persistencia_agotado_porcentaje",pct(trans[(1,1)]/(trans[(1,0)]+trans[(1,1)]) if trans[(1,0)]+trans[(1,1)] else None)),
        ("incidencia_agotado_desde_disponible_porcentaje",pct(trans[(0,1)]/(trans[(0,0)]+trans[(0,1)]) if trans[(0,0)]+trans[(0,1)] else None)),
    ]
    if qs:
        bajo=min(qs,key=lambda q:tasa(qs[q])); alto=max(qs,key=lambda q:tasa(qs[q]))
        menor=min(qs,key=lambda q:sum(qs[q].values())); mayor=max(qs,key=lambda q:sum(qs[q].values()))
        resumen.extend([("quincena_menor_tasa",bajo),("menor_tasa_porcentaje",pct(tasa(qs[bajo]))),
                        ("quincena_mayor_tasa",alto),("mayor_tasa_porcentaje",pct(tasa(qs[alto]))),
                        ("quincena_menor_volumen",menor),("menor_volumen",sum(qs[menor].values())),
                        ("quincena_mayor_volumen",mayor),("mayor_volumen",sum(qs[mayor].values()))])
    for nombre,d in (("sku",skus),("pdv",pdvs)):
        resumen.append((f"mediana_no_ponderada_tasas_{nombre}_porcentaje",
                        pct(statistics.median(tasa(x) for x in d.values()))))

    escribir_csv(SALIDAS["resumen"],["indicador","resultado"],resumen)
    escribir_csv(SALIDAS["quincenas"],
        ["quincena_id","agotados","disponibles","observaciones_validas","tasa_agotado_porcentaje","pdv_observados","sku_observados","categorias_observadas"],
        ((q,qs[q][1],qs[q][0],sum(qs[q].values()),pct(tasa(qs[q])),
          len(q_pdvs[q]),len(q_skus[q]),len(q_cats[q])) for q in QUINCENAS))
    escribir_csv(SALIDAS["categorias"],
        ["categoria_id","agotados","disponibles","observaciones_validas","tasa_agotado_porcentaje"],
        ((c,k[1],k[0],sum(k.values()),pct(tasa(k))) for c,k in sorted(cats.items())))
    escribir_csv(SALIDAS["transiciones"],
        ["estado_t","estado_t_siguiente","transiciones_observadas","total_desde_estado_t","porcentaje_condicional"],
        ((a,b,trans[(a,b)],trans[(a,0)]+trans[(a,1)],
          pct(trans[(a,b)]/(trans[(a,0)]+trans[(a,1)]) if trans[(a,0)]+trans[(a,1)] else None))
         for a in (0,1) for b in (0,1)))
    for salida,grupo in (("sku",skus),("pdv",pdvs)):
        escribir_csv(SALIDAS[salida],
            [f"{salida}_id","agotados","disponibles","observaciones_validas","tasa_agotado_porcentaje"],
            ((i,k[1],k[0],sum(k.values()),pct(tasa(k))) for i,k in sorted(grupo.items())))

    grafico_temporal(SALIDAS["tasa"],
        [100*tasa(qs[q]) if tasa(qs[q]) is not None else None for q in QUINCENAS],
        "Tasa observada de agotados por quincena","Agotados / observaciones válidas (%)",True)
    grafico_temporal(SALIDAS["volumen"],[sum(qs[q].values()) for q in QUINCENAS],
        "Volumen de observaciones válidas por quincena","Número de observaciones",False)
    grafico_categorias(SALIDAS["categoria"],cats)

    print("\n"+"="*55)
    print("RESUMEN ANALISIS EXPLORATORIO")
    print("="*55)
    for k,v in resumen:
        print(f"{k}: {v:,}" if isinstance(v,int) else f"{k}: {v}")
    print("RESULTADO: BASE CONCILIADA, CLAVES UNICAS Y EDA COMPLETADO")
    print("Evidencias: 06_resumen_eda.csv, 06_eda_quincenas.csv, 06_eda_categorias.csv, 06_eda_transiciones.csv")
    print("Graficos: carpeta resultados/06_eda. Revisar divulgacion antes de publicar.")
    print("Reportes por SKU y PDV: PRIVADOS.")
    print("No se modifico la base ni se entrenaron modelos.")


if __name__=="__main__":
    try:
        main()
    except (ValueError, FileNotFoundError) as e:
        raise SystemExit("Revisar entrada o evidencia: " + (str(e) if isinstance(e,ValueError) else type(e).__name__))
