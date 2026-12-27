"""Proyecto de grado — tablas PRIVADAS para un prototipo Power BI.
Prueba histórica (Q053-Q065) separada de la proyección no observada Q066.
No se entrena ni modifica ningún modelo. No se publica ninguna tabla.
Los niveles de probabilidad son bandas descriptivas propuestas, no validadas.
"""
import csv
import tempfile
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

RAIZ=Path(__file__).resolve().parent.parent
PRIV=RAIZ/"datos_privados"/"procesados"
TAB=RAIZ/"datos_privados"/"tablero_powerbi"
EVID=RAIZ/"evidencias"
BASE=PRIV/"05_base_analitica_privada.parquet"
DEST={"hist":TAB/"11_evaluacion_historica_privada.csv",
      "proy":TAB/"11_proyeccion_Q066_privada.csv",
      "resumen":EVID/"11_resumen_tablero.csv"}


def bandas(p):
    if not np.isfinite(p).all() or ((p<0)|(p>1)).any():
        raise ValueError("Probabilidades fuera del intervalo 0-1.")
    return pd.cut(p,bins=[-np.inf,.3,.6,np.inf],labels=["Bajo","Medio","Alto"],right=True)


def guardar(df,ruta):
    df.to_csv(ruta,index=False,sep=";",encoding="utf-8-sig",mode="x")


def main():
    if any(p.exists() for p in DEST.values()):
        raise FileExistsError("Existe una salida 11. No se sobrescribe.")
    print("INICIANDO PREPARACION TABLERO POWER BI (PRIVADO)")
    prep=joblib.load(PRIV/"08_clasificacion_preprocesador.joblib")
    modelo=joblib.load(PRIV/"09_modelo_regresion_logistica.joblib")
    cal=joblib.load(PRIV/"10_calibrador_logistica_privado.joblib")
    if cal["modelo_origen"]!="regresion_logistica" or cal["umbral_original"]!=modelo["umbral"]:
        raise ValueError("Calibrador no corresponde al modelo congelado.")
    # Evaluación retrospectiva: utilizar predicciones YA calculadas en la etapa 10.
    hist=pd.read_parquet(PRIV/"10_predicciones_logistica_prueba_privadas.parquet")
    coords=["pdv_id","sku_id","quincena_t","quincena_objetivo"]
    metadata=pd.read_parquet(PRIV/"07_matriz_clasificacion_privada.parquet",
      columns=coords+["categoria_t","estado_t","objetivo_agotado"],
      filters=[("quincena_objetivo",">=","Q053")])
    hist=hist.merge(metadata,on=coords,how="left",validate="one_to_one",indicator=True)
    if len(hist)!=len(metadata) or not (hist["_merge"]=="both").all() or not (hist.estado_real==hist.objetivo_agotado).all():
        raise ValueError("No concilian predicciones históricas y matriz 07.")
    hist=hist.drop(columns=["_merge","objetivo_agotado"])
    hist["nivel_riesgo"]=bandas(hist.probabilidad_calibrada.to_numpy())
    hist["cohorte"]="Prueba historica"
    # Proyección de Q066: solo pares observados en Q065; no requiere etiqueta futura.
    origen=pd.read_parquet(BASE,filters=[("quincena_id","==","Q065")])
    if origen.empty or origen.duplicated(["pdv_id","sku_id"]).any():
        raise ValueError("No hay pares válidos únicos en Q065.")
    keys=set(zip(origen.pdv_id,origen.sku_id))
    historico={k:[] for k in keys}
    ultimo={}
    pf=pq.ParquetFile(BASE)
    try:
        for batch in pf.iter_batches(batch_size=65536,columns=["pdv_id","sku_id","quincena_id","estado_agotado"]):
            c=batch.to_pydict()
            for pdv,sku,qstr,estado in zip(c["pdv_id"],c["sku_id"],c["quincena_id"],c["estado_agotado"]):
                k=(pdv,sku)
                if k not in keys: continue
                q=int(qstr[1:])
                if not 1<=q<=65 or estado not in (0,1):
                    raise ValueError("Periodo o estado inválido.")
                if estado==1: ultimo[k]=max(ultimo.get(k,0),q)
                if q>=62: historico[k].append((q,estado))
    finally:
        pf.close()

    filas=[]
    for pdv,sku,cat,qstr,estado in origen[["pdv_id","sku_id","categoria_id","quincena_id","estado_agotado"]].itertuples(index=False,name=None):
        k=(pdv,sku); h=historico[k]
        if not h or (65,estado) not in h or len(set(q for q,_ in h))!=len(h):
            raise ValueError("Historial de Q065 inconsistente.")
        prev=next((s for q,s in h if q==64),None)
        filas.append((pdv,sku,"Q065","Q066",cat,estado,len(h),sum(s for _,s in h)/len(h),
                       65-ultimo[k] if k in ultimo else np.nan,prev))
    proy=pd.DataFrame(filas,columns=coords+["categoria_t","estado_t","n_obs_4q","tasa_agotados_4q",
                                              "quincenas_desde_agotado","estado_t_1"])
    X=prep["preprocesador"].transform(proy[prep["features"]]).astype(np.float32)
    if X.shape[1]!=modelo["columnas"] or not np.isfinite(X).all():
        raise ValueError("Transformación no coincide con modelo.")
    lr=modelo["modelo"]
    prob=lr.predict_proba(X)[:,1]
    pcal=cal["calibrador"].predict_proba(lr.decision_function(X).reshape(-1,1))[:,1]
    proy["puntuacion"]=prob
    proy["probabilidad_calibrada"]=pcal
    proy["alerta"]=(prob>=modelo["umbral"]).astype(int)
    proy["nivel_riesgo"]=bandas(pcal)
    proy["cohorte"]="Proyeccion Q066 sin objetivo observado"
    # No se crea estado_real para Q066: nunca confundir proyección con prueba.
    proy=proy[coords+["categoria_t","estado_t","puntuacion","probabilidad_calibrada","alerta","nivel_riesgo","cohorte"]]
    resumen=[]
    for etiqueta,df in [("prueba_historica",hist),("proyeccion_Q066",proy)]:
        print(f"{etiqueta}: {len(df):,} filas, {int(df.alerta.sum()):,} alertas")
        for nivel in ["Bajo","Medio","Alto"]:
            g=df.loc[df.nivel_riesgo==nivel]
            resumen.append(dict(cohorte=etiqueta,nivel_riesgo=nivel,registros=len(g),alertas=int(g.alerta.sum()),
              agotados_reales=int(g.estado_real.sum()) if etiqueta=="prueba_historica" else "",
              probabilidad_media_pct=100*float(g.probabilidad_calibrada.mean()) if len(g) else ""))
        resumen.append(dict(cohorte=etiqueta,nivel_riesgo="Total",registros=len(df),alertas=int(df.alerta.sum()),
              agotados_reales=int(df.estado_real.sum()) if etiqueta=="prueba_historica" else "",
              probabilidad_media_pct=100*float(df.probabilidad_calibrada.mean())))
    TAB.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="11_",dir=PRIV) as td:
        t=Path(td)
        guardar(hist,t/DEST["hist"].name);guardar(proy,t/DEST["proy"].name)
        guardar(pd.DataFrame(resumen),t/DEST["resumen"].name)
        for p in DEST.values():
            (t/p.name).rename(p)
    print("RESULTADO: TABLAS PRIVADAS PARA POWER BI GENERADAS.")
    print("Q066 es una proyeccion al cierre del historial Q065, sin estado real ni metrica.")
    print("Evidencia agregada: 11_resumen_tablero.csv")
    print("Las bandas 0-30%, >30-60%, >60% son descriptivas; alerta usa umbral congelado.")

if __name__=="__main__":
    main()
