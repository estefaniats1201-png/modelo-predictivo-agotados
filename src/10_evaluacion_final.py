"""Etapa 10: evaluación temporal final, sin reajustar clasificadores ni umbrales.
ACA: logística, Random Forest, SVM lineal, regresión lineal.
Grado: logística, Random Forest, XGBoost. Selección previa: logística por AP de validación.
Complemento exclusivo de grado: calibración sigmoide de logística en validación,
antes de abrir prueba; no afecta los umbrales ni la comparación original.
Importancia por permutación agrupada calculada SOLO en validación.
Los modelos, las predicciones a nivel de fila y el calibrador son PRIVADOS.
Revisar incluso las salidas agregadas antes de publicar.
"""
import csv
import tempfile
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import calibration_curve
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
    confusion_matrix, f1_score, mean_absolute_error, mean_squared_error,
    precision_recall_curve, precision_score, r2_score, recall_score, roc_auc_score, roc_curve)

RAIZ = Path(__file__).resolve().parent.parent
PRIV = RAIZ / "datos_privados" / "procesados"
EVID = RAIZ / "evidencias"
GRAF = RAIZ / "resultados" / "10_evaluacion"
SEED = 42
MODELOS = ["regresion_logistica", "random_forest", "svm_lineal", "xgboost"]
SELECT = "regresion_logistica"
ETIQUETAS = {"regresion_logistica": "Regresión logística", "random_forest": "Random Forest",
             "svm_lineal": "SVM lineal", "xgboost": "XGBoost",
             "baseline_persistencia": "Persistencia", "baseline_mayoritaria": "Clase mayoritaria"}
COLORES = {"regresion_logistica":"#2563A6","random_forest":"#24805F","svm_lineal":"#AA6B24",
           "xgboost":"#8554A1","baseline_persistencia":"#656565","baseline_mayoritaria":"#999999"}


def cargar(tarea, parte):
    with np.load(PRIV / f"08_{tarea}_{parte}.npz", allow_pickle=False) as f:
        d = {k: f[k] for k in f.files}
    q = d["quincena_objetivo"]
    a, b = {"entrenamiento": (2,42), "validacion": (43,52), "prueba": (53,65)}[parte]
    if not np.all((q >= f"Q{a:03}") & (q <= f"Q{b:03}")):
        raise ValueError("Partición temporal incorrecta.")
    if len(d["X"]) != len(d["y"]) or not np.isfinite(d["X"]).all() or not np.isfinite(d["y"]).all():
        raise ValueError("Matriz inválida.")
    if tarea == "clasificacion" and set(np.unique(d["y"])) != {0,1}:
        raise ValueError("Se requieren las dos clases.")
    return d


def score(bundle, X):
    if X.shape[1] != bundle["columnas"]:
        raise ValueError("Número de columnas no coincide.")
    modelo = bundle["modelo"]
    s = modelo.predict_proba(X)[:, 1] if bundle["metodo_puntuacion"] == "predict_proba" else modelo.decision_function(X)
    if not np.isfinite(s).all():
        raise ValueError("Puntuaciones no finitas.")
    return s


def metricas_clas(nombre, y, s, umbral, tipo):
    pred = (s >= umbral).astype(np.int8)
    vn, fp, fn, vp = confusion_matrix(y, pred, labels=[0,1]).ravel()
    return dict(modelo=nombre, registros=len(y), agotados_reales=int(y.sum()),
        roc_auc=roc_auc_score(y,s), average_precision=average_precision_score(y,s),
        exactitud=accuracy_score(y,pred), precision=precision_score(y,pred,zero_division=0),
        sensibilidad=recall_score(y,pred,zero_division=0), f1=f1_score(y,pred,zero_division=0),
        especificidad=vn/(vn+fp), vn=int(vn), fp=int(fp), fn=int(fn), vp=int(vp),
        umbral=umbral,tipo_puntuacion=tipo)


def metricas_reg(nombre,y,pred):
    return dict(modelo=nombre,registros=len(y),mae_pp=mean_absolute_error(y,pred),
                rmse_pp=np.sqrt(mean_squared_error(y,pred)),r2=r2_score(y,pred),
                predicciones_fuera_0_100=int(((pred<0)|(pred>100)).sum()))


def csv_out(path, filas):
    if not filas:
        raise ValueError("Sin filas para guardar.")
    with path.open("x",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(filas[0]),delimiter=";")
        w.writeheader(); w.writerows(filas)


def grupos_columnas(tarea):
    p=joblib.load(PRIV/f"08_{tarea}_preprocesador.joblib")
    cols=p["columnas"]
    out={}
    for v in p["features"]:
        idx=[i for i,c in enumerate(cols) if c in (f"num__{v}",f"num__missingindicator_{v}")
             or c.startswith(f"cat__{v}_")]
        if not idx: raise ValueError(f"No se identificaron columnas transformadas de {v}.")
        out[v]=idx
    if sorted(i for idx in out.values() for i in idx)!=list(range(len(cols))):
        raise ValueError("Grupos de variables no concilian.")
    return out


def permutacion(nombre,bundle,d,grupos,reg=False):
    X,y=d["X"],d["y"]
    predecir=(lambda a: bundle["modelo"].predict(a)) if reg else (lambda a:score(bundle,a))
    valor=lambda p: mean_absolute_error(y,p) if reg else average_precision_score(y,p)
    referencia=valor(predecir(X))
    rng=np.random.default_rng(SEED)
    filas=[]
    for v,indices in grupos.items():
        diferencias=[]
        for _ in range(3):
            copia=X.copy()
            perm=rng.permutation(len(X))
            copia[:,indices]=X[perm][:,indices]
            medida=valor(predecir(copia))
            diferencias.append(medida-referencia if reg else referencia-medida)
        filas.append(dict(modelo=nombre,variable=v,particion="validacion",repeticiones=3,
                          metrica="incremento_MAE_pp" if reg else "disminucion_AP",
                          importancia_media=float(np.mean(diferencias)),
                          desviacion=float(np.std(diferencias))))
    return filas


def curva(path,y,puntuaciones,nombres,pr=False):
    fig,ax=plt.subplots(figsize=(8,5))
    for n in nombres:
        s=puntuaciones[n]
        if pr:
            p,r,_=precision_recall_curve(y,s)
            ax.plot(r,p,label=f"{ETIQUETAS[n]} (AP={average_precision_score(y,s):.3f})",
                    color=COLORES[n],linewidth=1.7)
        else:
            fpr,tpr,_=roc_curve(y,s)
            ax.plot(fpr,tpr,label=f"{ETIQUETAS[n]} (AUC={roc_auc_score(y,s):.3f})",
                    color=COLORES[n],linewidth=1.7,linestyle="--" if n.startswith("baseline") else "-")
    if pr:
        ax.axhline(y.mean(),color="#999999",ls=":",label="Prevalencia de prueba")
        ax.set(xlabel="Sensibilidad",ylabel="Precisión",title="Curvas precisión–sensibilidad · Prueba")
    else:
        ax.plot([0,1],[0,1],color="#999999",ls=":",label="Azar")
        ax.set(xlabel="Tasa de falsos positivos",ylabel="Sensibilidad",title="Curvas ROC · Prueba")
    ax.set(xlim=(0,1),ylim=(0,1.02)); ax.grid(alpha=.2); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path,dpi=200); plt.close(fig)


def matrices(path,filas,nombres):
    fig,axs=plt.subplots(1, len(nombres), figsize=(3.6*len(nombres),3.6))
    for ax,n in zip(np.atleast_1d(axs),nombres):
        r=next(x for x in filas if x["modelo"]==n)
        mat=np.array([[r["vn"],r["fp"]],[r["fn"],r["vp"]]])
        ax.imshow(mat,cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j,i,f"{mat[i,j]:,}",ha="center",va="center",
                        color="white" if mat[i,j] > mat.max()*.55 else "#172B44")
        ax.set(xticks=[0,1],yticks=[0,1],xticklabels=["Disponible","Agotado"],
               yticklabels=["Disponible","Agotado"],xlabel="Predicción",ylabel="Estado real",
               title=ETIQUETAS[n],aspect="equal")
        ax.tick_params(labelsize=8)
    fig.tight_layout(); fig.savefig(path,dpi=200); plt.close(fig)


def main():
    archivos_e=["10_metricas_clasificacion_prueba.csv","10_metricas_regresion_prueba.csv",
                "10_importancia_variables_validacion.csv","10_calibracion_logistica_prueba.csv",
                "10_desempeno_por_paridad_prueba.csv","10_tablero_agregado_prueba.csv",
                "10_regresion_por_quincena_prueba.csv"]
    archivos_p=["10_calibrador_logistica_privado.joblib","10_predicciones_logistica_prueba_privadas.parquet"]
    archivos_g=["10_roc_ACA.png","10_roc_grado.png","10_pr_ACA.png","10_pr_grado.png",
                "10_confusion_ACA.png","10_confusion_grado.png",
                "10_regresion_ACA.png","10_calibracion_grado.png"]
    destino={**{n:EVID/n for n in archivos_e},**{n:PRIV/n for n in archivos_p},**{n:GRAF/n for n in archivos_g}}
    if any(p.exists() for p in destino.values()):
        raise FileExistsError("Existen salidas 10. No se sobrescriben.")
    bundles={n:joblib.load(PRIV/f"09_modelo_{n}.joblib") for n in MODELOS}
    regbundle=joblib.load(PRIV/"09_modelo_regresion_lineal.joblib")
    # Verificar umbrales congelados en etapa 09.
    cfg={}
    for g in ["comun","aca","grado"]:
        with (EVID/f"09_configuracion_{g}.json").open(encoding="utf-8") as f:
            cfg.update(json.load(f)["modelos"])
    for n,b in bundles.items():
        if float(b["umbral"])!=float(cfg[n]["umbral_validacion"]):
            raise ValueError("Umbral guardado no coincide con configuración 09.")
    # Todas las operaciones de ajuste/interpretación se realizan ANTES de abrir prueba.
    val=cargar("clasificacion","validacion")
    valreg=cargar("regresion_ACA","validacion")
    print("Calculando importancia de variables en validacion, sin abrir prueba...",flush=True)
    imp=[]
    gc=grupos_columnas("clasificacion")
    gr=grupos_columnas("regresion_ACA")
    for n,b in bundles.items():
        print(f"Importancia: {n}",flush=True)
        imp.extend(permutacion(n,b,val,gc))
    imp.extend(permutacion("regresion_lineal",regbundle,valreg,gr,reg=True))
    # Calibración complementaria de la candidata, no altera su clasificación.
    logit_val=bundles[SELECT]["modelo"].decision_function(val["X"]).reshape(-1,1)
    calibrador=LogisticRegression(solver="lbfgs",max_iter=1000)
    calibrador.fit(logit_val,val["y"])
    if calibrador.coef_[0,0]<=0:
        raise ValueError("Calibración no monótona creciente; revisar antes de abrir prueba.")
    media_train=float(cargar("clasificacion","entrenamiento")["y"].mean())
    print("Modelos y umbrales congelados. Abriendo conjunto de prueba...",flush=True)

    test=cargar("clasificacion","prueba")
    rt=cargar("regresion_ACA","prueba")
    y=test["y"]; yr=rt["y"]
    puntuaciones={n:score(b,test["X"]) for n,b in bundles.items()}
    puntuaciones.update(baseline_persistencia=test["baseline"],baseline_mayoritaria=np.full(len(y),media_train))
    filas=[]
    for n,s in puntuaciones.items():
        umbral=bundles[n]["umbral"] if n in bundles else 0.5
        tipo=bundles[n]["metodo_puntuacion"] if n in bundles else "regla_referencia"
        m=metricas_clas(n,y,s,umbral,tipo); filas.append(m)
        print(f'{n}: AUC={m["roc_auc"]:.6f} | AP={m["average_precision"]:.6f} | F1={m["f1"]:.6f} | '
              f'precision={m["precision"]:.6f} | sensibilidad={m["sensibilidad"]:.6f}')
    regpred=regbundle["modelo"].predict(rt["X"])
    rfilas=[metricas_reg("regresion_lineal",yr,regpred),metricas_reg("baseline_tasa_actual",yr,rt["baseline"]),
            metricas_reg("baseline_media_entrenamiento",yr,np.full(len(yr),regbundle["media_entrenamiento"]))]
    for m in rfilas:
        print(f'{m["modelo"]}: MAE={m["mae_pp"]:.6f} pp | RMSE={m["rmse_pp"]:.6f} pp | '
              f'R2={m["r2"]:.6f} | fuera_0_100={m["predicciones_fuera_0_100"]}')
    logit_test=bundles[SELECT]["modelo"].decision_function(test["X"]).reshape(-1,1)
    pcal=calibrador.predict_proba(logit_test)[:,1]
    calfilas=[dict(metodo=n,registros=len(y),brier=brier_score_loss(y,p),
                   probabilidad_media=float(p.mean()),prevalencia_observada=float(y.mean()))
              for n,p in [("logistica_ponderada_sin_calibrar",puntuaciones[SELECT]),
                          ("logistica_calibrada_validacion",pcal),("prevalencia_entrenamiento",np.full(len(y),media_train))]]
    for m in calfilas:
        print(f'{m["metodo"]}: Brier={m["brier"]:.6f} | media={m["probabilidad_media"]:.6f}')
    alert=(puntuaciones[SELECT]>=bundles[SELECT]["umbral"]).astype(np.int8)
    q=test["quincena_objetivo"]; par=np.array([int(i[1:])%2 for i in q])
    parfilas=[]
    for i,lab in [(1,"impar"),(0,"par")]:
        mask=par==i
        if mask.sum() and len(np.unique(y[mask]))==2:
            m=metricas_clas(SELECT,y[mask],puntuaciones[SELECT][mask],bundles[SELECT]["umbral"],"predict_proba")
            parfilas.append({"paridad":lab,**m})
    pred_df=pd.DataFrame(dict(pdv_id=test["pdv_id"],sku_id=test["sku_id"],
        quincena_t=test["quincena_t"],quincena_objetivo=q,estado_real=y,
        puntuacion=puntuaciones[SELECT],probabilidad_calibrada=pcal,alerta=alert))
    tablero=[]
    for periodo,g in pred_df.groupby("quincena_objetivo",sort=True):
        tablero.append(dict(quincena_objetivo=periodo,observaciones=len(g),
            agotados_reales=int(g.estado_real.sum()),alertas=int(g.alerta.sum()),
            verdaderos_positivos=int(((g.alerta==1)&(g.estado_real==1)).sum()),
            falsos_positivos=int(((g.alerta==1)&(g.estado_real==0)).sum()),
            falsos_negativos=int(((g.alerta==0)&(g.estado_real==1)).sum()),
            tasa_real_pct=100*g.estado_real.mean(),tasa_alertas_pct=100*g.alerta.mean(),
            probabilidad_calibrada_media_pct=100*g.probabilidad_calibrada.mean()))
    regq=[]
    for periodo in np.unique(rt["quincena_objetivo"]):
        mask=rt["quincena_objetivo"]==periodo
        regq.append(dict(quincena_objetivo=periodo,observaciones=int(mask.sum()),
                         media_real_pct=float(yr[mask].mean()),media_predicha_pct=float(regpred[mask].mean()),
                         mae_pp=mean_absolute_error(yr[mask],regpred[mask])))
    with tempfile.TemporaryDirectory(prefix="10_",dir=PRIV) as td:
        tmp=Path(td)
        for n,datos in zip(archivos_e,[filas,rfilas,imp,calfilas,parfilas,tablero,regq]):
            csv_out(tmp/n,datos)
        joblib.dump({"calibrador":calibrador,"modelo_origen":SELECT,
                     "ajuste":"validacion","umbral_original":bundles[SELECT]["umbral"]},tmp/archivos_p[0])
        pred_df.to_parquet(tmp/archivos_p[1],index=False)
        for grupo,nombres in [("ACA",MODELOS[:3]),("grado",[MODELOS[0],MODELOS[1],MODELOS[3]])]:
            curva(tmp/f"10_roc_{grupo}.png",y,puntuaciones,nombres+["baseline_persistencia"])
            curva(tmp/f"10_pr_{grupo}.png",y,puntuaciones,nombres+["baseline_persistencia"],pr=True)
            matrices(tmp/f"10_confusion_{grupo}.png",filas,nombres)
        fig,ax=plt.subplots(figsize=(8,4.5))
        xx=[r["quincena_objetivo"] for r in regq]
        ax.plot(xx,[r["media_real_pct"] for r in regq],marker="o",label="Media observada")
        ax.plot(xx,[r["media_predicha_pct"] for r in regq],marker="s",label="Media predicha")
        ax.set(xlabel="Quincena objetivo",ylabel="Tasa de agotamiento (%)",title="Regresión lineal · Prueba (medias por quincena)")
        ax.tick_params(axis="x",rotation=45); ax.legend();ax.grid(alpha=.2)
        fig.tight_layout();fig.savefig(tmp/"10_regresion_ACA.png",dpi=200);plt.close(fig)
        fig,ax=plt.subplots(figsize=(6,5))
        for p,lab in [(puntuaciones[SELECT],"Puntuación ponderada"),(pcal,"Calibración en validación")]:
            fr,mp=calibration_curve(y,p,n_bins=10,strategy="quantile")
            ax.plot(mp,fr,marker="o",label=lab)
        ax.plot([0,1],[0,1],ls=":",color="#777777",label="Calibración ideal")
        ax.set(xlabel="Predicción media",ylabel="Fracción observada agotada",title="Calibración de regresión logística · Prueba",
               xlim=(0,1),ylim=(0,1))
        ax.grid(alpha=.2);ax.legend();fig.tight_layout();fig.savefig(tmp/"10_calibracion_grado.png",dpi=200);plt.close(fig)
        GRAF.mkdir(parents=True,exist_ok=True)
        for n,p in destino.items():
            (tmp/n).rename(p)
    print("RESULTADO: EVALUACION FINAL COMPLETADA. NO SE REAJUSTARON CLASIFICADORES NI UMBRALES.")
    print("Evidencias agregadas etapa 10, graficas resultados/10_evaluacion.")
    print("Predicciones por fila y calibrador: PRIVADOS. Revisar divulgacion de resultados agregados.")


if __name__=="__main__":
    main()
