<div align="center">

# Explicabilidad (XAI) de un modelo de concesión de crédito

**XGBoost de scoring auditado con árbol subrogado, contrafactuales (DiCE), SHAP y LIME bajo dos políticas de coste: con un fallo de impago 10 veces más caro, el umbral baja de 0,49 a 0,09 y el coste esperado cae un 51 % frente a conceder a todos (test)**

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-notebooks-F37626?logo=jupyter&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-3.2-189FDD)
![Estado](https://img.shields.io/badge/estado-entregado-2B6CB0)

Máster MIAX · Bloque 4, Explicabilidad (Práctica B4-T2) · Julio 2026<br>
Óscar Romero Quincoces · Fernando Dapena Tauste · Daniel García López

[**Notebook de entrega**](notebooks/99_ENTREGA.ipynb) · [**Informe técnico (PDF)**](Informe_Tecnico_XAI_Credito.pdf) · [Informe visual (PDF)](report/informe_visual.pdf) · [Enunciado (PDF)](docs/taller_XAI.pdf)

</div>

> **EN** — Credit-scoring model (XGBoost on *Give Me Some Credit*) optimised for two cost matrices and audited with a surrogate tree, DiCE counterfactuals, SHAP and LIME.
> One estimator serves both scenarios; only the threshold moves (0.49 → 0.09), raising denials from 2.4 % to 18.5 % and cutting expected cost by 51 % vs approving everyone when a missed default costs 10×.

---

<p align="center"><img src="results/figures/mod_04_comparacion_escenarios.png" width="100%" alt="Umbral óptimo y tasa de denegación en los dos escenarios de coste"></p>
<p align="center"><sub>Coste esperado frente al umbral (normalizado a su mínimo) y tasa de denegación en producción: el escenario asimétrico desplaza el umbral de 0,493 a 0,091 y la denegación del 2,4 % al 18,5 %.</sub></p>

## En una frase

> Se entrena un único clasificador de impago a dos años y se elige el umbral que **minimiza el coste esperado** en cada
> escenario (coste de un falso negativo igual o 10 veces el de un falso positivo). Después se audita: **reglas de un
> árbol subrogado, contrafactuales para explicar a un cliente por qué se le deniega, SHAP global y local**, y técnicas
> adicionales (permutación, PDP/ICE, LIME, subgrupos de edad).

## Resultados

Datos: `cs_construccion.csv` (105.000 clientes, 6,68 % de impagos) dividido 80/20 en train y test estratificados, y
`cs_produccion.csv` (45.000 clientes sin etiqueta) para las predicciones entregables.

**Elección de modelo** (validación cruzada anti-fuga sobre train, coste esperado por cliente; menor es mejor):

| Familia | Coste CV, escenario 1 (C_FN = 1) | Coste CV, escenario 2 (C_FN = 10) | AUC CV |
|---|---:|---:|---:|
| **XGBoost** | **0,0623** | **0,3344** | **0,864** |
| MLP pequeña (Keras) | 0,0624 | — | 0,862 |
| MLP profunda (Keras) | 0,0626 | — | 0,863 |
| Regresión logística | 0,0629 | 0,3513 | 0,851 |
| Bandit LinUCB (propio) | 0,0629 | 0,3502 | — |
| Conceder a todos (referencia) | 0,0668 | 0,6683 | — |

**Modelo final en test** (21.000 clientes; un solo XGBoost, solo cambia el umbral):

| Escenario | C_FP | C_FN | Umbral óptimo (analítico) | Coste test | Conceder a todos | Mejora | Denegación test |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 · simétrico | 1 | 1 | 0,4934 (0,5) | 0,0634 | 0,0669 | 5,2 % | 2,4 % |
| 2 · asimétrico | 1 | 10 | 0,0906 (0,0909) | 0,3275 | 0,6686 | **51,0 %** | 18,7 % |

**Auditoría**

- **Árbol subrogado** (profundidad 5, 23 hojas): fidelidad global del 98,8 % (escenario 1) y 94,2 % (escenario 2). Las
  reglas muestran «dos personalidades de riesgo» según el umbral: con C_FN = 10 se deniega ya con utilización revolving
  alta aunque haya pocas moras (regla 1: revolving > 0,85, como mucho una mora y edad ≤ 49,5). Reglas legibles en escala original en
  [`reglas_subrogado_coste10.md`](results/tables/reglas_subrogado_coste10.md).
- **SHAP** (`TreeExplainer`): la utilización de crédito revolving domina (|SHAP| medio 0,79), seguida de las moras de
  30–59 días (0,35), los impagos de 90+ días (0,33) y la edad (0,23).
- **Contrafactuales (DiCE):** 2 casos por clase real y escenario; en los casos al borde del umbral bastan 1–2 cambios
  (p. ej. ingreso mensual), mientras que en las denegaciones fuertes no hay contrafactual accionable.
- **LIME frente a SHAP:** la variable más importante coincide solo en 2 de 6 casos y la correlación de rangos es de
  0,31–0,60; LIME varía entre ejecuciones, SHAP no.
- **Preprocesado:** `DebtRatio` guarda la deuda sin dividir cuando falta el ingreso; se recalcula y mejora la señal.

<table>
<tr>
<td width="50%"><img src="results/figures/shap_summary_coste10.png" alt="Importancia global SHAP en el escenario asimétrico"><br><sub><b>SHAP global.</b> Impacto de cada variable en la salida del XGBoost (escenario asimétrico); rojo = valor alto de la variable.</sub></td>
<td width="50%"><img src="results/figures/sub_05_arbol_bolsillo_coste10.png" alt="Árbol subrogado de profundidad 3 en el escenario asimétrico"><br><sub><b>Árbol de bolsillo.</b> Subrogado de profundidad 3 del escenario asimétrico (fidelidad 91,7 %): utilización revolving, impagos de 90+ días, moras de 30–59 días y edad.</sub></td>
</tr>
</table>

## Cómo funciona

```mermaid
flowchart LR
    A["01 · EDA<br/>centinelas, nulos,<br/>outliers, PCA"] --> B["02 · Preprocesado<br/>split 80/20, DebtRatio<br/>recalculado, imputación"]
    B --> C["03 / 04 · Modelos<br/>CV anti-fuga, 5 familias,<br/>umbral por coste"]
    C --> D["Predicciones<br/>cs_produccion1.csv<br/>cs_produccion2.csv"]
    C --> E["05 · Subrogado<br/>reglas y fidelidad"]
    C --> F["06 · Contrafactuales<br/>DiCE"]
    C --> G["07 · SHAP<br/>global y local"]
    C --> H["08 · Otras técnicas<br/>permutación, PDP/ICE,<br/>LIME, subgrupos"]
```

1. **Preprocesado** ([`src/preprocessing.py`](src/preprocessing.py)): pipeline `fit/transform` ajustado solo en train;
   trata los valores centinela de mora (96/98), `age == 0`, recalcula `DebtRatio`, imputa el ingreso por tramo de edad
   y añade flags de nulo y de centinela.
2. **Modelos** ([`src/modeling.py`](src/modeling.py)): logística, XGBoost, dos MLP de Keras y un bandit contextual
   LinUCB, comparados por coste esperado fuera de fold. Gana XGBoost en ambos escenarios.
3. **Umbral** ([`src/cost_utils.py`](src/cost_utils.py)): se busca el umbral que minimiza el coste empírico y se
   contrasta con el analítico `C_FP / (C_FP + C_FN)`.
4. **XAI** ([`src/xai_utils.py`](src/xai_utils.py) y notebooks 05–08): subrogado, contrafactuales, SHAP y técnicas
   adicionales sobre los dos modelos guardados.

**Nota sobre el escenario 2.** El enunciado escribía ambos escenarios como simétricos (FP = FN = 10), pero el profesor
confirmó que era una errata: el escenario 2 es asimétrico, C_FN = 10·C_FP (conceder a un moroso es 10 veces más caro
que denegar a un buen cliente). Así se implementa (decisión D-3.2 en [`docs/DECISIONES.md`](docs/DECISIONES.md)); la
lectura literal daría el mismo umbral que el escenario 1.

## Reproducir

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install --no-deps dice-ml==0.11
pip install -r requirements.txt
jupyter notebook notebooks/99_ENTREGA.ipynb
```

- El repositorio es *plug-and-play*: están versionados los datos de entrada (`data/*.csv`), los intermedios
  (`data/processed/*.parquet`), los modelos (`results/models/*.joblib`), las predicciones, tablas y figuras. Cualquier
  notebook se puede abrir sin ejecutar los anteriores (p. ej. `05_auditoria_subrogado.ipynb` sin haber lanzado 02–04).
- `99_ENTREGA.ipynb` es autocontenido (123 celdas, 13 secciones) e incluye el código real de cada resultado.
- `shap==0.52.0` es necesario: la 0.48 falla al leer el `base_score` de XGBoost 3.2. `dice-ml` declara `pandas<2` pero
  funciona con pandas 2.x; por eso se instala con `--no-deps` (detalles en `requirements.txt`).
- Convención de rutas: `01_EDA.ipynb` se ejecuta desde `notebooks/` (rutas `../data/...`); `02_preprocesado.ipynb`
  desde la raíz (tiene una guarda que hace `os.chdir("..")` si arranca en `notebooks/`):

```bash
cd notebooks && jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 01_EDA.ipynb && cd ..
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 notebooks/02_preprocesado.ipynb
```

## Estructura

```
xai-modelos-financieros/
├── notebooks/
│   ├── 01_EDA.ipynb                  # carga y validación, centinelas, outliers, correlaciones, PCA/t-SNE
│   ├── 02_preprocesado.ipynb         # pipeline de preprocesado y artefactos de data/processed/
│   ├── 03_modelo_coste1.ipynb        # comparación de familias y umbral, escenario simétrico
│   ├── 04_modelo_coste10.ipynb       # ídem, escenario asimétrico
│   ├── 05_auditoria_subrogado.ipynb  # árbol subrogado, reglas y fidelidad
│   ├── 06_contrafactuals.ipynb       # contrafactuales con DiCE y explicación al cliente
│   ├── 07_shap.ipynb                 # SHAP global y local
│   ├── 08_otras_tecnicas.ipynb       # permutación, PDP/ICE, LIME, subgrupos de edad (no exigido)
│   └── 99_ENTREGA.ipynb              # notebook único de entrega, autocontenido
├── src/
│   ├── preprocessing.py              # pipeline fit/transform
│   ├── modeling.py                   # familias de modelos (lineal, boosted, neuronal, bandit) y CV
│   ├── cost_utils.py                 # matrices de coste, coste esperado, umbral óptimo
│   └── xai_utils.py                  # permutación, PDP 1D/2D, LIME, subgrupos, inverse-transform
├── data/
│   ├── cs_construccion.csv           # 105.000 clientes con objetivo
│   ├── cs_produccion.csv             # 45.000 clientes sin objetivo
│   ├── DataDictionary.csv
│   └── processed/                    # train/test/produccion.parquet
├── results/
│   ├── figures/                      # gráficas (prep_*, mod_*, sub_*, shap_*, otras_08_*…)
│   ├── tables/                       # tablas, umbrales_coste.csv, reglas del subrogado (.md)
│   ├── models/                       # preprocessing_pipeline, modelo_coste1, modelo_coste10 (.joblib)
│   └── predicciones/                 # cs_produccion1.csv y cs_produccion2.csv (entregables)
├── report/
│   ├── informe_visual.html / .pdf    # informe visual autocontenido
│   ├── Informe_Tecnico_XAI_Credito.tex
│   └── figuras/                      # figuras del informe técnico
├── docs/
│   ├── taller_XAI.pdf                # enunciado
│   ├── INDEX.md                      # índice de la documentación
│   ├── DECISIONES.md                 # registro de decisiones (tipo ADR)
│   └── teoria/                       # SHAP, contrafactuales, subrogados, coste/umbral, bandits
├── Informe_Tecnico_XAI_Credito.pdf   # informe técnico compilado
├── requirements.txt
└── LICENSE
```

## Créditos y licencia

Óscar Romero Quincoces, Fernando Dapena Tauste y Daniel García López. Enunciado, datos (*Give Me Some Credit*) y
notebook de partida facilitados por el máster MIAX. Licencia MIT.

Proyecto académico: el modelo no está pensado para decisiones de crédito reales.

<details>
<summary>Notas de la entrega</summary>

**Práctica B4-T2 · XAI aplicado a concesión de crédito.** Práctica en grupos; entrega hasta las 23:59 del 20 de julio
por el aula virtual. Entregables: un notebook (`99_ENTREGA.ipynb`) y dos ficheros de predicciones para producción:

| Escenario | Coste falso positivo | Coste falso negativo | Entregable |
|---|---|---|---|
| 1 | 1 | 1 | `results/predicciones/cs_produccion1.csv` |
| 2 | 1 | 10 | `results/predicciones/cs_produccion2.csv` |

Modelos candidatos: a) modelo supervisado, b) Multiarmed Bandit. Auditoría pedida: modelo subrogado con reglas,
contrafactuales para ejemplos de clase real 0 y 1 («si un cliente pide explicaciones sobre por qué se le deniega un
crédito, ¿qué información le damos?»), SHAP global y local, y otras técnicas que el grupo considere oportunas.

El informe acompaña al notebook en tres formatos: `report/informe_visual.html`, `report/informe_visual.pdf` y el
informe técnico en LaTeX `report/Informe_Tecnico_XAI_Credito.tex` (PDF compilado en la raíz).

**Estado final.**

- **Documentación:** teoría completa en `docs/teoria/` (SHAP, contrafactuales, subrogados, coste/umbral, bandits,
  notebook de partida del profesor). Decisiones en `docs/DECISIONES.md`: el bloque de preprocesado D-1.1 a D-1.6
  (imputación, outliers/recálculo de DebtRatio, `age == 0`, split, escalado y duplicados) quedó cerrado tras
  implementar el `02`; el 2026-07-11, con la evidencia del modelado real, se cerraron D-0.1 (modelo supervisado, no
  bandit), D-0.2 (un único modelo con dos umbrales), D-0.3 (XGBoost), D-2.1 (validación cruzada anti-fuga), D-2.2
  (modelo de producción), D-3.1 (método del umbral) y D-3.2 (interpretación asimétrica del escenario 2). No queda
  ninguna decisión de modelo o coste abierta.
- **Notebooks:** los ocho notebooks de trabajo `01`–`08` están completos y ejecutados sin errores. Las decisiones
  internas de 05–08 (D-5.1, D-6.1, D-6.2, D-7.1, D-8.1, D-8.2) están en `docs/DECISIONES.md`.
- **Entrega:** `99_ENTREGA.ipynb` completo y ejecutado de principio a fin sin errores (123 celdas, 13 secciones):
  portada, EDA, preprocesado, ambos modelos, tabla comparativa, las tres auditorías, otras técnicas, decisiones y
  reflexión final. Puede ejecutarse y leerse sin el resto del repositorio. No queda nada pendiente.
- **No versionado:** solo `docs/_fuentes/`, el material bruto privado del profesor (transparencias, notebooks de
  ejemplo y datasets originales); los notebooks no dependen de esa carpeta.

</details>
