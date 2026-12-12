# Pronóstico de la demanda eléctrica del Perú con redes neuronales

Proyecto Final — Ciencia de Datos I

[![Abrir Notebook 1 en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mateogervasi1/pronostico-demanda-sein/blob/main/01_EDA_y_preparacion.ipynb) Notebook 1 · [![Abrir Notebook 2 en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mateogervasi1/pronostico-demanda-sein/blob/main/02_modelos_y_evaluacion.ipynb) Notebook 2

**Aplicación en línea:** _(pegar aquí el enlace de Streamlit Cloud cuando esté publicada)_

**Integrantes:** _(completar)_

---

## 1. Problema

El **COES** (Comité de Operación Económica del Sistema Interconectado Nacional) programa cada día cuánta electricidad deben producir las centrales del país. Para eso necesita anticipar cuánta electricidad se va a consumir: si el pronóstico se queda corto, puede faltar energía; si se pasa, se encienden centrales de más y la electricidad sale más cara.

En este proyecto pronosticamos la **demanda eléctrica promedio diaria del Sistema Eléctrico Interconectado Nacional (SEIN), en megavatios (MW)**, para el **día siguiente** y para los **próximos 7 días**.

**Usuarios del pronóstico:** el COES, las empresas generadoras y distribuidoras, y el Ministerio de Energía y Minas.

## 2. Datos

| Variable | Fuente |
|---|---|
| Demanda del SEIN (MW) | COES — Portal de información, sección Demanda: https://www.coes.org.pe/Portal/portalinformacion/demanda |
| Temperatura, humedad y radiación solar de Lima | Open-Meteo — Historical Weather API: https://open-meteo.com/en/docs/historical-weather-api |
| Feriados nacionales | Calendario oficial del Perú, con la librería `holidays` de Python |

- **Periodo:** del 1 de enero de 2022 al 30 de noviembre de 2026 (1,795 días, sin faltantes).
- **Frecuencia:** diaria.
- **Fecha de descarga:** _(completar)_
- **Coordenadas usadas en Open-Meteo:** _(completar)_
- Los datos de Open-Meteo son de **reanálisis**: estimaciones de un modelo climático a partir de observaciones, no mediciones directas de una estación.
- La columna `es_feriado` del archivo original venía en 0 todos los días; en el Notebook 1 se corrige con el calendario oficial.

## 3. Estructura del repositorio

```
pronostico-demanda-sein/
├── data/
│   ├── demanda_sein_2022_2026.csv    # Datos originales (COES + Open-Meteo)
│   └── sein_preparado.csv            # Datos con feriados corregidos (lo genera el Notebook 1)
├── modelos/                          # Lo genera el Notebook 2
│   ├── {MLP,RNN,LSTM,GRU}_{univariado,multivariado}_h{1,7}.keras   # 16 modelos
│   ├── escaladores.joblib            # scaler_X y scaler_y
│   └── configuracion.json            # Ventana, horizontes y modelos elegidos
├── resultados/                       # Métricas y predicciones (lo genera el Notebook 2)
├── 01_EDA_y_preparacion.ipynb        # Exploración y preparación de los datos
├── 02_modelos_y_evaluacion.ipynb     # Entrenamiento, comparación y evaluación
├── app.py                            # Aplicación Streamlit
├── requirements.txt
└── README.md
```

## 4. Cómo ejecutar el proyecto

### En Google Colab (notebooks)
Ejecutar **en este orden**:

1. **`01_EDA_y_preparacion.ipynb`** (1–2 min). Lee los datos desde GitHub, corrige los feriados, hace el análisis exploratorio y genera `data/sein_preparado.csv`.
2. **`02_modelos_y_evaluacion.ipynb`** (unos 10 min). Entrena y compara los 8 modelos, evalúa a 1 y 7 días y guarda los modelos en `modelos/`.

Los notebooks leen los datos directamente desde este repositorio:
```
https://raw.githubusercontent.com/mateogervasi1/pronostico-demanda-sein/main/data/demanda_sein_2022_2026.csv
https://raw.githubusercontent.com/mateogervasi1/pronostico-demanda-sein/main/data/sein_preparado.csv
```

### Aplicación Streamlit

La app tiene cinco secciones:

| Sección | Qué permite hacer |
|---|---|
| 📈 **Pronóstico** | Elegir modelo, enfoque y horizonte (1 o 7 días) y obtener el pronóstico con fechas, MW y el rango de error típico. Con una fecha de corte pasada, compara el pronóstico con lo que ocurrió. En el enfoque multivariado se puede simular que el día siguiente sea feriado. Descarga en CSV. |
| 🗂️ **Histórico** | Serie completa con medias móviles, feriados y partición; patrones semanal y anual; relación con el clima de Lima. |
| 🏆 **Comparación de modelos** | Métricas de los 8 modelos y las 2 referencias en prueba, error por horizonte y aporte del enfoque multivariado. |
| 🔍 **Evaluación del modelo** | Real vs. pronosticado en todo el periodo de prueba, error en el tiempo, error por tipo de día y los 10 peores días. |
| 📘 **Metodología** | Datos, partición, modelos, métricas y limitaciones. |

**Supuesto sobre los predictores futuros:** los modelos solo usan los 14 días anteriores (demanda y clima ya observados) y el calendario del día siguiente, que se conoce de antemano. No se necesita conocer el clima futuro.

**Ejecutarla en la computadora** (Python 3.11 a 3.13):
```bash
git clone https://github.com/mateogervasi1/pronostico-demanda-sein.git
cd pronostico-demanda-sein
pip install -r requirements.txt
streamlit run app.py
```

**Publicarla en Streamlit Community Cloud:** en https://share.streamlit.io elegir "Create app", seleccionar el repositorio `mateogervasi1/pronostico-demanda-sein`, la rama `main` y el archivo `app.py`. En "Advanced settings" elegir Python 3.12. La app necesita que en el repositorio estén `app.py`, `requirements.txt` y las carpetas `data/`, `modelos/` y `resultados/`.

## 5. Metodología

- **Partición cronológica 70/15/15**, sin mezclar fechas:

  | Conjunto | Periodo | Días |
  |---|---|---|
  | Entrenamiento | 2022-01-01 a 2025-06-09 | 1,256 |
  | Validación | 2025-06-10 a 2026-03-05 | 269 |
  | Prueba | 2026-03-06 a 2026-11-30 | 270 |

- **Escalamiento** con `MinMaxScaler` ajustado **solo con entrenamiento**.
- **Ventanas deslizantes** de **14 días**. Cada muestra se asigna según su fecha objetivo, sin que los objetivos crucen de un conjunto a otro.
- **Enfoques:**
  - *Univariado:* solo la historia de la demanda.
  - *Multivariado (7 variables):* demanda, temperatura, humedad y radiación de días anteriores; feriados dentro de la ventana; y si el día a pronosticar es feriado o domingo. El calendario se conoce de antemano, así que no hay fuga de información.
- **Modelos:** MLP, SimpleRNN, LSTM y GRU, en los dos enfoques (8 modelos). Se probaron **2 configuraciones por arquitectura** (32 unidades sin dropout, y 64 unidades con dropout de 0.2) y se eligió la mejor con validación.
- **Entrenamiento:** Adam (tasa de aprendizaje 0.001), lotes de 32, hasta 150 épocas, early stopping con paciencia de 15 y semilla fija (42).
- **Referencias simples:** persistencia ("mañana igual que hoy") e ingenuo estacional ("igual que el mismo día de la semana pasada").
- **Horizontes:** 1 día y 7 días (estrategia directa: la red entrega los 7 valores de una vez).
- **Métricas:** MAE, RMSE, MAPE y R², en MW.

## 6. Resultados principales

**Pronóstico a 1 día (conjunto de prueba):**

| Modelo | MAE (MW) | RMSE (MW) | MAPE (%) | R² |
|---|---|---|---|---|
| **GRU multivariada (elegida con validación)** | **82** | **104** | **1.10** | **0.87** |
| RNN multivariada | 81 | 103 | 1.08 | 0.87 |
| MLP univariada (mejor univariada) | 95 | 133 | 1.28 | 0.78 |
| Ingenuo estacional (referencia) | 147 | 206 | 1.98 | 0.48 |
| Persistencia (referencia) | 219 | 297 | 2.99 | −0.07 |

- Las 8 redes le ganan a las dos referencias. El modelo elegido reduce el error a la **mitad** frente al ingenuo estacional.
- El **enfoque multivariado** reduce el error de las redes recurrentes entre **19 % y 33 %**, sobre todo en los feriados y en los días posteriores.
- **A 7 días** el error crece. Las redes superan con claridad a las referencias en los primeros 2 o 3 días; desde el cuarto día, "el mismo día de la semana pasada" es igual de bueno.

> Las cifras corresponden a nuestra ejecución y pueden variar ligeramente según el hardware y la versión de TensorFlow.

## 7. Limitaciones

- El modelo trata todos los feriados por igual: no distingue un feriado fuerte (Navidad) de uno que casi no afecta la demanda (Día de la Fuerza Aérea).
- La demanda crece cada año: el 37 % de los días de prueba supera el máximo visto en entrenamiento, y los modelos tienden a quedarse cortos en esos días.
- El clima corresponde solo a Lima, aunque el SEIN abarca todo el país.
- Se usó una sola partición y una búsqueda pequeña de hiperparámetros.
- Los pronósticos no incluyen intervalos de confianza.

## 8. Requisitos

Python 3.10 o superior. Librerías principales: `pandas`, `numpy`, `matplotlib`, `scikit-learn`, `statsmodels`, `tensorflow`, `holidays`, `joblib` y `streamlit`. Las versiones están en `requirements.txt`.

## 9. Uso de inteligencia artificial

_(Completar según lo que pide el profesor. Por ejemplo: "Usamos Claude (Anthropic) como apoyo para estructurar el código de los notebooks, redactar interpretaciones y revisar el trabajo frente a la rúbrica. Todo el contenido fue revisado, ejecutado y validado por el grupo.")_
