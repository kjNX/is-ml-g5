# App web: inferencia de los modelos PAES M1

App web con dos páginas sobre los 13 modelos del notebook (`notebooks/is.ipynb`):

- **Predicciones** (página por defecto, `#prediccion`): un formulario con las variables del estudiante y un panel con
  una pestaña por modelo. El formulario está en un panel lateral que se abre con la pestaña del borde izquierdo o
  arrastrando desde ese borde, y se oculta con "Ocultar", Esc o arrastrando hacia la izquierda. Ofrece 10 estudiantes
  de ejemplo representativos, los 600 de test y la edición libre: al editar, el selector pasa a "Personalizado" y se
  oculta el puntaje real. Cada pestaña muestra la arquitectura del
  modelo y el proceso de inferencia hasta la predicción.
- **Métodos de optimización** (`#optimizacion`): un formulario para elegir optimizador (Grid, TPE o NSGA-II de Optuna)
  y modelo. Muestra el nombre del algoritmo, sus pasos y la búsqueda trial a trial con los resultados reales del capítulo 4.

La app tiene dos partes: un backend Flask (API) y un frontend estático. Se levantan juntas con Docker Compose
(sección 2) o se despliegan por separado (sección 4).

```
webapp/
├── docker-compose.yml  levanta backend + frontend juntos (http://localhost:8080)
├── backend/          API Flask: carga los modelos y calcula la inferencia con su traza
│   ├── app.py        rutas de la API
│   ├── motor.py      una clase por familia de modelos (traza de inferencia y estructura)
│   ├── arboles.py    árboles de sklearn / XGBoost / LightGBM / CatBoost en un formato común
│   ├── columnas.py   traduce las columnas preprocesadas a texto legible
│   ├── optimizacion.py  historial de Optuna: reconstruye el proceso de Grid, TPE y NSGA-II
│   ├── modelos/      lo genera el capítulo 5 de notebooks/is.ipynb (no editar a mano)
│   └── requirements.txt, Dockerfile, Procfile
└── frontend/         HTML + JavaScript + D3 (estático, sin compilación)
    ├── Dockerfile, nginx.conf   imagen nginx del docker compose (sirve la página y reenvía /api al backend)
    ├── index.html
    ├── js/config.js  URL de la API
    ├── js/nucleo.js  páginas, estado, formulario, pestañas y llamadas a la API
    ├── js/optimizacion.js  página de métodos de optimización
    ├── js/visor_arbol.js   visor de árboles reutilizable
    └── js/vistas/    una vista por familia: lineales.js (lineales, GLM, kernel), arboles.js (DT, RF, AdaBoost, boosting), ann.js
```

## 1. Generar los modelos

Ejecuta `notebooks/is.ipynb` completo. El **capítulo 5** entrena los 13 modelos con los mejores hiperparámetros
del capítulo 4 (Optuna) sobre el dataset completo y los guarda en `webapp/backend/modelos/` (o en la carpeta de
la variable de entorno `PAES_APP_DIR`). También guarda `optimizacion.json`, con cada trial de Grid, TPE y NSGA-II
(hiperparámetros, RMSE y R² de la CV, tiempo de entrenamiento y generación), que usa la página de optimización. El capítulo 5 necesita los resultados del capítulo 4, así que no se puede
ejecutar por separado.

## 2. Levantar todo con Docker Compose

Requiere Docker con Compose v2 y los modelos ya generados en `backend/modelos/` (paso 1).

```bash
cd webapp
docker compose up --build -d       # la primera vez tarda unos minutos (instala las librerías del backend)
```

Abre http://localhost:8080. Hay dos servicios:

- `backend`: la API Flask con `gunicorn`. Los modelos se copian dentro de la imagen, así que después de regenerarlos
  hay que volver a correr `docker compose up --build -d`. Su healthcheck consulta `/api/salud`, y el frontend
  arranca cuando la API ya cargó los modelos (unos segundos).
- `frontend`: nginx sirve la página y reenvía `/api/` al backend. El navegador usa un solo origen, así que no hace
  falta configurar CORS ni la URL de la API (dentro de la imagen, `js/config.js` apunta a `/api`).

Otros comandos útiles:

```bash
docker compose logs -f backend     # ver el arranque de la API
docker compose down                # detener y borrar los contenedores
PUERTO_WEB=9000 docker compose up -d   # usar otro puerto en vez de 8080
```

Para llamar a la API desde fuera de nginx (por ejemplo en http://localhost:5000/api), descomenta `ports` en el
servicio `backend` de `docker-compose.yml`.

## 3. Correr en local sin Docker

```bash
cd webapp/backend
pip install -r requirements.txt
python app.py                      # API en http://localhost:5000/api
```

Luego abre `webapp/frontend/index.html` en el navegador. Por defecto apunta a `http://localhost:5000/api`.
Si el navegador bloquea archivos locales, sirve la carpeta con `cd webapp/frontend && python -m http.server 8080`.

## 4. Desplegar

- **Todo junto:** en una VM o servidor con Docker, copia `webapp/` y corre `docker compose up --build -d`. Queda en el
  puerto 8080 (o el de `PUERTO_WEB`).

- **Backend:** cualquier servicio que corra Python o Docker (Render, Railway, Fly.io, una VM...).
  El `Dockerfile` y el `Procfile` usan `gunicorn`. Los modelos pesan unos 30 MB.
  Variables de entorno opcionales: `CORS_ORIGINS` (por ejemplo `https://mi-frontend.netlify.app`; por defecto `*`)
  y `PAES_MODELOS` (carpeta de los modelos).
- **Frontend:** cualquier hosting estático (GitHub Pages, Netlify, Vercel). Cambia la URL en `js/config.js` o abre
  la página con `?api=https://mi-backend/api`.
- Las versiones de scikit-learn, XGBoost, LightGBM y CatBoost del backend deben coincidir con las del notebook.

## API

| Método | Ruta | Qué hace |
|---|---|---|
| GET | `/api/estimadores` | Lista de estimadores: id, nombre, familia, hiperparámetros y métricas en test |
| POST | `/api/inferir` | Inferencia con el estimador elegido y los valores enviados (ver abajo) |
| GET | `/api/estimadores/<id>` | Estructura del modelo para dibujarlo: árbol completo, coeficientes, pesos de la red… |
| GET | `/api/variables` | Variables del formulario, etiquetas legibles, 600 estudiantes de test y 10 ejemplos representativos (`ejemplos`) |
| POST | `/api/corte` | Predicción al variar una sola variable con las demás fijas: `{"estimador", "valores", "variable"}` |
| GET | `/api/optimizacion` | Optimizadores (nombre, clase de Optuna, pasos del algoritmo) y modelos optimizados |
| GET | `/api/optimizacion/<id>?sampler=TPE` | Proceso de la búsqueda trial a trial: espacio, trials, mejor acumulado, grupos buenos/malos y l(x)/g(x) en TPE, generaciones y frentes de Pareto en NSGA-II |
| GET | `/api/salud` | Verificación para el despliegue |

```json
POST /api/inferir
{"estimador": "random_forest",
 "valores": {"PTJE_NEM": 805, "PTJE_RANKING": 840, "RBD": "2102", "DEPENDENCIA": "3", "...": "..."},
 "comparar": true,
 "arbol": 17}
```

Responde `prediccion` y `traza`, que depende de la familia. Si `comparar` es `true`, agrega las `predicciones` de todos
los estimadores. En los ensambles, `arbol` devuelve el árbol pedido con la ruta de la instancia. Las variables que no
se envían se completan con la mediana o la categoría más frecuente, y la respuesta lo indica en `avisos`.

## Qué muestra cada familia

| Familia | Modelos | Arquitectura | Inferencia de la instancia |
|---|---|---|---|
| Lineales | Lineal, Lasso, SGD, LinearSVR | Coeficientes | La recta ŷ = η·σ + μ sobre η = b + Σβᵢxᵢ, con los estudiantes de test y el estudiante como punto; en LinearSVR, el tubo ±ε. Además, corte 1D al variar una variable y aporte por variable |
| GLM | Poisson, Gamma | Coeficientes (enlace log) | La curva ŷ = exp(η) con el estudiante como punto, corte 1D y aporte por variable (multiplicativo) |
| Árbol | Árbol de decisión | Árbol completo en radial y vista general de todas las hojas | Ruta de la raíz a la hoja paso a paso y aporte de cada variable en la ruta |
| Bagging | Random Forest | Número de árboles, profundidad e importancia | Lista con la predicción de cada árbol; al hacer clic en uno se ve ese árbol y el recorrido del estudiante |
| Boosting adaptativo | AdaBoost | Peso de cada árbol | Mediana ponderada de los votos y ruta en el árbol elegido |
| Gradient boosting | XGBoost, LightGBM, CatBoost | Árboles pequeños (simétricos en CatBoost) | Predicción acumulada árbol a árbol, SHAP por variable y ruta en cualquier árbol |
| Red neuronal | ANN (Keras) | Capas, grupos de neuronas (k-means) y regiones del input | Zoom red → grupo → neurona, Integrated Gradients y región del input |

La red se evalúa con NumPy a partir de sus pesos, así que el backend no necesita TensorFlow.

Árbol, Random Forest, AdaBoost, gradient boosting y la red tienen además una sección **Explicabilidad (XAI)** con tres pestañas:
waterfall (de la predicción base a la del estudiante), force plot (flechas que suben o bajan la predicción; hover con valor y aporte)
e importancia global de variables. El método se nombra en la sección: Saabas en el árbol, el bosque y AdaBoost (ruta del árbol
mediana, exacto), SHAP (TreeSHAP) en XGBoost, LightGBM y CatBoost, e Integrated Gradients en la red (aproximado: puede quedar una
pequeña "diferencia no atribuida"; su importancia global es la media de |IG| sobre 150 estudiantes de test). Lineales y GLM no la tienen.

## Página de métodos de optimización

| Optimizador | Qué muestra |
|---|---|
| Grid (`GridSampler`) | El orden en que recorre todas las combinaciones, el RMSE de cada una y el mejor acumulado |
| TPE (`TPESampler`) | La fase aleatoria inicial y, en cada trial guiado, los grupos de trials buenos y malos y l(x), g(x) y l(x)/g(x) por valor de cada hiperparámetro (estimación aproximada del estimador de Parzen de Optuna) |
| NSGA-II (`NSGAIISampler`) | RMSE vs. tiempo de entrenamiento por generación, los frentes no dominados de la generación anterior y el frente de Pareto acumulado |

En los tres casos se ve el espacio de búsqueda completo: las combinaciones evaluadas (coloreadas por RMSE) y, para TPE y
NSGA-II, el RMSE que obtuvo la grilla en las que no visitaron. Un botón reproduce la búsqueda trial a trial.
