"""Historial de la optimización de hiperparámetros (capítulo 4 de notebooks/is.ipynb) para la página
"Métodos de optimización".

El notebook guarda en modelos/optimizacion.json, para cada modelo y sampler de Optuna (Grid, TPE, NSGA-II),
cada trial con sus hiperparámetros, RMSE y R² de la CV, y tiempo de entrenamiento. Aquí se reconstruye, trial
a trial, lo que hace cada algoritmo:

- Grid: en qué orden recorre la grilla y cómo baja el mejor RMSE.
- TPE: fase aleatoria inicial; luego separa los trials en "buenos" (el γ mejor) y "malos", estima l(x) y g(x)
  por hiperparámetro y elige el valor que maximiza l(x)/g(x).
- NSGA-II: generaciones de la población, frentes no dominados (RMSE vs. tiempo) y frente de Pareto.
"""
from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

SAMPLERS = {
    "Grid": {
        "nombre": "Búsqueda en grilla",
        "clase": "optuna.samplers.GridSampler",
        "objetivo": "Minimizar el RMSE de la CV",
        "resumen": "Evalúa todas las combinaciones del espacio de búsqueda, en un orden aleatorio. "
                   "Siempre encuentra el óptimo de la grilla, pero su costo crece con el producto del número de valores "
                   "de cada hiperparámetro.",
        "pasos": [
            "Arma la grilla: el producto cartesiano de los valores de cada hiperparámetro.",
            "Baraja el orden de las combinaciones (semilla fija).",
            "En cada trial toma la siguiente combinación sin evaluar y entrena el pipeline con CV.",
            "Registra el RMSE y conserva la mejor combinación vista hasta ahora.",
            "Termina cuando se evaluaron todas las combinaciones.",
        ],
    },
    "TPE": {
        "nombre": "Tree-structured Parzen Estimator",
        "clase": "optuna.samplers.TPESampler",
        "objetivo": "Minimizar el RMSE de la CV",
        "resumen": "Optimización bayesiana. Después de unos trials al azar, separa los trials en buenos y malos y "
                   "propone el valor de cada hiperparámetro que es mucho más frecuente entre los buenos que entre "
                   "los malos. Usa la mitad de los trials de la grilla.",
        "pasos": [
            "Fase aleatoria: los primeros n_startup_trials eligen valores al azar.",
            "Ordena los trials terminados por RMSE y separa el γ mejor (buenos) del resto (malos).",
            "Para cada hiperparámetro estima l(x), la distribución de valores entre los buenos, y g(x), entre los malos.",
            "Muestrea candidatos de l(x) y elige el que maximiza l(x)/g(x) (la mejora esperada).",
            "Evalúa la combinación con CV, la agrega al historial y repite.",
        ],
    },
    "NSGA-II": {
        "nombre": "NSGA-II (algoritmo genético multiobjetivo)",
        "clase": "optuna.samplers.NSGAIISampler",
        "objetivo": "Minimizar a la vez el RMSE y el tiempo de entrenamiento",
        "resumen": "Evoluciona una población de combinaciones. Selecciona padres por frente de no dominancia y "
                   "distancia de crowding, los cruza y los muta. El resultado es un frente de Pareto entre error y "
                   "tiempo; para el modelo final se toma el punto del frente con menor RMSE.",
        "pasos": [
            "Generación 0: una población inicial de combinaciones al azar.",
            "Ordena la población en frentes no dominados: el frente 1 no tiene a nadie mejor en RMSE y tiempo a la vez.",
            "Selecciona padres por torneo: gana el de mejor frente y, si empatan, el de mayor distancia de crowding.",
            "Cruza los padres (cada hiperparámetro se hereda de uno u otro) y muta algunos valores al azar.",
            "Evalúa los hijos con CV y forma la siguiente generación con los mejores de padres e hijos.",
        ],
    },
}


def _domina(a, b):
    return a[0] <= b[0] and a[1] <= b[1] and (a[0] < b[0] or a[1] < b[1])


def frentes(puntos):
    """Ordenamiento no dominado: devuelve el número de frente (1 = Pareto) de cada punto (rmse, tiempo)."""
    n, rango, resto, f = len(puntos), [0] * len(puntos), set(range(len(puntos))), 1
    while resto:
        actual = {i for i in resto if not any(_domina(puntos[j], puntos[i]) for j in resto if j != i)}
        for i in actual:
            rango[i] = f
        resto -= actual
        f += 1
    return rango


def _gamma_tpe(n):
    # gamma por defecto de Optuna: min(ceil(0.1·n), 25)
    return min(int(math.ceil(0.1 * n)), 25)


def _clave(v):
    return json.dumps(v, ensure_ascii=False)


class Optimizacion:
    def __init__(self, carpeta: Path):
        ruta = Path(carpeta) / "optimizacion.json"
        self.disponible = ruta.exists()
        self.datos = json.loads(ruta.read_text(encoding="utf-8")) if self.disponible else {"modelos": []}
        self.modelos = {m["id"]: m for m in self.datos["modelos"]}

    def indice(self):
        return {
            "cv": self.datos.get("cv"), "fraccion_presupuesto": self.datos.get("fraccion_presupuesto"),
            "samplers": [{"id": k, **v} for k, v in SAMPLERS.items()],
            "modelos": [{"id": m["id"], "nombre": m["nombre"],
                         "elegido": next((r["sampler"] for r in m["resumen"] if r["elegido"]), None),
                         "combinaciones": m["resumen"][0]["combinaciones_grilla"] if m["resumen"] else None}
                        for m in self.datos["modelos"]],
        }

    def proceso(self, modelo: str, sampler: str):
        m = self.modelos.get(modelo)
        if m is None:
            raise KeyError(f"modelo desconocido: {modelo}")
        if sampler not in SAMPLERS or sampler not in m["samplers"]:
            raise KeyError(f"sampler desconocido: {sampler}")
        espacio = m["espacio"]
        nombres = list(espacio)
        combos = [dict(zip(nombres, vals)) for vals in itertools.product(*espacio.values())]
        indice_combo = {_clave([c[k] for k in nombres]): i for i, c in enumerate(combos)}
        st = m["samplers"][sampler]
        trials = [dict(t) for t in st["trials"]]
        n_ini = st.get("n_inicial")

        mejor, mejor_n = math.inf, None
        for t in trials:
            t["combo"] = indice_combo.get(_clave([t["params"].get(k) for k in nombres]))
            if t["rmse"] < mejor:
                mejor, mejor_n = t["rmse"], t["n"]
            t["mejor_rmse"], t["mejor_n"] = mejor, mejor_n

        # RMSE de cada combinación según la grilla completa (sirve de referencia para TPE y NSGA-II)
        for t in m["samplers"].get("Grid", {}).get("trials", []):
            i = indice_combo.get(_clave([t["params"].get(k) for k in nombres]))
            if i is not None:
                combos[i] = {**combos[i], "_rmse_grilla": t["rmse"], "_fit_grilla": t["fit_s"]}

        if sampler == "TPE":
            self._tpe(trials, espacio, n_ini)
        elif sampler == "NSGA-II":
            self._nsga(trials, n_ini)

        return {
            "modelo": {"id": m["id"], "nombre": m["nombre"]},
            "sampler": {"id": sampler, **SAMPLERS[sampler], "n_inicial": n_ini},
            "espacio": espacio, "combinaciones": combos,
            "resumen": next((r for r in m["resumen"] if r["sampler"] == sampler), None),
            "comparacion": m["resumen"], "trials": trials, "cv": self.datos.get("cv"),
        }

    @staticmethod
    def _tpe(trials, espacio, n_ini):
        """Reconstruye, para cada trial guiado por TPE, la separación buenos/malos y l(x), g(x) por valor.

        Aproximación del estimador de Parzen categórico de Optuna: cada observación suma 1 a su valor y un
        prior uniforme (peso 1) reparte masa entre todos los valores; luego se normaliza.
        """
        for i, t in enumerate(trials):
            if n_ini is not None and i < n_ini:
                t["tpe"] = {"fase": "aleatoria"}
                continue
            previos = trials[:i]
            n_buenos = _gamma_tpe(len(previos))
            orden = sorted(previos, key=lambda p: p["rmse"])
            buenos, malos = orden[:n_buenos], orden[n_buenos:]
            dist = {}
            for k, valores in espacio.items():
                K = len(valores)

                def parzen(grupo):
                    cuenta = [sum(1 for p in grupo if p["params"].get(k) == v) for v in valores]
                    total = len(grupo) + 1.0
                    return [(c + 1.0 / K) / total for c in cuenta]

                l, g = parzen(buenos), parzen(malos)
                dist[k] = [{"valor": v, "l": l[j], "g": g[j], "razon": l[j] / g[j] if g[j] else None,
                            "elegido": t["params"].get(k) == v} for j, v in enumerate(valores)]
            t["tpe"] = {"fase": "tpe", "n_buenos": len(buenos), "buenos": [p["n"] for p in buenos],
                        "malos": [p["n"] for p in malos], "dist": dist}

    @staticmethod
    def _nsga(trials, pob):
        """Generación de cada trial, frentes no dominados de lo evaluado hasta su generación y Pareto acumulado."""
        for i, t in enumerate(trials):
            if t.get("generacion") is None:
                t["generacion"] = i // pob if pob else 0
        for i, t in enumerate(trials):
            hasta = trials[:i + 1]
            rangos = frentes([(p["rmse"], p["fit_s"]) for p in hasta])
            t["pareto_hasta"] = [p["n"] for p, r in zip(hasta, rangos) if r == 1]
        gens = sorted({t["generacion"] for t in trials})
        for g in gens:
            pobl = [t for t in trials if t["generacion"] == g]
            rangos = frentes([(p["rmse"], p["fit_s"]) for p in pobl])
            for p, r in zip(pobl, rangos):
                p["frente_gen"] = r
