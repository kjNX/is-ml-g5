"""API Flask para la app de inferencia de modelos PAES M1.

Endpoints (todos bajo /api):
    GET  /api/estimadores              lista de estimadores disponibles (familia, hiperparámetros, métricas en test)
    POST /api/inferir                  inferencia con el estimador elegido y los valores enviados
         cuerpo: {"estimador": "arbol", "valores": {"PTJE_NEM": 805, "RBD": "2102", ...},
                  "comparar": true,      # opcional: agrega la predicción de todos los estimadores
                  "arbol": 17}           # opcional (ensambles): devuelve el árbol 17 con la ruta de la instancia
    GET  /api/estimadores/<id>         estructura del modelo (árbol completo, coeficientes, pesos de la red...)
    GET  /api/variables                variables del formulario, etiquetas, estudiantes de test y 10 ejemplos representativos
    POST /api/corte                    predicción al variar una variable: {"estimador", "valores", "variable"}
    GET  /api/optimizacion             samplers de Optuna (Grid, TPE, NSGA-II) y modelos optimizados
    GET  /api/optimizacion/<id>?sampler=TPE   proceso de la búsqueda trial a trial para ese modelo y sampler
    GET  /api/salud                    verificación simple para el despliegue

Ejecutar en desarrollo:  python app.py            (http://localhost:5000)
En producción:          gunicorn -w 2 -b 0.0.0.0:5000 app:app
Variables de entorno:   PAES_MODELOS (carpeta de modelos, por defecto ./modelos)
                        CORS_ORIGINS  (orígenes permitidos para el frontend, por defecto "*")
"""
from __future__ import annotations

import math
import os
import time
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, request

from motor import Catalogo
from optimizacion import Optimizacion

CARPETA = Path(os.environ.get("PAES_MODELOS", Path(__file__).resolve().parent / "modelos"))
ORIGENES = [o.strip() for o in os.environ.get("CORS_ORIGINS", "*").split(",")]

app = Flask(__name__)
app.json.ensure_ascii = False
app.json.sort_keys = False

t0 = time.perf_counter()
catalogo = Catalogo(CARPETA)
optimizacion = Optimizacion(CARPETA)
print(f"{len(catalogo.estimadores)} estimadores cargados desde {CARPETA} en {time.perf_counter() - t0:.1f} s")


def limpio(o):
    """numpy -> tipos de JSON (y NaN/inf -> null)."""
    if isinstance(o, dict):
        return {k: limpio(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [limpio(v) for v in o]
    if isinstance(o, np.ndarray):
        return limpio(o.tolist())
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return None if math.isnan(f) or math.isinf(f) else f
    if isinstance(o, np.bool_):
        return bool(o)
    return o


@app.after_request
def cors(resp):
    origen = request.headers.get("Origin")
    if "*" in ORIGENES:
        resp.headers["Access-Control-Allow-Origin"] = "*"
    elif origen in ORIGENES:
        resp.headers["Access-Control-Allow-Origin"] = origen
        resp.headers["Vary"] = "Origin"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
    resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return resp


def error(msg, codigo=400):
    return jsonify({"error": msg}), codigo


@app.get("/api/salud")
def salud():
    return jsonify({"ok": True, "estimadores": len(catalogo.estimadores),
                    "optimizacion": len(optimizacion.modelos)})


@app.get("/api/estimadores")
def estimadores():
    return jsonify({"metodo_hiperparametros": catalogo.info.get("metodo_hiperparametros"),
                    "estimadores": [e.info() for e in catalogo.estimadores.values()]})


@app.get("/api/estimadores/<id_>")
def estructura(id_):
    est = catalogo.estimadores.get(id_)
    if est is None:
        return error(f"estimador desconocido: {id_}", 404)
    return jsonify(limpio({**est.info(), "estructura": est.estructura()}))


@app.get("/api/variables")
def variables():
    return jsonify(limpio({**catalogo.esquema, "ejemplos": catalogo.ejemplos()}))


@app.route("/api/corte", methods=["POST", "OPTIONS"])
def corte():
    """Predicción del estimador al variar una sola variable, con las demás fijas en los valores enviados."""
    if request.method == "OPTIONS":
        return "", 204
    cuerpo = request.get_json(silent=True) or {}
    est = catalogo.estimadores.get(cuerpo.get("estimador"))
    if est is None:
        return error(f"estimador desconocido: {cuerpo.get('estimador')}", 404)
    try:
        return jsonify(limpio(catalogo.corte(est, cuerpo.get("valores") or {}, cuerpo.get("variable"))))
    except ValueError as e:
        return error(str(e))


@app.get("/api/optimizacion")
def optimizacion_indice():
    if not optimizacion.disponible:
        return error("falta modelos/optimizacion.json: ejecuta el capítulo 5 de notebooks/is.ipynb", 404)
    return jsonify(limpio(optimizacion.indice()))


@app.get("/api/optimizacion/<id_>")
def optimizacion_proceso(id_):
    try:
        return jsonify(limpio(optimizacion.proceso(id_, request.args.get("sampler", "Grid"))))
    except KeyError as e:
        return error(str(e.args[0]), 404)


@app.route("/api/inferir", methods=["POST", "OPTIONS"])
def inferir():
    if request.method == "OPTIONS":
        return "", 204
    cuerpo = request.get_json(silent=True) or {}
    est = catalogo.estimadores.get(cuerpo.get("estimador"))
    if est is None:
        return error(f"estimador desconocido: {cuerpo.get('estimador')}. "
                     f"Disponibles: {', '.join(catalogo.estimadores)}", 404)
    try:
        df, valores, avisos = catalogo.dataframe(cuerpo.get("valores") or {})
    except ValueError as e:
        return error(str(e))
    t = time.perf_counter()
    res = {"estimador": est.meta["id"], "prediccion": est.predecir(df), "traza": est.traza(df, valores),
           "avisos": avisos}
    if cuerpo.get("arbol") is not None:
        try:
            res["arbol"] = est.arbol(cuerpo["arbol"], df, valores)
        except (KeyError, IndexError) as e:
            return error(f"árbol no disponible: {e}")
    if cuerpo.get("comparar"):
        res["predicciones"] = {k: e.predecir(df) for k, e in catalogo.estimadores.items()}
    res["ms"] = round((time.perf_counter() - t) * 1000, 1)
    return jsonify(limpio(res))


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
