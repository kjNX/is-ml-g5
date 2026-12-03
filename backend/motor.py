"""Carga los modelos exportados por el capítulo 5 de notebooks/is.ipynb y calcula la traza de inferencia de cada uno.

Cada estimador expone:
    predecir(df)                -> predicción en puntos (el pipeline completo)
    estructura()                -> datos fijos para dibujar la arquitectura (se piden una vez)
    traza(df, valores)          -> cómo se llegó a la predicción para esta instancia
    arbol(k, df, valores)       -> (ensambles) el árbol k con la ruta de la instancia
"""
from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import arboles as A
from columnas import Columnas


def _r(x, n=4):
    return float(round(float(x), n))


# =====================================================================================
class Base:
    familia = "?"

    def __init__(self, meta: dict, pipe, esquema: dict):
        self.meta = meta
        self.pipe = pipe
        # pasos "transformer"/"regressor" (is.ipynb) o "pre"/"model" (notebook anterior)
        pasos = pipe.named_steps
        self.pre = pasos["transformer"] if "transformer" in pasos else pasos["pre"]
        self.modelo = pasos["regressor"] if "regressor" in pasos else pasos["model"]
        self.cols = Columnas(self.pre, esquema)
        # "instancia promedio": media del vector preprocesado sobre los estudiantes de ejemplo
        self.x_media = self.pre.transform(_df_ejemplos(esquema)).mean(0)

    def transformar(self, df) -> np.ndarray:
        return np.asarray(self.pre.transform(df), dtype=np.float64)[0]

    def predecir(self, df) -> float:
        return float(self.pipe.predict(df)[0])

    def predecir_lote(self, df) -> list[float]:
        """Predicción de varias filas (corte 1D). Las clases sin pipeline vectorizado predicen fila a fila."""
        if getattr(self, "pipe", None) is not None and type(self).predecir is Base.predecir:
            return [float(v) for v in self.pipe.predict(df)]
        return [self.predecir(df.iloc[[i]]) for i in range(len(df))]

    def info(self) -> dict:
        return {k: self.meta[k] for k in ("id", "nombre", "familia", "params", "metricas_test", "n_train")}

    def estructura(self) -> dict:
        return {}

    def traza(self, df, valores) -> dict:
        return {}

    def arbol(self, k, df, valores):
        raise KeyError("este estimador no tiene árboles")

    # utilidad común: árbol en formato común + ruta + texto de cada paso
    def _arbol_con_ruta(self, nodos, x, valores, unidades):
        ruta = A.recorrer(nodos, x)
        pasos = [{"nodo": i, "valor": self.cols.valor_en_columna(nodos[i]["f"], valores)}
                 for i in ruta if "f" in nodos[i]]
        return {"nodos": nodos, "ruta": ruta, "pasos": pasos, "unidades": unidades, **A.resumen(nodos)}


def _df_ejemplos(esquema):
    feats = [v["id"] for v in esquema["variables"]]
    df = pd.DataFrame(esquema["instancias"])[feats]
    for v in esquema["variables"]:
        df[v["id"]] = df[v["id"]].astype(object) if v["tipo"] == "cat" else df[v["id"]].astype(float)
    return df


def _escala_y(modelo):
    """TransformedTargetRegressor: (media, escala) del objetivo; si no, (0, 1)."""
    if modelo.__class__.__name__ == "TransformedTargetRegressor":
        t = modelo.transformer_
        return modelo.regressor_, float(t.mean_[0]), float(t.scale_[0])
    return modelo, 0.0, 1.0


# =====================================================================================
class Lineal(Base):
    """Lasso, SGD, LinearSVR (enlace identidad) y Poisson, Gamma (GLM con enlace log)."""

    def __init__(self, *a):
        super().__init__(*a)
        self.reg, self.y_m, self.y_s = _escala_y(self.modelo)
        self.coef = np.ravel(self.reg.coef_).astype(float)
        self.b = float(np.ravel([self.reg.intercept_])[0])
        self.log = self.familia == "glm"
        esquema = a[2]
        self._df_ej = _df_ejemplos(esquema)
        self._y_ej = [ins.get("_y") for ins in esquema["instancias"]]

    def _g(self, eta):
        return math.exp(eta) if self.log else eta * self.y_s + self.y_m

    def estructura(self):
        cols = self.cols.columnas
        imp = self.cols.por_variable(np.abs(self.coef) * self.y_s)
        return {
            "enlace": "log" if self.log else "identidad",
            "y_media": self.y_m, "y_escala": self.y_s, "intercepto": self.b,
            "coeficientes": [{"col": i, "var": c["var"], "etq": c["etq"], "coef": _r(self.coef[i] * (1 if self.log else self.y_s), 5)}
                             for i, c in enumerate(cols)],
            "n_nulos": int((self.coef == 0).sum()),
            "importancia": [{"var": f["var"], "etq": f["etq"], "valor": _r(f["aporte"], 4)} for f in imp],
            "pred_media": self._g(self.b + self.coef @ self.x_media),
            "curva": self._curva(),
        }

    def _curva(self):
        """Función del modelo vista sobre la combinación lineal η = b + β·x: los estudiantes de ejemplo (η, puntaje
        real) y, en LinearSVR, el ancho del tubo ε en puntos."""
        X = np.asarray(self.pre.transform(self._df_ej), dtype=np.float64)
        eta = self.b + X @ self.coef
        eps = getattr(self.reg, "epsilon", None)
        es_svr = self.reg.__class__.__name__ == "LinearSVR"
        return {
            "eta": [_r(v, 5) for v in eta], "y": [float(v) for v in self._y_ej],
            "y_media": self.y_m, "y_escala": self.y_s,
            "epsilon_puntos": _r(eps * self.y_s, 3) if es_svr and eps is not None else None,
        }

    def traza(self, df, valores):
        x = self.transformar(df)
        eta_base = self.b + self.coef @ self.x_media
        delta = self.coef * (x - self.x_media)           # aporte de cada columna (en η)
        eta = eta_base + delta.sum()
        por_var = self.cols.por_variable(delta, valores)
        if self.log:
            # multiplicativo: cada variable multiplica la predicción por exp(aporte)
            v = math.exp(eta_base)
            for f in por_var:
                f["factor"] = math.exp(f["aporte"])
                nuevo = v * f["factor"]
                f["puntos"] = nuevo - v
                v = nuevo
        else:
            for f in por_var:
                f["puntos"] = f["aporte"] * self.y_s
        top = sorted(range(len(x)), key=lambda i: -abs(delta[i]))[:12]
        return {
            "enlace": "log" if self.log else "identidad",
            "base": self._g(eta_base), "eta_base": eta_base, "eta": eta, "prediccion": self._g(eta),
            "variables": por_var,
            "columnas": [{"etq": self.cols.columnas[i]["etq"], "coef": self.coef[i], "x": x[i],
                          "x_media": self.x_media[i], "aporte": delta[i]} for i in top],
        }


class GLM(Lineal):
    familia = "glm"


class LinealId(Lineal):
    familia = "lineal"


# =====================================================================================
class Kernel(Base):
    """SVR con kernel RBF y Nystroem + LinearSVR. Ambos predicen f(x) = Σ αᵢ·k(x, zᵢ) + b."""
    familia = "kernel"

    def __init__(self, *a):
        super().__init__(*a)
        reg, self.y_m, self.y_s = _escala_y(self.modelo)
        if reg.__class__.__name__ == "SVR":
            self.tipo = "svr"
            self.Z = np.asarray(reg.support_vectors_, dtype=float)
            self.alfa = np.ravel(reg.dual_coef_).astype(float)
            self.b = float(np.ravel(reg.intercept_)[0])
            self.gamma = float(reg._gamma)
            self.C = float(reg.C)
        else:  # Pipeline(nys, svr)
            self.tipo = "nystroem"
            nys, svr = reg.named_steps["nys"], reg.named_steps["svr"]
            self.Z = np.asarray(nys.components_, dtype=float)
            # φ(x) = k(x, Z) · Nᵀ  =>  w·φ(x) = k(x, Z) · (Nᵀ w)
            self.alfa = nys.normalization_.T @ np.ravel(svr.coef_)
            self.b = float(np.ravel([svr.intercept_])[0])
            self.gamma = float(nys.gamma)
            self.C = float(svr.C)
        # proyección 2D (PCA) de los vectores de soporte / puntos de referencia para el dibujo
        rng = np.random.default_rng(0)
        self.idx_muestra = np.sort(rng.choice(len(self.Z), size=min(1500, len(self.Z)), replace=False))
        Zc = self.Z - self.Z.mean(0)
        _, s, vt = np.linalg.svd(Zc[rng.choice(len(Zc), size=min(5000, len(Zc)), replace=False)], full_matrices=False)
        self.pca = vt[:2]
        self.pca_var = (s[:2] ** 2 / (s ** 2).sum()).tolist()
        self.z_media = self.Z.mean(0)

    def _k(self, x):
        return np.exp(-self.gamma * ((self.Z - x) ** 2).sum(1))

    def _perfil(self, z):
        """Las variables más informativas del punto z, en unidades originales."""
        out = []
        for v in ("PTJE_NEM", "PTJE_RANKING", "RBD"):
            info = self.cols.variables.get(v)
            if info is None:
                continue
            val = z[info["col"]] * info["escala"] + info["media"]
            out.append(f"{self.cols.nombre_var(v)} {val:.0f}" if v != "RBD" else f"colegio con media {val:.0f}")
        for v in ("DEPENDENCIA",):
            info = self.cols.variables.get(v)
            if info and info["tipo"] == "onehot":
                for cat, col in info["mapa"].items():
                    if col is not None and z[col] > 0.5:
                        out.append(self.cols.etiqueta_valor(v, cat))
                        break
        return " · ".join(out)

    def estructura(self):
        P = (self.Z[self.idx_muestra] - self.z_media) @ self.pca.T
        return {
            "tipo": self.tipo, "n_puntos": int(len(self.Z)), "gamma": self.gamma, "C": self.C,
            "b": self.b * self.y_s + self.y_m, "y_escala": self.y_s,
            "pca_varianza": self.pca_var,
            "puntos": [[_r(p[0], 3), _r(p[1], 3), _r(a * self.y_s, 3)] for p, a in zip(P, self.alfa[self.idx_muestra])],
            "alfa_hist": np.histogram(self.alfa * self.y_s, bins=30)[0].tolist(),
            "alfa_rango": [float((self.alfa * self.y_s).min()), float((self.alfa * self.y_s).max())],
        }

    def traza(self, df, valores):
        x = self.transformar(df)
        k = self._k(x)
        aporte = self.alfa * k * self.y_s
        orden = np.argsort(-np.abs(aporte))
        top = [{"idx": int(i), "k": _r(k[i], 4), "alfa": _r(self.alfa[i] * self.y_s, 3), "aporte": _r(aporte[i], 3),
                "perfil": self._perfil(self.Z[i])} for i in orden[:12]]
        return {
            "b": self.b * self.y_s + self.y_m, "suma_pos": float(aporte[aporte > 0].sum()),
            "suma_neg": float(aporte[aporte < 0].sum()), "prediccion": float(self.b * self.y_s + self.y_m + aporte.sum()),
            "top": top, "n_relevantes": int((k > 0.01).sum()),
            "k_hist": np.histogram(k, bins=20, range=(0, 1))[0].tolist(),
            "instancia_xy": ((x - self.z_media) @ self.pca.T).round(3).tolist(),
            "aportes_muestra": aporte[self.idx_muestra].round(3).tolist(),
            "perfil_instancia": self._perfil(x),
        }


# =====================================================================================
def _saabas(tree, x):
    """Aporte de cada columna en un árbol: cambio del valor del nodo al bajar por la ruta."""
    t = tree.tree_
    ruta = tree.decision_path(x.reshape(1, -1)).indices
    v = t.value[ruta, 0, 0]
    contrib = np.zeros(len(x))
    np.add.at(contrib, t.feature[ruta[:-1]], np.diff(v))
    return v[0], contrib


class ArbolSimple(Base):
    familia = "arbol"

    def __init__(self, *a):
        super().__init__(*a)
        self.nodos = A.describir(A.desde_sklearn(self.modelo), self.cols)

    def estructura(self):
        imp = self.cols.por_variable(self.modelo.feature_importances_)
        return {"arbol": {"nodos": self.nodos, **A.resumen(self.nodos)},
                "importancia": [{"var": f["var"], "etq": f["etq"], "valor": _r(f["aporte"], 4)} for f in imp]}

    def traza(self, df, valores):
        x = self.transformar(df)
        r = self._arbol_con_ruta(self.nodos, x, valores, "puntaje")
        base, contrib = _saabas(self.modelo, x)
        return {"ruta": r["ruta"], "pasos": r["pasos"], "base": float(base),
                "variables": self.cols.por_variable(contrib, valores)}


class Bosque(Base):
    """Random Forest: promedio de árboles independientes."""
    familia = "bosque"

    def estructura(self):
        ests = self.modelo.estimators_
        imp = self.cols.por_variable(self.modelo.feature_importances_)
        return {"n_arboles": len(ests),
                "profundidad_media": _r(np.mean([e.get_depth() for e in ests]), 1),
                "hojas_media": _r(np.mean([e.get_n_leaves() for e in ests]), 0),
                "importancia": [{"var": f["var"], "etq": f["etq"], "valor": _r(f["aporte"], 4)} for f in imp]}

    def traza(self, df, valores):
        x = self.transformar(df)
        preds, base, contrib = [], 0.0, np.zeros(len(x))
        for e in self.modelo.estimators_:
            b, c = _saabas(e, x)
            preds.append(b + c.sum())
            base += b
            contrib += c
        n = len(preds)
        return {"preds": [_r(p, 2) for p in preds], "prediccion": float(np.mean(preds)), "base": base / n,
                "variables": self.cols.por_variable(contrib / n, valores)}

    @lru_cache(maxsize=32)
    def _nodos(self, k):
        return A.describir(A.desde_sklearn(self.modelo.estimators_[k]), self.cols)

    def arbol(self, k, df, valores):
        return self._arbol_con_ruta(self._nodos(int(k)), self.transformar(df), valores, "puntaje")


class AdaBoost(Bosque):
    """AdaBoost.R2: la predicción es la mediana ponderada de las predicciones de sus árboles."""
    familia = "adaboost"

    def estructura(self):
        e = super().estructura()
        e["pesos"] = [_r(w, 4) for w in self.modelo.estimator_weights_[: len(self.modelo.estimators_)]]
        e["learning_rate"] = float(self.modelo.learning_rate)
        return e

    def traza(self, df, valores):
        x = self.transformar(df).reshape(1, -1)
        ests = self.modelo.estimators_
        preds = np.array([e.predict(x)[0] for e in ests])
        pesos = self.modelo.estimator_weights_[: len(ests)]
        orden = np.argsort(preds)
        cdf = np.cumsum(pesos[orden])
        pos = int(np.argmax(cdf >= 0.5 * cdf[-1]))
        elegido = int(orden[pos])
        # AdaBoost.R2 devuelve la predicción de un solo árbol (el de la mediana ponderada), así que la
        # descomposición de Saabas de ese árbol explica exactamente la predicción
        base, contrib = _saabas(ests[elegido], x.ravel())
        return {"preds": [_r(p, 2) for p in preds], "pesos": [_r(w, 4) for w in pesos],
                "orden": orden.tolist(), "elegido": elegido, "prediccion": float(preds[elegido]),
                "media_ponderada": float(np.average(preds, weights=pesos)),
                "base": float(base), "variables": self.cols.por_variable(contrib, valores)}


# =====================================================================================
class Boosting(Base):
    """XGBoost, LightGBM y CatBoost: suma de muchos árboles pequeños."""
    familia = "boosting"

    def __init__(self, *a):
        super().__init__(*a)
        clase = self.modelo.__class__.__name__
        self.motor = {"XGBRegressor": "xgboost", "LGBMRegressor": "lightgbm"}.get(clase, "catboost")
        if self.motor == "xgboost":
            self.arboles = A.xgboost_todos(self.modelo.get_booster())
        elif self.motor == "lightgbm":
            self.arboles = A.lightgbm_todos(self.modelo.booster_)
        else:
            self.arboles, _ = A.catboost_todos(self.modelo)
        # base = predicción - suma de hojas (incluye base_score / sesgo / promedio inicial)
        x = self.x_media.astype(np.float32).astype(np.float64) if self.motor == "xgboost" else self.x_media
        self.base = float(self.modelo.predict(x.reshape(1, -1))[0] - sum(self._hojas(x)))
        self._descritos = {}

    def transformar(self, df):
        x = super().transformar(df)
        # XGBoost compara en float32: se redondea igual para que la ruta coincida con la del modelo
        return x.astype(np.float32).astype(np.float64) if self.motor == "xgboost" else x

    def _hojas(self, x):
        out = []
        for nodos in self.arboles:
            out.append(nodos[A.recorrer(nodos, x)[-1]]["v"])
        return out

    def _shap(self, x):
        X = x.reshape(1, -1)
        if self.motor == "xgboost":
            import xgboost as xgb
            s = self.modelo.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)[0]
        elif self.motor == "lightgbm":
            s = self.modelo.predict(X, pred_contrib=True)[0]
        else:
            from catboost import Pool
            s = self.modelo.get_feature_importance(Pool(X), type="ShapValues")[0]
        return s[:-1], float(s[-1])

    def estructura(self):
        imp = self.cols.por_variable(np.asarray(self.modelo.feature_importances_, dtype=float) /
                                     max(np.sum(self.modelo.feature_importances_), 1e-12))
        res = [A.resumen(n) for n in self.arboles]
        return {"motor": self.motor, "n_arboles": len(self.arboles), "base": self.base,
                "profundidad_max": max(r["profundidad"] for r in res),
                "hojas_media": _r(np.mean([r["hojas"] for r in res]), 1),
                "importancia": [{"var": f["var"], "etq": f["etq"], "valor": _r(f["aporte"], 4)} for f in imp]}

    def traza(self, df, valores):
        x = self.transformar(df)
        hojas = self._hojas(x)
        shap, shap_base = self._shap(x)
        return {"base": self.base, "hojas": [_r(h, 3) for h in hojas], "prediccion": self.base + float(np.sum(hojas)),
                "shap_base": shap_base, "variables": self.cols.por_variable(shap, valores)}

    def arbol(self, k, df, valores):
        k = int(k)
        if k not in self._descritos:
            self._descritos[k] = A.describir(self.arboles[k], self.cols)
        return self._arbol_con_ruta(self._descritos[k], self.transformar(df), valores, "aporte")


class CatBoostNativo(Boosting):
    """CatBoost con categóricas nativas (sin ColumnTransformer): recibe las variables originales.
    Sus cortes pueden ser numéricos, one-hot o sobre estadísticas CTR de una o varias categóricas, así que la
    ruta de cada árbol se toma de calc_leaf_indexes y el texto de cada corte de _get_tree_splits."""

    def __init__(self, meta: dict, modelo, esquema: dict):
        from catboost import Pool
        self.meta, self.pipe, self.pre, self.modelo = meta, None, None, modelo
        self.motor = "catboost"
        self.feats = list(modelo.feature_names_)
        self.cat_idx = list(modelo.get_cat_feature_indices())
        self.cols = Columnas.crudas(self.feats, esquema)
        self._Pool = Pool
        ej = _df_ejemplos(esquema)[self.feats]
        self.pool_ej = self._pool(ej)
        js = A.catboost_json(modelo)
        self.n_arboles = len(js["oblivious_trees"])
        self.hojas_valor = [np.asarray(t["leaf_values"], dtype=float) for t in js["oblivious_trees"]]
        self.hojas_peso = [np.asarray(t.get("leaf_weights", [1.0] * len(t["leaf_values"])), dtype=float)
                           for t in js["oblivious_trees"]]
        sb = js.get("scale_and_bias", [1.0, [0.0]])
        self.escala = float(sb[0])
        self.base = float(sb[1][0] if isinstance(sb[1], list) else sb[1])
        self.arboles = [self._nodos_arbol(k) for k in range(self.n_arboles)]
        self._descritos = {}

    def _pool(self, df):
        df = df[self.feats].copy()
        for i in self.cat_idx:
            df[self.feats[i]] = df[self.feats[i]].astype(str)
        return self._Pool(df, cat_features=self.cat_idx)

    def _corte(self, texto):
        """Texto de _get_tree_splits -> (columna, condición "si" = rama izquierda, "no" = rama derecha)."""
        if texto.startswith("{"):
            vars_ = [v.strip() for v in texto[1:texto.index("}")].split(",")]
            borde = float(texto.rsplit("border=", 1)[1])
            n = " × ".join(self.cols.nombre_var(v) for v in vars_)
            return self.feats.index(vars_[0]), {"var": vars_[0], "si": f"CTR({n}) ≤ {borde:.4g}",
                                                "no": f"CTR({n}) > {borde:.4g}"}
        var, resto = [t.strip() for t in texto.split(",", 1)]
        n = self.cols.nombre_var(var)
        if resto.startswith("value="):
            val = resto.split("=", 1)[1]
            e = self.cols.etiqueta_valor(var, val)
            return self.feats.index(var), {"var": var, "si": f"{n} ≠ {e}", "no": f"{n} = {e}"}
        borde = float(resto.split("=", 1)[1])
        return self.feats.index(var), {"var": var, "si": f"{n} ≤ {borde:.4g}", "no": f"{n} > {borde:.4g}"}

    def _nodos_arbol(self, k):
        cortes = [self._corte(t) for t in self.modelo._get_tree_splits(k, self.pool_ej)]
        D, hojas, pesos = len(cortes), self.hojas_valor[k] * self.escala, self.hojas_peso[k]
        nodos = []

        def construir(nivel, bits):
            i = len(nodos)
            nodos.append(None)
            if nivel == D:
                nodos[i] = {"i": i, "v": float(hojas[bits]), "n": float(pesos[bits]), "hoja": int(bits)}
                return i
            l = construir(nivel + 1, bits)                     # bit del nivel = 0: rama izquierda
            r = construir(nivel + 1, bits | (1 << nivel))      # bit = 1: rama derecha
            f, c = cortes[nivel]
            nodos[i] = {"i": i, "f": f, "t": 0.0, "op": "<=", "l": l, "r": r, "c": c}
            return i
        construir(0, 0)
        A._valores_internos(nodos)
        return nodos

    def _ruta(self, nodos, hoja):
        i, ruta, nivel = 0, [0], 0
        while "f" in nodos[i]:
            i = nodos[i]["r"] if (hoja >> nivel) & 1 else nodos[i]["l"]
            ruta.append(i)
            nivel += 1
        return ruta

    def transformar(self, df):
        return df

    def predecir(self, df):
        return float(self.modelo.predict(self._pool(df))[0])

    def _hojas_de(self, df):
        idx = self.modelo.calc_leaf_indexes(self._pool(df))[0]
        return idx, [float(self.hojas_valor[k][h] * self.escala) for k, h in enumerate(idx)]

    def estructura(self):
        imp = self.cols.por_variable(np.asarray(self.modelo.feature_importances_, dtype=float) /
                                     max(np.sum(self.modelo.feature_importances_), 1e-12))
        res = [A.resumen(n) for n in self.arboles]
        return {"motor": self.motor, "n_arboles": self.n_arboles, "base": self.base,
                "profundidad_max": max(r["profundidad"] for r in res),
                "hojas_media": _r(np.mean([r["hojas"] for r in res]), 1),
                "importancia": [{"var": f["var"], "etq": f["etq"], "valor": _r(f["aporte"], 4)} for f in imp]}

    def traza(self, df, valores):
        _, hojas = self._hojas_de(df)
        s = self.modelo.get_feature_importance(self._pool(df), type="ShapValues")[0]
        return {"base": self.base, "hojas": [_r(h, 3) for h in hojas], "prediccion": self.base + float(np.sum(hojas)),
                "shap_base": float(s[-1]), "variables": self.cols.por_variable(s[:-1], valores)}

    def arbol(self, k, df, valores):
        k = int(k)
        nodos = self.arboles[k]
        idx, _ = self._hojas_de(df)
        ruta = self._ruta(nodos, int(idx[k]))
        pasos = [{"nodo": i, "valor": self.cols.valor_en_columna(nodos[i]["f"], valores)} for i in ruta if "f" in nodos[i]]
        return {"nodos": nodos, "ruta": ruta, "pasos": pasos, "unidades": "aporte", **A.resumen(nodos)}


# =====================================================================================
class Red(Base):
    """MLP exportado como pesos: se evalúa con NumPy (sin TensorFlow)."""
    familia = "ann"

    def __init__(self, meta, carpeta: Path, esquema):
        self.meta = meta
        self.pre = joblib.load(carpeta / "ann_pre.joblib")
        self.cols = Columnas(self.pre, esquema)
        self.js = json.loads((carpeta / "ann.json").read_text())
        self.capas = [(np.array(c["W"]), np.array(c["b"])) for c in self.js["capas"]]
        self.y_m, self.y_s = self.js["y_media"], self.js["y_escala"]
        self.base_x = np.array(self.js["linea_base"])
        self.sust = joblib.load(carpeta / "ann_sustituto.joblib")
        self.sust_nodos = A.describir(A.desde_sklearn(self.sust), self.cols)
        self.pred_base = self._salida(self.base_x)

    def _forward(self, x):
        pre, act, h = [], [], x
        for k, (W, b) in enumerate(self.capas):
            z = W @ h + b
            pre.append(z)
            h = np.maximum(z, 0) if k < len(self.capas) - 1 else z
            act.append(h)
        return pre, act

    def _salida(self, x):
        return float(self._forward(x)[1][-1][0] * self.y_s + self.y_m)

    def predecir(self, df):
        return self._salida(self.transformar(df))

    def _gradiente(self, x):
        pre, _ = self._forward(x)
        g = np.ones(1)
        for k in range(len(self.capas) - 1, -1, -1):
            g = self.capas[k][0].T @ g
            if k > 0:
                g = g * (pre[k - 1] > 0)
        return g

    def _integrated_gradients(self, x, pasos=48):
        acum = np.zeros_like(x)
        for s in range(1, pasos + 1):
            acum += self._gradiente(self.base_x + (s - 0.5) / pasos * (x - self.base_x))
        return (x - self.base_x) * acum / pasos * self.y_s

    def estructura(self):
        ocultas = []
        for capa in self.js["ocultas"]:
            g = [{**{k: v for k, v in gr.items() if k != "corr_cols"},
                  "corr_vars": self.cols.correlaciones_legibles(gr["corr_cols"])} for gr in capa["grupos"]]
            n = [{**{k: v for k, v in ne.items() if k != "corr_cols"},
                  "corr_vars": self.cols.correlaciones_legibles(ne["corr_cols"])} for ne in capa["neuronas"]]
            ocultas.append({**capa, "grupos": g, "neuronas": n})
        regiones = []
        # región de cada estudiante de ejemplo, para poder saltar a uno de otra región
        hoja_ej = self.sust.apply(self.pre.transform(_df_ejemplos(self.cols.esquema)))
        for r in self.js["sustituto"]["regiones"]:
            ruta = self._ruta_a(r["nodo"])
            conds = [self.sust_nodos[p]["c"]["si" if h == self.sust_nodos[p]["l"] else "no"]
                     for p, h in zip(ruta[:-1], ruta[1:])]
            regiones.append({**r, "condiciones": conds, "instancias": np.flatnonzero(hoja_ej == r["nodo"]).tolist()})
        return {
            "importancia": self._importancia(),
            "capas": [{"W": W.round(5).tolist(), "b": b.round(5).tolist()} for W, b in self.capas],
            "y_media": self.y_m, "y_escala": self.y_s, "pred_base": self.pred_base,
            "columnas": [{"var": c["var"], "etq": c["etq"]} for c in self.cols.columnas],
            "variables": [v["id"] for v in self.cols.esquema["variables"]],
            "ocultas": ocultas,
            "sustituto": {"fidelidad_r2": self.js["sustituto"]["fidelidad_r2"], "regiones": regiones},
        }

    def _importancia(self, n=150):
        """Importancia global: media de |Integrated Gradients| (en puntos) sobre estudiantes de test."""
        if getattr(self, "_imp", None) is None:
            X = np.asarray(self.pre.transform(_df_ejemplos(self.cols.esquema)), dtype=np.float64)[:n]
            media = np.mean([np.abs(self._integrated_gradients(x, pasos=24)) for x in X], axis=0)
            imp = self.cols.por_variable(media)
            total = sum(f["aporte"] for f in imp) or 1.0
            self._imp = [{"var": f["var"], "etq": f["etq"], "valor": _r(f["aporte"] / total, 4),
                          "puntos": _r(f["aporte"], 2)} for f in imp]
        return self._imp

    def _ruta_a(self, hoja):
        padre = {}
        for n in self.sust_nodos:
            if "f" in n:
                padre[n["l"]] = padre[n["r"]] = n["i"]
        r = [hoja]
        while r[-1] in padre:
            r.append(padre[r[-1]])
        return r[::-1]

    def traza(self, df, valores):
        x = self.transformar(df)
        pre, act = self._forward(x)
        ig = self._integrated_gradients(x)
        return {
            "x": x.round(5).tolist(),
            "pre": [p.round(5).tolist() for p in pre[:-1]], "act": [a.round(5).tolist() for a in act[:-1]],
            "prediccion": float(act[-1][0] * self.y_s + self.y_m), "pred_base": self.pred_base,
            "variables": self.cols.por_variable(ig, valores),
            "region": int(self.sust.apply(x.reshape(1, -1))[0]),
        }


# =====================================================================================
CLASES = {"glm": GLM, "lineal": LinealId, "kernel": Kernel, "arbol": ArbolSimple, "bosque": Bosque,
          "adaboost": AdaBoost, "boosting": Boosting}


class Catalogo:
    def __init__(self, carpeta: Path):
        carpeta = Path(carpeta)
        self.esquema = json.loads((carpeta / "esquema.json").read_text())
        self.info = json.loads((carpeta / "catalogo.json").read_text())
        self.vars = {v["id"]: v for v in self.esquema["variables"]}
        self.estimadores: dict[str, Base] = {}
        for meta in self.info["estimadores"]:
            if meta["familia"] == "ann":
                est = Red(meta, carpeta, self.esquema)
            elif meta.get("clase") == "catboost_nativo":
                est = CatBoostNativo(meta, joblib.load(carpeta / f"{meta['id']}.joblib"), self.esquema)
            else:
                pipe = joblib.load(carpeta / f"{meta['id']}.joblib")
                est = CLASES[meta["familia"]](meta, pipe, self.esquema)
            est.meta = meta
            self.estimadores[meta["id"]] = est

    # ---------- estudiantes de ejemplo representativos ----------
    def ejemplos(self, n=10):
        """n estudiantes de test que cubren el rango de puntajes y la variedad de colegios.

        Se ordenan por puntaje real y se dividen en n tramos; en cada tramo se elige, entre los más cercanos a la
        mediana del tramo, el que agrega una dependencia, rama o sexo que aún no aparece entre los elegidos."""
        if getattr(self, "_ejemplos", None) is not None:
            return self._ejemplos
        inst = self.esquema["instancias"]
        orden = sorted(range(len(inst)), key=lambda i: inst[i]["_y"])
        et = self.esquema.get("etiquetas", {})
        lbl = lambda v, c: (et.get(v) or {}).get(str(c), str(c))
        vistos = {"DEPENDENCIA": set(), "RAMA_EDUCACIONAL": set(), "COD_SEXO": set(), "RINDIO_PROCESO_ANTERIOR": set()}
        elegidos = []
        tramos = np.array_split(np.array(orden), n)
        for tramo in tramos:
            ys = [inst[i]["_y"] for i in tramo]
            med = float(np.median(ys))
            candidatos = sorted(tramo, key=lambda i: abs(inst[i]["_y"] - med))[:max(8, len(tramo) // 2)]
            def novedad(i):
                return sum(inst[i].get(k) not in v for k, v in vistos.items())
            mejor = max(candidatos, key=lambda i: (novedad(i), -abs(inst[i]["_y"] - med)))
            for k in vistos:
                vistos[k].add(inst[mejor].get(k))
            elegidos.append(int(mejor))
        nombres = ["Muy bajo", "Bajo", "Bajo", "Medio-bajo", "Medio", "Medio", "Medio-alto", "Alto", "Alto", "Muy alto"]
        out = []
        for j, i in enumerate(elegidos):
            e = inst[i]
            nivel = nombres[min(len(nombres) - 1, int(j * len(nombres) / n))]
            out.append({
                "idx": i, "nivel": nivel, "y": e["_y"],
                "titulo": f"{nivel} · {lbl('DEPENDENCIA', e['DEPENDENCIA'])}",
                "detalle": f"{lbl('RAMA_EDUCACIONAL', e['RAMA_EDUCACIONAL'])} · {lbl('COD_SEXO', e['COD_SEXO'])} · "
                           f"NEM {e['PTJE_NEM']:.0f} · ranking {e['PTJE_RANKING']:.0f} · "
                           f"{'repite' if e.get('RINDIO_PROCESO_ANTERIOR') else 'primera vez'} · M1 real {e['_y']:.0f}",
            })
        self._ejemplos = out
        return out

    # ---------- corte 1D: predicción al variar una variable ----------
    def corte(self, est, valores: dict, variable: str, puntos: int = 41):
        info = self.vars.get(variable)
        if info is None:
            raise ValueError(f"variable desconocida: {variable}")
        df, completos, _ = self.dataframe(valores)
        if info["tipo"] == "num":
            # rango realista: percentiles 1 y 99 de los estudiantes de test (evita extrapolar a valores raros)
            vals = np.array([ins[variable] for ins in self.esquema["instancias"] if ins.get(variable) is not None], float)
            lo, hi = (float(np.percentile(vals, 1)), float(np.percentile(vals, 99))) if len(vals) else (info["min"], info["max"])
            if hi <= lo:
                lo, hi = float(info["min"]), float(info["max"])
            paso = float(info.get("paso") or 0) or None
            xs = np.linspace(lo, hi, puntos)
            if paso:
                xs = np.unique(np.round(xs / paso) * paso)
            xs = np.unique(np.append(xs, completos[variable]))
            etiquetas = None
        else:
            ops = [c for c, _ in info["opciones"]]
            xs = ops[:25] if len(ops) > 25 else ops
            if completos[variable] not in xs:
                xs = xs + [completos[variable]]
            et = self.esquema.get("etiquetas", {}).get(variable) or {}
            etiquetas = [et.get(str(c), str(c)) for c in xs]
        filas = pd.concat([df] * len(xs), ignore_index=True)
        filas[variable] = list(xs)
        filas[variable] = filas[variable].astype(object) if info["tipo"] == "cat" else filas[variable].astype(float)
        preds = est.predecir_lote(filas)
        return {"variable": variable, "nombre": info.get("nombre", variable), "tipo": info["tipo"],
                "x": [float(v) if info["tipo"] == "num" else str(v) for v in xs], "etiquetas": etiquetas,
                "y": preds, "actual": completos[variable], "prediccion": est.predecir(df)}

    def dataframe(self, valores: dict) -> tuple[pd.DataFrame, dict, list]:
        """Valores enviados -> DataFrame de una fila. Faltantes se completan (mediana / categoría más frecuente)."""
        completos, avisos = {}, []
        for v, info in self.vars.items():
            val = valores.get(v)
            if val is None or val == "":
                val = info["mediana"] if info["tipo"] == "num" else info["opciones"][0][0]
                avisos.append(f"{v} no se envió: se usó {val}")
            if info["tipo"] == "num":
                try:
                    val = float(val)
                except (TypeError, ValueError):
                    raise ValueError(f"{v} debe ser numérico")
            else:
                val = str(val).strip()
            completos[v] = val
        df = pd.DataFrame([completos])
        for v, info in self.vars.items():
            df[v] = df[v].astype(object) if info["tipo"] == "cat" else df[v].astype(float)
        return df, completos, avisos
