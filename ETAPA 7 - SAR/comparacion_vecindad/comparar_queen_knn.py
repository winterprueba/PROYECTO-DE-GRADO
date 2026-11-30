"""Sensibilidad del SAR a Queen y KNN, con muestras comunes y completas."""

import argparse
import hashlib
import json
import platform
import warnings
from datetime import datetime
from pathlib import Path
from time import perf_counter
from zoneinfo import ZoneInfo

import esda
import geopandas as gpd
import libpysal
import numpy as np
import pandas as pd
import scipy
import spreg
import statsmodels.api as sm
from esda.moran import Moran
from libpysal.weights import KNN, Queen
from scipy import sparse
from scipy.optimize import minimize_scalar
from scipy.sparse.linalg import spsolve
from scipy.stats import chi2
from shapely import is_valid_reason
from spreg import ML_Lag
from spreg.ml_lag import lag_c_loglik_sp
from threadpoolctl import threadpool_limits

Y_VAR = "IND_MULTIDIM"
ID = "COD_DANE_ANM"
X_VARS = [
    "estrato_promedio", "personas_por_dormitorio", "pct_alfabeta",
    "pct_asistencia", "pct_trabaja", "pct_con_acueducto",
    "pct_con_alcantarillado", "pct_con_gas", "pct_con_internet",
]
CITIES = ["armenia", "pereira", "cali"]
EPSILON = 1e-7
BASELINE = {
    "armenia": {"n": 661, "rho": 0.031095, "aic": -3349.089836},
    "pereira": {"n": 376, "rho": 0.033014, "aic": -1816.653113},
    "cali": {"n": 389, "rho": 0.045568, "aic": -1938.795944},
}


def scalar(value):
    return float(np.asarray(value).item())


def correlation_squared(y, predicted):
    return float(np.corrcoef(np.ravel(y), np.ravel(predicted))[0, 1] ** 2)


def fit_sparse_ml(y, x, w):
    """MLE con la log-verosimilitud de spreg, sin covarianza densa.

    ML_Lag calcula una inversa para los errores estandar que puede ocupar mucha
    memoria. Aqui se conserva su verosimilitud y se omite esa matriz. Se validan
    coeficientes, log-verosimilitud y predicciones frente a ML_Lag.
    """
    started = perf_counter()
    y = np.asarray(y, dtype=float).reshape(-1, 1)
    x = np.asarray(x, dtype=float)
    n, p = x.shape
    if np.linalg.matrix_rank(x) != p:
        raise ValueError("La matriz explicativa no tiene rango completo.")
    ws = w.sparse.tocsr()
    identity = sparse.eye(n, format="csc")
    wy = ws @ y
    xtx = x.T @ x
    b0 = np.linalg.solve(xtx, x.T @ y)
    b1 = np.linalg.solve(xtx, x.T @ wy)
    e0, e1 = y - x @ b0, wy - x @ b1
    result = minimize_scalar(
        lambda rho: scalar(lag_c_loglik_sp(rho, n, e0, e1, identity, ws)),
        bounds=(-1.0, 1.0), method="bounded", options={"xatol": EPSILON},
    )
    if not result.success or not np.isfinite(result.fun):
        raise RuntimeError(f"No convergio el ajuste SAR: {result.message}")
    rho = scalar(result.x)
    beta = b0 - rho * b1
    residuals = e0 - rho * e1
    predicted = y - residuals
    reduced = spsolve((identity - rho * ws).tocsc(), (x @ beta).ravel())
    ll = -scalar(result.fun) - n / 2 * (np.log(2 * np.pi) + 1)
    return {
        "rho": rho, "beta": beta.ravel(), "residuals": residuals.ravel(),
        "predicted": predicted.ravel(), "predicted_reduced": reduced,
        "logll": float(ll), "aic": float(-2 * ll + 2 * (p + 1)),
        "pr2": correlation_squared(y, predicted), "pr2_e": correlation_squared(y, reduced),
        "tiempo_sar_s": perf_counter() - started, "evaluaciones": int(result.nfev),
    }


def validate_against_spreg(y, x, w, fitted, method="LU"):
    reference = ML_Lag(y.reshape(-1, 1), x[:, 1:], w=w, method=method,
                       epsilon=EPSILON, spat_impacts=None)
    errors = {
        "error_rho": abs(fitted["rho"] - scalar(reference.rho)),
        "error_beta_max": float(np.max(np.abs(fitted["beta"] - reference.betas[:-1].ravel()))),
        "error_aic": abs(fitted["aic"] - scalar(reference.aic)),
        "error_pr2": abs(fitted["pr2"] - scalar(reference.pr2)),
        "error_prediccion_reducida_max": float(np.max(np.abs(
            fitted["predicted_reduced"] - reference.predy_e.ravel()))),
    }
    if (errors["error_rho"] > 2e-6 or errors["error_beta_max"] > 2e-6
            or errors["error_aic"] > 1e-4 or errors["error_pr2"] > 1e-6
            or errors["error_prediccion_reducida_max"] > 2e-6):
        raise AssertionError(f"Diferencias respecto a ML_Lag: {errors}")
    return {"metodo_referencia": method, "validacion": "ok", **errors}


def read_city(path):
    data = pd.read_csv(path, dtype={ID: "string"})
    n_input = len(data)
    if data[ID].isna().any() or data[ID].duplicated().any():
        raise ValueError(f"Identificadores vacios o duplicados: {path}")
    data = data[[ID, Y_VAR, *X_VARS, "GEOM_WKT"]].dropna().reset_index(drop=True)
    if not np.isfinite(data[[Y_VAR, *X_VARS]].to_numpy(dtype=float)).all():
        raise ValueError(f"Valores no finitos: {path}")
    geom = gpd.GeoSeries.from_wkt(data["GEOM_WKT"], crs="EPSG:4326")
    gdf = gpd.GeoDataFrame(data.drop(columns="GEOM_WKT"), geometry=geom)
    if gdf.geometry.is_empty.any() or gdf.geometry.isna().any():
        raise ValueError("Geometria vacia; no se elimina automaticamente.")
    gdf["geometria_valida"] = gdf.geometry.is_valid
    return gdf, n_input


def queen_without_islands(gdf):
    selected = gdf.copy().reset_index(drop=True)
    while True:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            w = Queen.from_dataframe(selected, use_index=False)
        if not w.islands:
            w.transform = "r"
            return selected, w
        selected = selected.drop(index=w.islands).reset_index(drop=True)
        if selected.empty:
            raise ValueError("Queen no conservo ninguna observacion.")


def knn_weights(gdf, k):
    if k >= len(gdf):
        raise ValueError("k debe ser menor que el numero de manzanas.")
    metric_crs = gdf.estimate_utm_crs()
    centroids = gdf.to_crs(metric_crs).geometry.centroid
    coords = np.column_stack([centroids.x.to_numpy(), centroids.y.to_numpy()])
    if not np.isfinite(coords).all():
        raise ValueError("Hay centroides no finitos.")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        w = KNN.from_array(coords, k=k)
    if w.islands or any(len(v) != k for v in w.neighbors.values()):
        raise AssertionError("KNN no produjo el numero de vecinos solicitado.")
    ws = w.sparse.tocoo()
    lengths = np.linalg.norm(coords[ws.row] - coords[ws.col], axis=1)
    w.transform = "r"
    return w, {
        "crs_distancias": metric_crs.to_string(),
        "distancia_mediana_m": float(np.median(lengths)),
        "distancia_p95_m": float(np.quantile(lengths, 0.95)),
        "distancia_max_m": float(np.max(lengths)),
        "centroides_coincidentes": len(coords) - len(np.unique(coords, axis=0)),
    }


def moran_diagnostic(values, w, permutations, seed):
    state = np.random.get_state()
    try:
        np.random.seed(seed)
        m = Moran(np.asarray(values).ravel(), w, permutations=permutations)
    finally:
        np.random.set_state(state)
    return float(m.I), float(m.p_sim)


def write_csv(rows, path):
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")


def run(args):
    stamp = datetime.now(ZoneInfo("America/Bogota")).strftime("ejecucion_%Y%m%d_%H%M%S")
    output = args.output_dir / stamp
    output.mkdir(parents=True, exist_ok=False)
    metadata = {
        "fecha": stamp, "y": Y_VAR, "x": X_VARS, "k_knn": args.k,
        "semilla_moran": args.seed, "permutaciones_moran": args.permutations,
        "epsilon": EPSILON, "estandarizacion_x": False,
        "normalizacion_w": "r", "knn": "dirigido, sin simetrizacion, centroides UTM",
        "motor": "log-verosimilitud concentrada spreg con LU; sin matriz de covarianza",
        "python": platform.python_version(), "numpy": np.__version__,
        "pandas": pd.__version__, "scipy": scipy.__version__,
        "spreg": spreg.__version__, "libpysal": libpysal.__version__,
        "esda": esda.__version__, "entradas": [],
    }
    results, coefficients, validations = [], [], []
    for city in args.cities:
        source = args.input_dir / f"{city}_clusters_final_extra.csv"
        gdf, n_input = read_city(source)
        subset, queen = queen_without_islands(gdf)
        folder = output / city
        folder.mkdir()
        invalid = gdf.loc[~gdf.geometria_valida, [ID, "geometry"]].copy()
        invalid["motivo"] = is_valid_reason(invalid.geometry)
        invalid[[ID, "motivo"]].to_csv(folder / "geometrias_invalidas_sin_reparar.csv", index=False)
        pd.DataFrame({ID: gdf[ID], "muestra_comun_queen": gdf[ID].isin(set(subset[ID]))}).to_csv(
            folder / "muestra.csv", index=False, encoding="utf-8-sig")
        metadata["entradas"].append({
            "ciudad": city, "archivo": str(source),
            "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "n_original": n_input, "n_completos": len(gdf), "n_comunes": len(subset),
            "geometrias_invalidas_originales": len(invalid), "reparacion_geometria": False,
        })
        (output / "configuracion.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        print(f"{city}: completos={len(gdf)}, comunes Queen={len(subset)}", flush=True)
        scenarios = [("comun_queen", "Queen", None, subset, queen, {})]
        for sample, frame in [("comun_queen", subset), ("completa", gdf)]:
            for k in args.k:
                w, distances = knn_weights(frame, k)
                scenarios.append((sample, f"KNN_{k}", k, frame, w, distances))
        for sample, label, k, frame, w, distances in scenarios:
            print(f"  {sample} {label}: ajustando {len(frame)} manzanas", flush=True)
            start_total = perf_counter()
            y = frame[Y_VAR].to_numpy(dtype=float)
            x = sm.add_constant(frame[X_VARS].to_numpy(dtype=float), has_constant="add")
            ols = sm.OLS(y, x).fit()
            fitted = fit_sparse_ml(y, x, w)
            if sample == "comun_queen":
                validation = validate_against_spreg(y, x, w, fitted, "full" if label == "Queen" else "LU")
                validations.append({"ciudad": city, "vecindad": label, **validation})
                write_csv(validations, output / "validacion_numerica.csv")
            if label == "Queen":
                h = BASELINE[city]
                if (len(frame) != h["n"] or abs(fitted["rho"] - h["rho"]) > 2e-6
                        or abs(fitted["aic"] - h["aic"]) > 1e-3):
                    raise AssertionError(f"No se reproduce el resultado Queen publicado: {city}")
            mi_ols, mp_ols = moran_diagnostic(ols.resid, w, args.permutations, args.seed)
            mi_sar, mp_sar = moran_diagnostic(fitted["residuals"], w, args.permutations, args.seed)
            lr = max(0.0, 2 * (fitted["logll"] - float(ols.llf)))
            row = {
                "ciudad": city, "muestra": sample, "vecindad": label, "k": k,
                "n_original": n_input, "n_completos": len(gdf), "n_modelo": len(frame),
                "cobertura_completos_pct": 100 * len(frame) / len(gdf),
                "n_islas": len(w.islands), "n_componentes_debiles": w.n_components,
                "n_geometrias_invalidas": int((~frame.geometria_valida).sum()),
                "r2_ols": float(ols.rsquared), "aic_ols": float(ols.aic),
                "pseudo_r2_sar": fitted["pr2"], "pseudo_r2_reducido_sar": fitted["pr2_e"],
                "rmse_ols": float(np.sqrt(np.mean(ols.resid ** 2))),
                "rmse_reducido_sar": float(np.sqrt(np.mean((y - fitted["predicted_reduced"]) ** 2))),
                "rho_sar": fitted["rho"], "aic_sar": fitted["aic"],
                "delta_aic_sar_menos_ols": fitted["aic"] - float(ols.aic),
                "logll_sar": fitted["logll"], "lr_rho_cero": lr,
                "p_lr_rho_cero": float(chi2.sf(lr, 1)),
                "moran_i_residuos_ols": mi_ols, "p_sim_residuos_ols": mp_ols,
                "moran_i_residuos_sar": mi_sar, "p_sim_residuos_sar": mp_sar,
                "tiempo_sar_s": fitted["tiempo_sar_s"],
                "tiempo_escenario_s": perf_counter() - start_total,
                "n_evaluaciones_optimizador": fitted["evaluaciones"], **distances,
            }
            results.append(row)
            for name, value in zip(["const", *X_VARS, "rho"], [*fitted["beta"], fitted["rho"]]):
                coefficients.append({"ciudad": city, "muestra": sample, "vecindad": label,
                                     "variable": name, "coeficiente": value})
            pd.DataFrame({
                ID: frame[ID].to_numpy(), "indice_observado": y,
                "ajustado_ols": ols.fittedvalues, "ajustado_sar": fitted["predicted"],
                "ajustado_sar_reducido": fitted["predicted_reduced"], "residuo_sar": fitted["residuals"],
            }).to_csv(folder / f"ajuste_{sample}_{label.lower()}.csv", index=False, encoding="utf-8-sig")
            sparse.save_npz(folder / f"pesos_{sample}_{label.lower()}.npz", w.sparse)
            write_csv(results, output / "resultados.csv")
            write_csv(coefficients, output / "coeficientes.csv")
            print(f"    rho={fitted['rho']:.6f}, pr2={fitted['pr2']:.6f}, AIC={fitted['aic']:.3f}, "
                  f"Moran u={mi_sar:.5f} p={mp_sar:.3f}", flush=True)
    table = pd.DataFrame(results)
    for sample in ["comun_queen", "completa"]:
        selected = table[table.muestra.eq(sample)].copy()
        if sample == "comun_queen":
            base = selected[selected.vecindad.eq("Queen")].set_index("ciudad")
            selected["delta_aic_menos_queen"] = selected.aic_sar - selected.ciudad.map(base.aic_sar)
            selected["delta_pr2_menos_queen"] = selected.pseudo_r2_sar - selected.ciudad.map(base.pseudo_r2_sar)
        selected.to_csv(output / f"comparacion_{sample}.csv", index=False, encoding="utf-8-sig")
    (output / "COMPLETADO.txt").write_text(f"Escenarios ejecutados: {len(results)}\n", encoding="utf-8")
    print(f"Resultados guardados en: {output}", flush=True)
    return output


def self_test():
    rng = np.random.default_rng(42)
    w = KNN.from_array(rng.normal(size=(60, 2)), k=4)
    w.transform = "r"
    x = np.column_stack([np.ones(60), rng.normal(size=(60, 3))])
    y = spsolve(sparse.eye(60, format="csc") - 0.25 * w.sparse,
                x @ np.array([0.5, 0.1, -0.2, 0.3]) + rng.normal(0, 0.05, 60))
    calculated = fit_sparse_ml(y, x, w)
    print(validate_against_spreg(y, x, w, calculated, "full"))
    print(validate_against_spreg(y, x, w, calculated, "LU"))
    assert moran_diagnostic(calculated["residuals"], w, 99, 42) == moran_diagnostic(calculated["residuals"], w, 99, 42)
    print("Pruebas numericas y reproducibilidad de Moran: OK", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path,
                        default=Path(__file__).resolve().parents[2] / "ETAPA 4 - CLUSTERING" / "outputs")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "outputs")
    parser.add_argument("--cities", nargs="+", choices=CITIES, default=CITIES)
    parser.add_argument("--k", nargs="+", type=int, default=[4, 8, 12])
    parser.add_argument("--permutations", type=int, default=999)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.permutations < 1 or any(k < 1 for k in args.k):
        parser.error("Permutaciones y k deben ser positivos.")
    with threadpool_limits(limits=1):
        if args.self_test:
            self_test()
        else:
            if not args.input_dir.is_dir():
                parser.error("Indique --input-dir con los tres CSV usados en SAR.ipynb.")
            run(args)


if __name__ == "__main__":
    main()
