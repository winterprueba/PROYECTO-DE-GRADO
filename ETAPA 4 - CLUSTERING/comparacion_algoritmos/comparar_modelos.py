"""Comparacion exploratoria sobre los mismos indices del CLUSTERING.ipynb."""

import argparse
import hashlib
import json
import platform
from datetime import datetime
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
import scipy
from scipy.cluster.hierarchy import cut_tree, dendrogram
import sklearn
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.metrics import (
    adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score,
    silhouette_score,
)
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from ward_lineal import ward_vectorial

FEATURES = ["IND_SERVICIOS", "IND_EDUCACION", "IND_LABORAL",
            "IND_POBREZA_HAB", "IND_MULTIDIM"]
ID = "COD_DANE_ANM"
ROOT = Path(__file__).resolve().parents[2]
CITIES = ["armenia", "pereira", "cali"]


def input_directory(root):
    matches = list(root.glob("ETAPA 3*/outputs"))
    if len(matches) != 1:
        raise ValueError("Indique --input-dir: no se encontro una unica ETAPA 3/outputs.")
    return matches[0]


def load_city(path):
    df = pd.read_csv(path, dtype={ID: "string"})
    missing = set([ID] + FEATURES) - set(df.columns)
    if missing:
        raise ValueError(f"Faltan columnas: {sorted(missing)}")
    df[ID] = df[ID].str.strip()
    if df[ID].isna().any() or df[ID].eq("").any() or df[ID].duplicated().any():
        raise ValueError("Los codigos de manzana deben ser unicos y no vacios.")
    values = df[FEATURES].apply(pd.to_numeric, errors="raise").to_numpy(float)
    if not np.isfinite(values).all():
        raise ValueError("Hay indices faltantes o infinitos. No se eliminan filas automaticamente.")
    scaler = StandardScaler()
    X = scaler.fit_transform(values)
    return df, X, scaler


def metrics(X, labels, evaluation_rows):
    assigned = labels != -1
    groups = np.unique(labels[assigned])
    selected = evaluation_rows[assigned[evaluation_rows]]
    row = {
        "n_total": len(X), "n_asignadas": int(assigned.sum()),
        "n_ruido": int((~assigned).sum()), "cobertura_pct": 100 * assigned.mean(),
        "n_clusters": len(groups), "n_silhouette": len(selected),
        "silhouette": np.nan, "calinski_harabasz": np.nan,
        "davies_bouldin": np.nan, "estado_metricas": "sin_dos_grupos_validos",
    }
    if 2 <= len(groups) < assigned.sum():
        row["calinski_harabasz"] = calinski_harabasz_score(X[assigned], labels[assigned])
        row["davies_bouldin"] = davies_bouldin_score(X[assigned], labels[assigned])
        sample_groups = len(np.unique(labels[selected]))
        if 2 <= sample_groups < len(selected):
            row["silhouette"] = silhouette_score(X[selected], labels[selected])
            row["estado_metricas"] = "ok"
        else:
            row["estado_metricas"] = "silhouette_no_definida_en_muestra"
    return row


def export_scenario(df, labels, folder, name):
    assignments = df[[ID] + FEATURES].copy()
    assignments["CLUSTER"] = labels
    assignments["ES_RUIDO"] = labels == -1
    assignments.to_csv(folder / f"clusters_{name}.csv", index=False, encoding="utf-8-sig")
    profiles = assignments.groupby("CLUSTER")[FEATURES].mean()
    profiles["N_MANZANAS"] = assignments.groupby("CLUSTER").size()
    profiles["PORCENTAJE_TOTAL"] = 100 * profiles.N_MANZANAS / len(df)
    profiles["ES_RUIDO"] = profiles.index == -1
    profiles.to_csv(folder / f"perfiles_{name}.csv", encoding="utf-8-sig")


def linkage_from_model(model):
    n = len(model.labels_)
    counts = np.zeros(n - 1)
    for i, children in enumerate(model.children_):
        counts[i] = sum(1 if child < n else counts[child - n] for child in children)
    return np.column_stack([model.children_, model.distances_, counts]).astype(float)


def plot_metrics(rows, folder, city):
    table = pd.DataFrame(rows)
    colors = {"kmeans": "#008c91", "jerarquico": "#cc6633", "dbscan": "#644b9a"}
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), layout="constrained")
    for algorithm, part in table.groupby("algoritmo"):
        axes[0].scatter(part.cobertura_pct, part.silhouette, label=algorithm,
                        color=colors[algorithm], s=45, alpha=.8)
    axes[0].set(xlabel="Manzanas asignadas (%)", ylabel="Silhouette (sin ruido)",
                title=f"{city.title()} - ajuste y cobertura")
    axes[0].legend()
    axes[1].barh(table.escenario, table.tiempo_ajuste_s,
                 color=[colors[a] for a in table.algoritmo])
    axes[1].tick_params(axis="y", labelsize=7)
    axes[1].set(xlabel="Segundos (una ejecucion)", title="Tiempo de ajuste")
    fig.savefig(folder / "comparacion_metricas_tiempos.png", dpi=180)
    plt.close(fig)


def run_city(city, input_dir, output, args):
    path = input_dir / f"indices_manzana_{city}.csv"
    folder = output / city
    folder.mkdir()
    started = perf_counter()
    df, X, scaler = load_city(path)
    preparation_s = perf_counter() - started
    n = len(df)
    ks = sorted(set(args.k))
    if not ks or min(ks) < 2 or max(ks) >= n or len(np.unique(X, axis=0)) < max(ks):
        raise ValueError("K debe ser >=2, menor que N y no superar perfiles distintos.")
    if min(args.min_samples) < 2 or max(args.min_samples) > n:
        raise ValueError("min_samples debe estar entre 2 y N.")
    rng = np.random.default_rng(args.seed)
    size = n if args.silhouette_n == 0 else min(n, args.silhouette_n)
    evaluation_rows = np.sort(rng.choice(n, size=size, replace=False))
    df.iloc[evaluation_rows][[ID]].to_csv(folder / "muestra_silhouette.csv", index=False)
    pd.DataFrame({"variable": FEATURES, "media": scaler.mean_, "escala": scaler.scale_}).to_csv(
        folder / "estandarizacion.csv", index=False)
    rows = []
    # Misma configuracion que el K-Means final del cuaderno original.
    start = perf_counter()
    baseline = KMeans(n_clusters=3, init="k-means++", n_init=20, max_iter=300,
                      tol=1e-4, random_state=args.seed, algorithm="lloyd").fit(X)
    baseline_s = perf_counter() - start

    def record(algorithm, name, labels, elapsed, **parameters):
        start_metrics = perf_counter()
        row = {"ciudad": city, "algoritmo": algorithm, "escenario": name,
               **parameters, **metrics(X, labels, evaluation_rows),
               "tiempo_ajuste_s": elapsed, "tiempo_preparacion_s": preparation_s}
        assigned = labels != -1
        row["ari_vs_kmeans3_sin_ruido"] = (
            adjusted_rand_score(baseline.labels_[assigned], labels[assigned])
            if row["n_clusters"] >= 2 else np.nan)
        row["tiempo_metricas_s"] = perf_counter() - start_metrics
        rows.append(row)
        export_scenario(df, labels, folder, name)
        pd.DataFrame(rows).to_csv(folder / "metricas.csv", index=False, encoding="utf-8-sig")
        print(f"{city}: {name}, grupos={row['n_clusters']}, "
              f"ruido={row['n_ruido']}, silhouette={row['silhouette']:.4f}", flush=True)

    record("kmeans", "kmeans_k3", baseline.labels_, baseline_s, k=3,
           inercia=baseline.inertia_, n_iter=baseline.n_iter_)

    if "jerarquico" in args.algoritmos:
        # Ward completo, sin restricciones espaciales ni muestreo de ajuste.
        estimate = n * (n - 1) / 2 * 8 * 3
        start = perf_counter()
        if estimate > psutil.virtual_memory().available * .65:
            backend = "ward_vectorial"
            Z = ward_vectorial(X)
        else:
            backend = "sklearn_ward"
            model = AgglomerativeClustering(n_clusters=None, distance_threshold=0,
                                           linkage="ward", metric="euclidean",
                                           compute_distances=True).fit(X)
            Z = linkage_from_model(model)
        tree_s = perf_counter() - start
        np.save(folder / "arbol_ward.npy", Z)
        fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
        dendrogram(Z, truncate_mode="lastp", p=25, ax=ax, leaf_rotation=90,
                   color_threshold=0, above_threshold_color="#008c91")
        ax.set(title=f"{city.title()} - Ward (ultimas 25 ramas)",
               xlabel="Ramas; parentesis indican numero de manzanas",
               ylabel="Distancia de fusion")
        fig.savefig(folder / "dendrograma_ward.png", dpi=180)
        plt.close(fig)
        for k in ks:
            start = perf_counter()
            labels = cut_tree(Z, n_clusters=[k]).ravel()
            cut_s = perf_counter() - start
            record("jerarquico", f"ward_k{k}", labels, tree_s + cut_s,
                   k=k, motor_ward=backend, tiempo_arbol_s=tree_s, tiempo_corte_s=cut_s)

    if "dbscan" in args.algoritmos:
        eps_rows = []
        for minimum in args.min_samples:
            start = perf_counter()
            # La consulta incluye la propia observacion, igual que min_samples.
            neighbors = NearestNeighbors(n_neighbors=minimum, n_jobs=1).fit(X)
            distances = neighbors.kneighbors(X)[0][:, -1]
            proposed = args.eps or [float(np.quantile(distances, q)) for q in args.eps_quantiles]
            eps_values = sorted(set(e for e in proposed if e > 0))
            preparation_eps_s = perf_counter() - start
            fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
            ax.plot(np.sort(distances), color="#008c91")
            for eps in eps_values:
                ax.axhline(eps, color="#cc6633", alpha=.5, linestyle="--")
                eps_rows.append({"min_samples": minimum, "eps": eps,
                                 "tiempo_busqueda_eps_s": preparation_eps_s})
            ax.set(title=f"{city.title()} - vecino {minimum} (incluye propia fila)",
                   xlabel="Manzanas ordenadas por distancia", ylabel="Distancia estandarizada")
            fig.savefig(folder / f"distancias_dbscan_m{minimum}.png", dpi=180)
            plt.close(fig)
            for i, eps in enumerate(eps_values, 1):
                probe = X[rng.choice(n, size=min(256, n), replace=False)]
                counts = [len(v) for v in neighbors.radius_neighbors(
                    probe, radius=eps, return_distance=False)]
                estimate = n * float(np.mean(counts)) * 16
                if estimate > psutil.virtual_memory().available * .5:
                    raise MemoryError(f"Vecindad DBSCAN demasiado densa: eps={eps}. Reduzca --eps.")
                start = perf_counter()
                labels = DBSCAN(eps=eps, min_samples=minimum, metric="euclidean",
                                n_jobs=1).fit_predict(X)
                elapsed = perf_counter() - start
                record("dbscan", f"dbscan_m{minimum}_e{i}", labels, elapsed,
                       eps=eps, min_samples=minimum,
                       tiempo_busqueda_eps_s=preparation_eps_s)
        pd.DataFrame(eps_rows).to_csv(folder / "eps_explorados.csv", index=False)

    old = ROOT / "ETAPA 4 - CLUSTERING" / "outputs" / f"clusters_{city}.csv"
    historical = {}
    if old.exists():
        saved = pd.read_csv(old, dtype={ID: "string"})
        saved[ID] = saved[ID].str.strip()
        joined = pd.DataFrame({ID: df[ID], "nuevo": baseline.labels_}).merge(
            saved[[ID, "CLUSTER"]], on=ID, validate="one_to_one")
        historical = {"n_coincidentes": len(joined), "ari_historico":
                      adjusted_rand_score(joined.CLUSTER, joined.nuevo) if len(joined) else None}
    manifest = {
        "entrada": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "n": n, "features": FEATURES, "seed": args.seed,
        "comparacion_kmeans_historico": historical,
        "silhouette": "Muestra fija por ciudad; DBSCAN excluye ruido de esa misma muestra.",
        "tiempos": "Una corrida, un hilo. Ward reutiliza arbol: no sumar tiempos de filas Ward.",
    }
    (folder / "datos_y_referencia.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    plot_metrics(rows, folder, city)
    return rows


def main(default_algorithms=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "outputs")
    parser.add_argument("--ciudades", nargs="+", choices=CITIES, default=CITIES)
    parser.add_argument("--algoritmos", nargs="+", choices=["dbscan", "jerarquico"],
                        default=default_algorithms or ["dbscan", "jerarquico"])
    parser.add_argument("--k", type=int, nargs="+", default=list(range(2, 10)))
    parser.add_argument("--min-samples", type=int, nargs="+", default=[5, 10, 20])
    parser.add_argument("--eps", type=float, nargs="+", help="Distancias estandarizadas, no metros.")
    parser.add_argument("--eps-quantiles", type=float, nargs="+", default=[.5, .75, .9])
    parser.add_argument("--silhouette-n", type=int, default=2000, help="0 = todos; costo cuadratico.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.silhouette_n < 0 or (0 < args.silhouette_n < 3):
        parser.error("--silhouette-n debe ser 0 o >=3")
    if args.eps and any(e <= 0 or not np.isfinite(e) for e in args.eps):
        parser.error("--eps debe contener valores positivos finitos")
    if any(not 0 < q < 1 for q in args.eps_quantiles):
        parser.error("--eps-quantiles debe estar entre 0 y 1")
    input_dir = args.input_dir or input_directory(ROOT)
    output = args.output_dir / datetime.now().strftime("ejecucion_%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)
    configuration = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    configuration.update(python=platform.python_version(), sklearn=sklearn.__version__,
                         numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__)
    (output / "configuracion.json").write_text(json.dumps(configuration, indent=2), encoding="utf-8")
    results = []
    with threadpool_limits(limits=1):
        for city in args.ciudades:
            results.extend(run_city(city, input_dir, output, args))
            pd.DataFrame(results).to_csv(output / "comparacion_modelos.csv", index=False,
                                         encoding="utf-8-sig")
    print(f"Resultados: {output}", flush=True)
    return output


if __name__ == "__main__":
    main()
