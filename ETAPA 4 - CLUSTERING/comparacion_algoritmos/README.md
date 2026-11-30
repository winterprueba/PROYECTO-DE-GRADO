# Comparación de agrupamientos por manzana

Punto de partida: `../CLUSTERING.ipynb`. Usamos los cinco índices originales (servicios, educación, laboral, pobreza habitacional y multidimensional) y un StandardScaler independiente por ciudad. No entran coordenadas, Queen, KNN geográfico ni variables del SAR. Conservar el índice multidimensional junto a sus componentes replica el original; no son cinco fuentes independientes.

## Abrir y ejecutar

Abre **DBSCAN.ipynb** o **JERARQUICO.ipynb** con el kernel del proyecto. Muestran la corrida más reciente compatible; activa EJECUTAR para repetirla. Desde PowerShell, ubicado en esta carpeta, puedes ejecutar ambos:

```powershell
& '..\..\venv\Scripts\python.exe' .\comparar_modelos.py
```

Cada método también tiene su entrada individual: `dbscan.py` o `jerarquico.py`. Ejemplos de opciones: `--ciudades armenia`, `--min-samples 5 10`, `--eps 0.4 0.7`, `--k 2 3 4`, `--silhouette-n 0` (Silhouette completo; tarda más). Cada ejecución crea una carpeta nueva en outputs y nunca reemplaza el clustering de tesis.

## Cómo se comparan

- K-Means de referencia: k=3, 20 inicializaciones, semilla 42, método Lloyd. Se contrasta la partición con el CSV histórico mediante el índice de Rand ajustado (ARI), usando el ID de manzana. ARI=1 significa que coincide la agrupación, incluso con etiquetas distintas.
- Jerárquico: Ward euclidiano sobre todas las filas. Se construye un árbol por ciudad y se corta en k=2 a 9. Para comparación con la solución final original, mira **ward_k3**. Si no hay memoria para el cálculo estándar, se usa el mismo criterio Ward con cadenas de vecinos recíprocos; el motor queda registrado. Empates exactos pueden resolverse de forma distinta.
- DBSCAN: combinación exploratoria de min_samples 5, 10 y 20 con tres radios por valor (percentiles 50, 75 y 90 de la distancia al vecino correspondiente, contando la propia fila). El radio mide distancia entre **indicadores estandarizados**, no metros. Los percentiles son decisiones de exploración; no garantizan un radio óptimo. No se fuerza k=3 ni se selecciona un ganador. CLUSTER=-1 significa no asignado por densidad, no privación alta.

## Salidas y lectura

- `comparacion_modelos.csv`: todos los escenarios; una fila por ciudad y configuración. Una corrida interrumpida puede contener solo algunas ciudades: comprobar siempre la columna ciudad.
- `ciudad/clusters_*.csv`: una fila por manzana, ID como texto para unir en QGIS. `perfiles_*.csv`: medias en unidades originales, cantidad y porcentaje respecto al total. No equiparar números de clúster entre ciudades o métodos.
- `metricas.csv`, gráficos de tiempos/cobertura, dendrograma y curvas de distancia por ciudad. También se guardan parámetros, versiones, huella del archivo de entrada y los IDs usados en Silhouette.
- Silhouette (más alto mejor) usa hasta 2.000 filas fijas por ciudad, únicamente para calcular la métrica. Los modelos se ajustan con **todas** las manzanas. Davies-Bouldin (más bajo mejor) y Calinski-Harabasz (más alto mejor) usan todas las asignadas. En DBSCAN se excluye el ruido de las métricas: revisar siempre cobertura, tamaño del grupo mayor y porcentaje sin asignar. Con un solo grupo, Silhouette queda vacío, no cero.
- Un Silhouette alto con un único grupo dominante y un grupo diminuto no demuestra tres perfiles útiles. El ARI respecto a K-Means mide concordancia, no exactitud ni validación externa.
- Tiempo de ajuste: una ejecución, no un promedio; excluye lectura, métricas, gráficos y exportación. Ward incluye construcción del árbol más el corte, por lo que **no deben sumarse las filas de Ward**; la preparación de eps de DBSCAN queda separada.

Documentación: [DBSCAN](https://scikit-learn.org/1.8/modules/generated/sklearn.cluster.DBSCAN.html), [Ward](https://scikit-learn.org/1.8/modules/generated/sklearn.cluster.AgglomerativeClustering.html), [Silhouette](https://scikit-learn.org/1.8/modules/generated/sklearn.metrics.silhouette_score.html).
