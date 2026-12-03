# Análisis y Predicción de Resultados en la English Premier League (EPL)

## Objetivo general

Realizar un análisis exploratorio, estadístico y predictivo sobre el historial de la **English Premier League (EPL)** (temporadas `2000/01` a `2024/25`, con 9,380 partidos y 46 clubes), con el propósito de identificar las variables de rendimiento que determinan la jerarquía competitiva de los equipos, construir criterios objetivos de clasificación (mediante índices históricos penalizados y aprendizaje no supervisado) y modelar las probabilidades de resultado —incluyendo la ocurrencia de **sorpresas deportivas**— mediante ingeniería de características temporales y modelos probabilísticos y de aprendizaje automático.

---

## Objetivos específicos

1. **Auditar y estructurar** el dataset histórico de la English Premier League (`epl_final.csv`) junto con sus vistas derivadas por club y por temporada (`equipos_historico.csv`, `equipos_por_temporada.csv`, `team_data.csv`).
2. **Analizar las estadísticas de rendimiento y producción ofensiva** a lo largo de 25 temporadas (`goles_por_temporada_epl.csv`, `goles_historicos_equipos.csv`), evaluando la ventaja de localía, la distribución de resultados al descanso y tiempo completo, y las correlaciones entre volumen de tiro, precisión y goles.
3. **Definir criterios objetivos de jerarquía competitiva** mediante dos enfoques complementarios:
   - Un **Índice Histórico Penalizado** (`clasificacion_historica_epl.csv`) que pondera puntos por partido, longevidad, ausencias en primera división, títulos y clasificaciones al Top 4.
   - Una **segmentación dinámica por temporada** (`kMeans.csv`) mediante **K-Means ($k=2$)** y **PCA**, diferenciando campañas de élite frente a campañas de media/baja tabla.
4. **Desarrollar una herramienta interactiva de consulta histórica** (`06_HistorialPartidos_VS.ipynb`) para inspeccionar enfrentamientos directos (*Head-to-Head*) y rendimientos como local y visitante entre los 46 clubes.
5. **Construir variables predictivas sin fuga de datos (*data leakage*)** (`03_ingenieria_caracteristicas.ipynb`) incorporando el clúster de la temporada previa ($T-1$), ventanas móviles de los últimos 5 partidos (`rolling(5).mean().shift(1)`) y tasas expansivas de fuerza ofensiva y fragilidad defensiva.
6. **Estimar probabilidades de resultado mediante un modelo probabilístico de Poisson bivariado** (`ProbPoissonHome`, `ProbPoissonDraw`, `ProbPoissonAway`) sobre marcadores exactos $[0,8] \times [0,8]$, calibrándolo contra las frecuencias reales y preparándolo como entrada para el modelo de aprendizaje automático y la detección de sorpresas deportivas.

---

## Pregunta de investigación

> **¿Qué factores estadísticos permiten determinar objetivamente el nivel competitivo de un equipo de la Premier League y cómo pueden modelarse las probabilidades de un encuentro para cuantificar la ocurrencia de una sorpresa deportiva?**

---

## Arquitectura de Código y Datasets del Proyecto

| Módulo / Archivo | Descripción técnica | Datasets generados / utilizados |
| :--- | :--- | :--- |
| `epl_final.csv` | Dataset maestro con 9,380 partidos, 22 variables y 0 valores nulos (`2000/01` a `2024/25`). | Fuente principal |
| `01_analisis_general.ipynb` | Auditoría de nulos, histogramas (Scott), conteos `HT`/`FT`, matriz de correlación de Pearson y agregados históricos. | `equipos_historico.csv`, `equipos_por_temporada.csv`, `team_data.csv` |
| `01_analisis_boxplot.ipynb` | Análisis univariado de dispersión y detección de valores atípicos (*outliers*) en 16 variables del partido. | `epl_final.csv` |
| `04_Promedio_goles.ipynb` | Evolución temporal del promedio de goles por temporada (2000–2025) y relación tiros a puerta vs. goles. | `goles_por_temporada_epl.csv`, `goles_historicos_equipos.csv` |
| `05_Clasificacion_Historica.ipynb` | Cálculo del `ScorePenalizado` y categorización histórica en *Grande*, *Mediano* y *Chico* ($P_{80}$ y $P_{40}$). | `clasificacion_historica_epl.csv` |
| `02_definicion_grandeza.ipynb` | Estandarización (`StandardScaler`), validación con método Elbow, clustering **K-Means ($k=2$)** y proyección **PCA (2D)**. | `kMeans.csv` |
| `03_ingenieria_caracteristicas.ipynb` | Desfase de clúster $T-1$, medias móviles de 5 encuentros, tasas expansivas de ataque/defensa y modelo **Poisson** (0–8 goles). | `epl_final.csv`, `kMeans.csv` |
| `06_HistorialPartidos_VS.ipynb` | Tablero interactivo con `ipywidgets` optimizado con tipos `category` para historial directo entre equipos. | `epl_final.csv` |

---

## Metodología ejecutada

1. **Obtención y auditoría de datos:** Carga de `epl_final.csv` (9,380 encuentros, 22 columnas, 46 equipos) verificando integridad completa (0% de datos faltantes).
2. **Limpieza y transformación estructural:** Normalización de fechas (`MatchDate`), creación de vistas simétricas por equipo (`Home`/`Away`) y agregación por club y campaña (500 registros equipo-temporada).
3. **Análisis exploratorio de datos (EDA):** Evaluación de distribuciones mediante histogramas y boxplots, análisis de ventaja de localía (`45.83%` victorias locales) y correlación lineal entre disparos a puerta y goles ($r = 0.438$ local, $r = 0.457$ visita).
4. **Identificación de variables relevantes:** Selección de métricas de eficacia ofensiva (`goalsPerGame`, `shotsPerGame`, `shotAccuracy`, `conversionRate`), rendimiento al descanso (`htWinsPercentage`) y disciplina (`foulsPerGame`, `disciplineIndex`).
5. **Clasificación de clubes por nivel competitivo:** Implementación del ranking histórico penalizado (`8 Grandes`, `16 Medianos`, `16 Chicos`) y del modelo no supervisado K-Means ($k=2$, varianza acumulada PCA de `68.91%`).
6. **Análisis estadístico de enfrentamientos:** Consulta parametrizada de historiales directos en casa y fuera mediante `06_HistorialPartidos_VS.ipynb`.
7. **Ingeniería de características temporales:** Construcción de ventanas móviles de 5 partidos con desplazamiento temporal (`shift(1)`) y asignación de jerarquía previa $T-1$ (`homePrevCluster`, `awayPrevCluster`) sobre 9,000 partidos (`2001/02`–`2024/25`).
8. **Modelado probabilístico de Poisson y preparación predictiva:** Cálculo de tasas esperadas $\lambda_{\text{home}}$ y $\lambda_{\text{away}}$, matriz de marcadores exactos $[0,8]\times[0,8]$ y probabilidades calibradas `ProbPoissonHome`, `ProbPoissonDraw` y `ProbPoissonAway` para alimentar el clasificador de aprendizaje automático y la detección de sorpresas.

---

## Resultados alcanzados

- **Efecto de localía y medio tiempo:** El equipo local gana el **45.83%** de los encuentros, frente al **29.51%** de victorias visitantes y **24.66%** de empates. Al medio tiempo predomina la igualdad (**40.94%** empates).
- **Tendencia goleadora:** Se registraron **25,495 goles** (promedio de **2.718 goles/partido**), alcanzando su máximo histórico en la temporada `2023/24` (**3.28 goles/partido**) y su mínimo en `2006/07` (**2.45 goles/partido**).
- **Jerarquía histórica objetiva:** El índice `ScorePenalizado` identifica 8 clubes en el estrato *Grande* ($P_{80} \ge 37.29$): Manchester United (`141.75`), Manchester City (`139.36`), Chelsea (`123.36`), Arsenal (`103.40`), Liverpool (`97.33`), Tottenham (`60.27`), Everton (`45.91`) y Newcastle (`45.04`).
- **Separación por K-Means y PCA:** El **Clúster 1 (Élite, 160 campañas)** promedia **56.1%** de victorias, **1.864** goles/partido y **14.583** tiros/partido, mientras que el **Clúster 0 (340 campañas)** promedia **29.0%** de victorias, **1.121** goles/partido y **11.091** tiros/partido.
- **Calibración probabilística:** Las probabilidades de victoria local estimadas mediante Poisson (`ProbPoissonHome`) muestran alineación monotónica con las frecuencias empíricas de victoria en los rangos evaluados.

