import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
import requests
from scipy.stats import poisson
import xgboost as xgb


MAPEO_EQUIPOS_API = {
    "Arsenal FC": "Arsenal",
    "Aston Villa FC": "Aston Villa",
    "AFC Bournemouth": "Bournemouth",
    "Brentford FC": "Brentford",
    "Brighton & Hove Albion FC": "Brighton",
    "Burnley FC": "Burnley",
    "Chelsea FC": "Chelsea",
    "Crystal Palace FC": "Crystal Palace",
    "Everton FC": "Everton",
    "Fulham FC": "Fulham",
    "Ipswich Town FC": "Ipswich",
    "Leeds United FC": "Leeds",
    "Leicester City FC": "Leicester",
    "Liverpool FC": "Liverpool",
    "Luton Town FC": "Luton",
    "Manchester City FC": "Man City",
    "Manchester United FC": "Man United",
    "Newcastle United FC": "Newcastle",
    "Norwich City FC": "Norwich",
    "Nottingham Forest FC": "Nott'm Forest",
    "Sheffield United FC": "Sheffield United",
    "Southampton FC": "Southampton",
    "Sunderland AFC": "Sunderland",
    "Tottenham Hotspur FC": "Tottenham",
    "Watford FC": "Watford",
    "West Bromwich Albion FC": "West Brom",
    "West Ham United FC": "West Ham",
    "Wolverhampton Wanderers FC": "Wolves",
}


class MatchPredictor:
    def __init__(self, default_threshold: float = 0.35, base_dir: str | Path | None = None):
        self.default_threshold = default_threshold
        self.base_dir = Path(base_dir) if base_dir else Path(__file__).resolve().parents[1]

        ruta_modelo = self.base_dir / "modelos" / "xgb_upset_model.json"
        ruta_features = self.base_dir / "modelos" / "model_features.json"

        self.modelo = xgb.XGBClassifier()
        self.modelo.load_model(str(ruta_modelo))

        with open(ruta_features, "r", encoding="utf-8") as f:
            self.model_features = json.load(f)

        self.df_historico = self._cargar_csv("epl_features_poisson.csv")
        self.df_palmares = self._cargar_csv("palmares_por_temporada.csv")

    def _cargar_csv(self, nombre_archivo: str) -> pd.DataFrame:
        posibles_rutas = [
            self.base_dir / nombre_archivo,
            self.base_dir.parent / nombre_archivo,
            self.base_dir.parent / "Dataset" / nombre_archivo,
            self.base_dir / "Dataset" / nombre_archivo,
        ]
        for ruta in posibles_rutas:
            if ruta.exists():
                return pd.read_csv(ruta)
        return pd.DataFrame()

    def _normalizar_equipo(self, team_obj: dict) -> str:
        nombre = team_obj.get("name", "")
        if nombre in MAPEO_EQUIPOS_API:
            return MAPEO_EQUIPOS_API[nombre]
        corto = team_obj.get("shortName", "")
        if corto in MAPEO_EQUIPOS_API.values():
            return corto
        return nombre.replace(" FC", "").replace(" AFC", "").strip()

    def get_teams(self) -> list[str]:
        if not self.df_historico.empty and "HomeTeam" in self.df_historico.columns:
            equipos = sorted(self.df_historico["HomeTeam"].dropna().unique().tolist())
            if equipos:
                return equipos
        return sorted(MAPEO_EQUIPOS_API.values())

    def _obtener_datos_api(self, api_key: str) -> dict:
        headers = {"X-Auth-Token": api_key}
        base_url = "https://api.football-data.org/v4/competitions/PL"

        resp_standings = requests.get(f"{base_url}/standings", headers=headers, timeout=10)
        resp_standings.raise_for_status()
        standings_data = resp_standings.json()

        resp_matches = requests.get(f"{base_url}/matches?status=FINISHED", headers=headers, timeout=10)
        resp_matches.raise_for_status()
        matches_data = resp_matches.json()

        tablas = {s["type"]: s["table"] for s in standings_data.get("standings", [])}
        return {
            "total": tablas.get("TOTAL", []),
            "matches": matches_data.get("matches", []),
        }

    def _racha_reciente_api(self, matches: list, equipo: str, n: int = 5) -> dict:
        historial = []
        for m in matches:
            h = self._normalizar_equipo(m["homeTeam"])
            a = self._normalizar_equipo(m["awayTeam"])
            gh = m["score"]["fullTime"]["home"]
            ga = m["score"]["fullTime"]["away"]

            if gh is None or ga is None:
                continue

            if h == equipo:
                pts = 3 if gh > ga else (1 if gh == ga else 0)
                historial.append((pts, gh, ga))
            elif a == equipo:
                pts = 3 if ga > gh else (1 if ga == gh else 0)
                historial.append((pts, ga, gh))

        ultimos = historial[-n:] if historial else [(1.2, 1.2, 1.2)]
        return {
            "pts": float(np.mean([x[0] for x in ultimos])),
            "gf": float(np.mean([x[1] for x in ultimos])),
            "gc": float(np.mean([x[2] for x in ultimos])),
        }

    def _poisson_desde_api(self, home_team: str, away_team: str, datos_api: dict) -> dict:
        total_table = {
            self._normalizar_equipo(r["team"]): r
            for r in datos_api["total"]
        }

        # Calcular rendimiento HOME y AWAY directamente desde los partidos jugados
        home_stats = {}
        away_stats = {}
        total_goles_h = 0
        total_goles_a = 0
        total_partidos = 0

        for m in datos_api["matches"]:
            gh = m["score"]["fullTime"]["home"]
            ga = m["score"]["fullTime"]["away"]
            if gh is None or ga is None:
                continue

            h = self._normalizar_equipo(m["homeTeam"])
            a = self._normalizar_equipo(m["awayTeam"])

            home_stats.setdefault(h, {"pj": 0, "gf": 0, "ga": 0})
            away_stats.setdefault(a, {"pj": 0, "gf": 0, "ga": 0})

            home_stats[h]["pj"] += 1
            home_stats[h]["gf"] += gh
            home_stats[h]["ga"] += ga

            away_stats[a]["pj"] += 1
            away_stats[a]["gf"] += ga
            away_stats[a]["ga"] += gh

            total_goles_h += gh
            total_goles_a += ga
            total_partidos += 1

        equipos_activos = set(total_table.keys()) | set(home_stats.keys()) | set(away_stats.keys())
        if home_team not in equipos_activos or away_team not in equipos_activos:
            disponibles = ", ".join(sorted(equipos_activos))
            raise ValueError(
                f"'{home_team}' o '{away_team}' no está en la Premier League actual ({disponibles})."
            )

        media_goles_local = max(total_goles_h / max(total_partidos, 1), 1.15)
        media_goles_visita = max(total_goles_a / max(total_partidos, 1), 0.95)

        h_row = home_stats.get(home_team) or {
            "pj": max(total_table[home_team]["playedGames"], 1),
            "gf": total_table[home_team]["goalsFor"],
            "ga": total_table[home_team]["goalsAgainst"],
        }
        a_row = away_stats.get(away_team) or {
            "pj": max(total_table[away_team]["playedGames"], 1),
            "gf": total_table[away_team]["goalsFor"],
            "ga": total_table[away_team]["goalsAgainst"],
        }

        pj_h = max(h_row["pj"], 1)
        pj_a = max(a_row["pj"], 1)

        att_home = (h_row["gf"] / pj_h) / media_goles_local
        def_home = (h_row["ga"] / pj_h) / media_goles_visita

        att_away = (a_row["gf"] / pj_a) / media_goles_visita
        def_away = (a_row["ga"] / pj_a) / media_goles_local

        lambda_home = float(att_home * def_away * media_goles_local)
        lambda_away = float(att_away * def_home * media_goles_visita)

        probs_h = [poisson.pmf(i, lambda_home) for i in range(8)]
        probs_a = [poisson.pmf(j, lambda_away) for j in range(8)]
        matriz = np.outer(probs_h, probs_a)

        prob_home = float(np.sum(np.tril(matriz, -1)))
        prob_draw = float(np.sum(np.diag(matriz)))
        prob_away = float(np.sum(np.triu(matriz, 1)))

        ppg_home_total = (
            total_table[home_team]["points"] / max(total_table[home_team]["playedGames"], 1)
            if home_team in total_table
            else 1.4
        )
        ppg_away_total = (
            total_table[away_team]["points"] / max(total_table[away_team]["playedGames"], 1)
            if away_team in total_table
            else 1.2
        )

        return {
            "lambda_home": lambda_home,
            "lambda_away": lambda_away,
            "att_home": att_home,
            "def_home": def_home,
            "att_away": att_away,
            "def_away": def_away,
            "prob_home": prob_home,
            "prob_draw": prob_draw,
            "prob_away": prob_away,
            "ppg_home": ppg_home_total,
            "ppg_away": ppg_away_total,
        }

    def _poisson_desde_csv(self, home_team: str, away_team: str) -> tuple[dict, dict]:
        if self.df_historico.empty:
            raise FileNotFoundError("No se encontró epl_features_poisson.csv y no se proporcionó API Key.")

        ult_h = self.df_historico[self.df_historico["HomeTeam"] == home_team].tail(1)
        ult_a = self.df_historico[self.df_historico["AwayTeam"] == away_team].tail(1)

        if ult_h.empty or ult_a.empty:
            raise ValueError(f"No hay registros suficientes en el CSV para {home_team} o {away_team}.")

        row_h = ult_h.iloc[0].to_dict()
        row_a = ult_a.iloc[0].to_dict()

        combinada = {}
        for col in self.model_features:
            col_lower = col.lower()
            if "away" in col_lower or col_lower.startswith("a_"):
                combinada[col] = float(row_a.get(col, 0.0))
            else:
                combinada[col] = float(row_h.get(col, 0.0))

        media_h = float(self.df_historico["FullTimeHomeGoals"].mean()) if "FullTimeHomeGoals" in self.df_historico.columns else 1.50
        media_a = float(self.df_historico["FullTimeAwayGoals"].mean()) if "FullTimeAwayGoals" in self.df_historico.columns else 1.20

        lh = combinada.get("lambda_home", combinada.get("home_lambda", 1.45))
        la = combinada.get("lambda_away", combinada.get("away_lambda", 1.15))

        if lh > 3.2 and media_h > 0:
            lh = lh / media_h
        if la > 3.2 and media_a > 0:
            la = la / media_a

        probs_h = [poisson.pmf(i, lh) for i in range(8)]
        probs_a = [poisson.pmf(j, la) for j in range(8)]
        matriz = np.outer(probs_h, probs_a)

        stats = {
            "lambda_home": float(lh),
            "lambda_away": float(la),
            "prob_home": float(np.sum(np.tril(matriz, -1))),
            "prob_draw": float(np.sum(np.diag(matriz))),
            "prob_away": float(np.sum(np.triu(matriz, 1))),
            "ppg_home": float(row_h.get("home_ppg", row_h.get("HomePointsAvg", 1.4))),
            "ppg_away": float(row_a.get("away_ppg", row_a.get("AwayPointsAvg", 1.2))),
        }
        return stats, combinada

    def _determinar_favorito_underdog(self, home_team: str, away_team: str, stats: dict) -> tuple[str, str]:
        if not self.df_palmares.empty:
            col_equipo = next((c for c in self.df_palmares.columns if "team" in c.lower() or "equipo" in c.lower()), None)
            col_score = next((c for c in self.df_palmares.columns if "score" in c.lower() or "titulo" in c.lower() or "pts" in c.lower()), None)
            if col_equipo and col_score:
                s_h = self.df_palmares[self.df_palmares[col_equipo] == home_team][col_score].max()
                s_a = self.df_palmares[self.df_palmares[col_equipo] == away_team][col_score].max()
                if pd.notna(s_h) and pd.notna(s_a) and s_h != s_a:
                    return (home_team, away_team) if s_h > s_a else (away_team, home_team)

        if stats["prob_home"] >= stats["prob_away"]:
            return home_team, away_team
        return away_team, home_team

    def predict(
        self,
        home_team: str,
        away_team: str,
        threshold: float | None = None,
        api_key: str | None = None,
    ) -> dict:
        umbral = threshold if threshold is not None else self.default_threshold
        token = (api_key or "").strip() or os.getenv("FOOTBALL_DATA_API_KEY", "").strip()

        base_features = {}
        if not self.df_historico.empty:
            try:
                _, base_features = self._poisson_desde_csv(home_team, away_team)
            except ValueError:
                base_features = {}

        if token:
            datos_api = self._obtener_datos_api(token)
            stats = self._poisson_desde_api(home_team, away_team, datos_api)
            racha_h = self._racha_reciente_api(datos_api["matches"], home_team)
            racha_a = self._racha_reciente_api(datos_api["matches"], away_team)
            fuente = "API football-data.org (en vivo)"

            actualizaciones = {
                "lambda_home": stats["lambda_home"],
                "lambda_away": stats["lambda_away"],
                "home_lambda": stats["lambda_home"],
                "away_lambda": stats["lambda_away"],
                "prob_home": stats["prob_home"],
                "prob_draw": stats["prob_draw"],
                "prob_away": stats["prob_away"],
                "poisson_prob_home": stats["prob_home"],
                "poisson_prob_draw": stats["prob_draw"],
                "poisson_prob_away": stats["prob_away"],
                "att_home": stats["att_home"],
                "def_home": stats["def_home"],
                "att_away": stats["att_away"],
                "def_away": stats["def_away"],
                "home_att_strength": stats["att_home"],
                "home_def_strength": stats["def_home"],
                "away_att_strength": stats["att_away"],
                "away_def_strength": stats["def_away"],
                "home_pts_last5": racha_h["pts"],
                "away_pts_last5": racha_a["pts"],
                "home_gf_last5": racha_h["gf"],
                "away_gf_last5": racha_a["gf"],
                "home_ga_last5": racha_h["gc"],
                "away_ga_last5": racha_a["gc"],
                "diff_lambda": stats["lambda_home"] - stats["lambda_away"],
            }
            for k, v in actualizaciones.items():
                if k in base_features:
                    base_features[k] = float(v)
        else:
            stats, base_features = self._poisson_desde_csv(home_team, away_team)
            fuente = "Dataset local (epl_features_poisson.csv)"

        vector_final = {col: float(base_features.get(col, 0.0)) for col in self.model_features}
        X_pred = pd.DataFrame([vector_final])[self.model_features]

        upset_prob = float(self.modelo.predict_proba(X_pred)[0][1])
        favorito, underdog = self._determinar_favorito_underdog(home_team, away_team, stats)

        return {
            "home_team": home_team,
            "away_team": away_team,
            "favorite_team": favorito,
            "underdog_team": underdog,
            "upset_prob": upset_prob,
            "threshold": float(umbral),
            "is_upset_alert": bool(upset_prob >= umbral),
            "lambda_home": stats["lambda_home"],
            "lambda_away": stats["lambda_away"],
            "prob_home": stats["prob_home"],
            "prob_draw": stats["prob_draw"],
            "prob_away": stats["prob_away"],
            "features": vector_final,
            "data_source": fuente,
        }