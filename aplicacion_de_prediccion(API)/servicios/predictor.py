import json
import math
import os
from pathlib import Path
import numpy as np
import pandas as pd
import requests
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
            self.model_features: list[str] = json.load(f)

        self.df_historico = self._cargar_csv("epl_features_poisson.csv", parse_dates=["MatchDate"])
        if not self.df_historico.empty and "MatchDate" in self.df_historico.columns:
            self.df_historico = self.df_historico.sort_values("MatchDate").reset_index(drop=True)

        self.df_palmares = self._cargar_csv("palmares_por_temporada.csv")
        if not self.df_palmares.empty and "Season" in self.df_palmares.columns:
            self.df_palmares = self.df_palmares.sort_values("Season").reset_index(drop=True)

    def _cargar_csv(self, nombre_archivo: str, parse_dates: list[str] | None = None) -> pd.DataFrame:
        posibles_rutas = [
            self.base_dir / nombre_archivo,
            self.base_dir.parent / nombre_archivo,
            self.base_dir.parent / "Dataset" / nombre_archivo,
            self.base_dir / "Dataset" / nombre_archivo,
        ]
        for ruta in posibles_rutas:
            if ruta.exists():
                return pd.read_csv(ruta, parse_dates=parse_dates)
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
        equipos = set(MAPEO_EQUIPOS_API.values())
        if not self.df_historico.empty and "HomeTeam" in self.df_historico.columns:
            equipos.update(self.df_historico["HomeTeam"].dropna().unique().tolist())
            equipos.update(self.df_historico["AwayTeam"].dropna().unique().tolist())
        return sorted(equipos)

    @staticmethod
    def _calcular_1x2_poisson(lambda_home: float, lambda_away: float) -> tuple[float, float, float]:
        p_h = np.array([math.exp(-lambda_home) * (lambda_home ** i) / math.factorial(i) for i in range(11)])
        p_a = np.array([math.exp(-lambda_away) * (lambda_away ** j) / math.factorial(j) for j in range(11)])
        matriz = np.outer(p_h, p_a)
        matriz /= matriz.sum()

        prob_home = float(np.tril(matriz, k=-1).sum())
        prob_draw = float(np.trace(matriz))
        prob_away = float(np.triu(matriz, k=1).sum())
        return prob_home, prob_draw, prob_away

    def _obtener_palmares_equipo(self, equipo: str) -> tuple[int, int, int]:
        if self.df_palmares.empty:
            return 0, 0, 0
        filas = self.df_palmares[self.df_palmares["Team"] == equipo]
        if filas.empty:
            return 0, 0, 0
        ult = filas.iloc[-1]
        return (
            int(ult.get("CumTitulos", 0)),
            int(ult.get("CumTop4s", 0)),
            int(ult.get("CumTemporadas", 0)),
        )

    def _obtener_cluster_y_tiros_historicos(self, equipo: str) -> tuple[int, float, float]:
        """Obtiene el último clúster K-Means (0 por defecto si es recién ascendido) y tiros a puerta."""
        if self.df_historico.empty:
            return 0, 4.5, 4.0

        h_rows = self.df_historico[self.df_historico["HomeTeam"] == equipo]
        a_rows = self.df_historico[self.df_historico["AwayTeam"] == equipo]

        cluster = 0
        if not h_rows.empty:
            cluster = int(h_rows.iloc[-1]["homePrevCluster"])
        elif not a_rows.empty:
            cluster = int(a_rows.iloc[-1]["awayPrevCluster"])

        home_shots_t = float(h_rows.iloc[-1]["HomeRollShotsT"]) if not h_rows.empty else 4.5
        away_shots_t = float(a_rows.iloc[-1]["AwayRollShotsT"]) if not a_rows.empty else 4.0
        return cluster, home_shots_t, away_shots_t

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

    def _metricas_desde_api(self, home_team: str, away_team: str, datos_api: dict) -> dict:
        total_table = {
            self._normalizar_equipo(r["team"]): r
            for r in datos_api["total"]
        }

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

        league_home_g = max(total_goles_h / max(total_partidos, 1), 1.15)
        league_away_g = max(total_goles_a / max(total_partidos, 1), 0.95)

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

        # Promedios brutos de goles por partido (misma escala que epl_features_poisson.csv)
        h_att_avg = h_row["gf"] / pj_h
        h_def_avg = h_row["ga"] / pj_h
        a_att_avg = a_row["gf"] / pj_a
        a_def_avg = a_row["ga"] / pj_a

        lambda_home = max(0.05, (h_att_avg * a_def_avg) / league_home_g)
        lambda_away = max(0.05, (a_att_avg * h_def_avg) / league_away_g)
        prob_home, prob_draw, prob_away = self._calcular_1x2_poisson(lambda_home, lambda_away)

        racha_h = self._racha_reciente_api(datos_api["matches"], home_team)
        racha_a = self._racha_reciente_api(datos_api["matches"], away_team)
        h_cluster, h_shots_t, _ = self._obtener_cluster_y_tiros_historicos(home_team)
        a_cluster, _, a_shots_t = self._obtener_cluster_y_tiros_historicos(away_team)

        return {
            "homePrevCluster": h_cluster,
            "awayPrevCluster": a_cluster,
            "HomeRollPoints": racha_h["pts"],
            "HomeRollGoalsFor": racha_h["gf"],
            "HomeRollGoalsAgainst": racha_h["gc"],
            "HomeRollShotsT": h_shots_t,
            "AwayRollPoints": racha_a["pts"],
            "AwayRollGoalsFor": racha_a["gf"],
            "AwayRollGoalsAgainst": racha_a["gc"],
            "AwayRollShotsT": a_shots_t,
            "LeagueAvgHomeG": float(league_home_g),
            "LeagueAvgAwayG": float(league_away_g),
            "HomeAttackAvg": float(h_att_avg),
            "HomeDefenseAvg": float(h_def_avg),
            "AwayAttackAvg": float(a_att_avg),
            "AwayDefenseAvg": float(a_def_avg),
            "lambdaHome": float(lambda_home),
            "lambdaAway": float(lambda_away),
            "ProbPoissonHome": prob_home,
            "ProbPoissonDraw": prob_draw,
            "ProbPoissonAway": prob_away,
        }

    def _metricas_desde_csv(self, home_team: str, away_team: str) -> dict:
        if self.df_historico.empty:
            raise FileNotFoundError("No se encontró epl_features_poisson.csv y no se proporcionó API Key.")

        ult_h = self.df_historico[self.df_historico["HomeTeam"] == home_team]
        ult_a = self.df_historico[self.df_historico["AwayTeam"] == away_team]

        if ult_h.empty or ult_a.empty:
            raise ValueError(f"No hay registros suficientes en el CSV para {home_team} o {away_team}.")

        row_h = ult_h.iloc[-1]
        row_a = ult_a.iloc[-1]
        row_global = self.df_historico.iloc[-1]

        league_home_g = float(row_global["LeagueAvgHomeG"])
        league_away_g = float(row_global["LeagueAvgAwayG"])

        h_att_avg = float(row_h["HomeAttackAvg"])
        h_def_avg = float(row_h["HomeDefenseAvg"])
        a_att_avg = float(row_a["AwayAttackAvg"])
        a_def_avg = float(row_a["AwayDefenseAvg"])

        lambda_home = max(0.05, (h_att_avg * a_def_avg) / league_home_g)
        lambda_away = max(0.05, (a_att_avg * h_def_avg) / league_away_g)
        prob_home, prob_draw, prob_away = self._calcular_1x2_poisson(lambda_home, lambda_away)

        return {
            "homePrevCluster": int(row_h["homePrevCluster"]),
            "awayPrevCluster": int(row_a["awayPrevCluster"]),
            "HomeRollPoints": float(row_h["HomeRollPoints"]),
            "HomeRollGoalsFor": float(row_h["HomeRollGoalsFor"]),
            "HomeRollGoalsAgainst": float(row_h["HomeRollGoalsAgainst"]),
            "HomeRollShotsT": float(row_h["HomeRollShotsT"]),
            "AwayRollPoints": float(row_a["AwayRollPoints"]),
            "AwayRollGoalsFor": float(row_a["AwayRollGoalsFor"]),
            "AwayRollGoalsAgainst": float(row_a["AwayRollGoalsAgainst"]),
            "AwayRollShotsT": float(row_a["AwayRollShotsT"]),
            "LeagueAvgHomeG": league_home_g,
            "LeagueAvgAwayG": league_away_g,
            "HomeAttackAvg": h_att_avg,
            "HomeDefenseAvg": h_def_avg,
            "AwayAttackAvg": a_att_avg,
            "AwayDefenseAvg": a_def_avg,
            "lambdaHome": float(lambda_home),
            "lambdaAway": float(lambda_away),
            "ProbPoissonHome": prob_home,
            "ProbPoissonDraw": prob_draw,
            "ProbPoissonAway": prob_away,
        }

    def predict(
        self,
        home_team: str,
        away_team: str,
        threshold: float | None = None,
        api_key: str | None = None,
    ) -> dict:
        umbral = threshold if threshold is not None else self.default_threshold
        token = (api_key or "").strip() or os.getenv("FOOTBALL_DATA_API_KEY", "").strip()

        if token:
            datos_api = self._obtener_datos_api(token)
            base = self._metricas_desde_api(home_team, away_team, datos_api)
            fuente = "API football-data.org (en vivo)"
        else:
            base = self._metricas_desde_csv(home_team, away_team)
            fuente = "Dataset local (epl_features_poisson.csv)"

        # Historial acumulado de palmarés para ambos equipos
        h_tit, h_top4, h_seas = self._obtener_palmares_equipo(home_team)
        a_tit, a_top4, a_seas = self._obtener_palmares_equipo(away_team)

        diff_tit = h_tit - a_tit
        diff_top4 = h_top4 - a_top4
        diff_seas = h_seas - a_seas
        delta_lambda = base["lambdaHome"] - base["lambdaAway"]

        # Identificación consistente de Underdog y Favorito
        h_cluster = base["homePrevCluster"]
        a_cluster = base["awayPrevCluster"]

        if h_cluster != a_cluster:
            is_underdog_home = 1 if h_cluster < a_cluster else 0
        elif diff_top4 != 0:
            is_underdog_home = 1 if diff_top4 < 0 else 0
        else:
            is_underdog_home = 1 if base["ProbPoissonHome"] < base["ProbPoissonAway"] else 0

        if is_underdog_home == 1:
            underdog_team, favorite_team = home_team, away_team
            prob_underdog = base["ProbPoissonHome"]
            lambda_ud_diff = base["lambdaHome"] - base["lambdaAway"]
            roll_pts_ud_diff = base["HomeRollPoints"] - base["AwayRollPoints"]
        else:
            underdog_team, favorite_team = away_team, home_team
            prob_underdog = base["ProbPoissonAway"]
            lambda_ud_diff = base["lambdaAway"] - base["lambdaHome"]
            roll_pts_ud_diff = base["AwayRollPoints"] - base["HomeRollPoints"]

        features_dict = {
            **base,
            "homeCumTitles": h_tit,
            "homeCumTop4s": h_top4,
            "homeCumSeasons": h_seas,
            "awayCumTitles": a_tit,
            "awayCumTop4s": a_top4,
            "awayCumSeasons": a_seas,
            "diffCumTitles": diff_tit,
            "diffCumTop4s": diff_top4,
            "diffCumSeasons": diff_seas,
            "deltaLambda": float(delta_lambda),
            "isUnderdogHome": int(is_underdog_home),
            "probUnderdog": float(prob_underdog),
            "lambdaUnderdogDiff": float(lambda_ud_diff),
            "rollPointsUnderdogDiff": float(roll_pts_ud_diff),
        }

        vector_final = {col: features_dict[col] for col in self.model_features}
        X_pred = pd.DataFrame([vector_final])[self.model_features]
        upset_prob = float(self.modelo.predict_proba(X_pred)[0][1])

        return {
            "home_team": home_team,
            "away_team": away_team,
            "favorite_team": favorite_team,
            "underdog_team": underdog_team,
            "upset_prob": upset_prob,
            "threshold": float(umbral),
            "is_upset_alert": bool(upset_prob >= umbral),
            "lambda_home": base["lambdaHome"],
            "lambda_away": base["lambdaAway"],
            "prob_home": base["ProbPoissonHome"],
            "prob_draw": base["ProbPoissonDraw"],
            "prob_away": base["ProbPoissonAway"],
            "features": vector_final,
            "data_source": fuente,
        }