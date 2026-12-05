import json
import math
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import xgboost as xgb

# Rutas resueltas dinámicamente desde .../aplicacion_de_prediccion/servicios/predictor.py
APP_DIR = Path(__file__).resolve().parent.parent      # .../aplicacion_de_prediccion
PROJECT_ROOT = APP_DIR.parent                       # .../Proyecto (eplML)

CSV_POISSON = PROJECT_ROOT / "Dataset" / "epl_features_poisson.csv"
CSV_PALMARES = PROJECT_ROOT / "Dataset" / "palmares_por_temporada.csv"
MODEL_PATH = APP_DIR / "modelos" / "xgb_upset_model.json"
FEATURES_PATH = APP_DIR / "modelos" / "model_features.json"


class MatchPredictor:
    """Servicio de carga de datos, cálculo Poisson y predicción XGBoost."""

    def __init__(self, default_threshold: float = 0.35) -> None:
        self.default_threshold = default_threshold
        self.df = self._load_data()

        with open(FEATURES_PATH, "r", encoding="utf-8") as f:
            self.feature_names: List[str] = json.load(f)

        self.model = xgb.XGBClassifier()
        self.model.load_model(str(MODEL_PATH))

    def _load_data(self) -> pd.DataFrame:
        df = pd.read_csv(CSV_POISSON, parse_dates=["MatchDate"])
        trophies = pd.read_csv(CSV_PALMARES)

        df = (
            df.merge(trophies, left_on=["Season", "HomeTeam"], right_on=["Season", "Team"], how="left")
              .rename(columns={
                  "CumTitulos": "homeCumTitles",
                  "CumTop4s": "homeCumTop4s",
                  "CumTemporadas": "homeCumSeasons",
              })
              .drop(columns=["Team"])
              .merge(trophies, left_on=["Season", "AwayTeam"], right_on=["Season", "Team"], how="left")
              .rename(columns={
                  "CumTitulos": "awayCumTitles",
                  "CumTop4s": "awayCumTop4s",
                  "CumTemporadas": "awayCumSeasons",
              })
              .drop(columns=["Team"])
        )

        trophy_cols = [
            "homeCumTitles", "homeCumTop4s", "homeCumSeasons",
            "awayCumTitles", "awayCumTop4s", "awayCumSeasons",
        ]
        df[trophy_cols] = df[trophy_cols].fillna(0).astype(int)
        return df.sort_values("MatchDate").reset_index(drop=True)

    def get_teams(self) -> List[str]:
        return sorted(set(self.df["HomeTeam"].unique()).union(set(self.df["AwayTeam"].unique())))

    def predict(self, home_team: str, away_team: str, threshold: float | None = None) -> Dict[str, Any]:
        umbral = threshold if threshold is not None else self.default_threshold

        last_home = self.df[self.df["HomeTeam"] == home_team].iloc[-1]
        last_away = self.df[self.df["AwayTeam"] == away_team].iloc[-1]
        last_global = self.df.iloc[-1]

        league_home_g = float(last_global["LeagueAvgHomeG"])
        league_away_g = float(last_global["LeagueAvgAwayG"])

        h_att, h_def = float(last_home["HomeAttackAvg"]), float(last_home["HomeDefenseAvg"])
        a_att, a_def = float(last_away["AwayAttackAvg"]), float(last_away["AwayDefenseAvg"])

        lambda_home = max(0.05, h_att * a_def * league_home_g)
        lambda_away = max(0.05, a_att * h_def * league_away_g)

        # Distribución bivariada de Poisson (1X2)
        p_h = np.array([math.exp(-lambda_home) * (lambda_home ** i) / math.factorial(i) for i in range(11)])
        p_a = np.array([math.exp(-lambda_away) * (lambda_away ** j) / math.factorial(j) for j in range(11)])
        matriz = np.outer(p_h, p_a)
        matriz /= matriz.sum()

        prob_home = float(np.tril(matriz, k=-1).sum())
        prob_draw = float(np.trace(matriz))
        prob_away = float(np.triu(matriz, k=1).sum())

        h_cluster, a_cluster = int(last_home["homePrevCluster"]), int(last_away["awayPrevCluster"])
        h_tit, a_tit = int(last_home["homeCumTitles"]), int(last_away["awayCumTitles"])
        h_top4, a_top4 = int(last_home["homeCumTop4s"]), int(last_away["awayCumTop4s"])
        h_seas, a_seas = int(last_home["homeCumSeasons"]), int(last_away["awayCumSeasons"])

        diff_tit = h_tit - a_tit
        diff_top4 = h_top4 - a_top4
        diff_seas = h_seas - a_seas
        delta_lambda = lambda_home - lambda_away

        if h_cluster != a_cluster:
            is_underdog_home = 1 if h_cluster < a_cluster else 0
        elif diff_top4 != 0:
            is_underdog_home = 1 if diff_top4 < 0 else 0
        else:
            is_underdog_home = 1 if prob_home < prob_away else 0

        if is_underdog_home == 1:
            underdog_team, favorite_team = home_team, away_team
            prob_underdog = prob_home
            lambda_ud_diff = lambda_home - lambda_away
            roll_pts_ud_diff = float(last_home["HomeRollPoints"] - last_away["AwayRollPoints"])
        else:
            underdog_team, favorite_team = away_team, home_team
            prob_underdog = prob_away
            lambda_ud_diff = lambda_away - lambda_home
            roll_pts_ud_diff = float(last_away["AwayRollPoints"] - last_home["HomeRollPoints"])

        features_dict = {
            "homePrevCluster": h_cluster,
            "awayPrevCluster": a_cluster,
            "HomeRollPoints": float(last_home["HomeRollPoints"]),
            "HomeRollGoalsFor": float(last_home["HomeRollGoalsFor"]),
            "HomeRollGoalsAgainst": float(last_home["HomeRollGoalsAgainst"]),
            "HomeRollShotsT": float(last_home["HomeRollShotsT"]),
            "AwayRollPoints": float(last_away["AwayRollPoints"]),
            "AwayRollGoalsFor": float(last_away["AwayRollGoalsFor"]),
            "AwayRollGoalsAgainst": float(last_away["AwayRollGoalsAgainst"]),
            "AwayRollShotsT": float(last_away["AwayRollShotsT"]),
            "LeagueAvgHomeG": league_home_g,
            "LeagueAvgAwayG": league_away_g,
            "HomeAttackAvg": h_att,
            "HomeDefenseAvg": h_def,
            "AwayAttackAvg": a_att,
            "AwayDefenseAvg": a_def,
            "lambdaHome": lambda_home,
            "lambdaAway": lambda_away,
            "ProbPoissonHome": prob_home,
            "ProbPoissonDraw": prob_draw,
            "ProbPoissonAway": prob_away,
            "homeCumTitles": h_tit,
            "homeCumTop4s": h_top4,
            "homeCumSeasons": h_seas,
            "awayCumTitles": a_tit,
            "awayCumTop4s": a_top4,
            "awayCumSeasons": a_seas,
            "diffCumTitles": diff_tit,
            "diffCumTop4s": diff_top4,
            "diffCumSeasons": diff_seas,
            "deltaLambda": delta_lambda,
            "isUnderdogHome": is_underdog_home,
            "probUnderdog": prob_underdog,
            "lambdaUnderdogDiff": lambda_ud_diff,
            "rollPointsUnderdogDiff": roll_pts_ud_diff,
        }

        X = pd.DataFrame([[features_dict[col] for col in self.feature_names]], columns=self.feature_names)
        upset_prob = float(self.model.predict_proba(X)[0][1])

        return {
            "home_team": home_team,
            "away_team": away_team,
            "underdog_team": underdog_team,
            "favorite_team": favorite_team,
            "upset_prob": upset_prob,
            "is_upset_alert": upset_prob >= umbral,
            "threshold": umbral,
            "lambda_home": lambda_home,
            "lambda_away": lambda_away,
            "prob_home": prob_home,
            "prob_draw": prob_draw,
            "prob_away": prob_away,
            "features": features_dict,
        }