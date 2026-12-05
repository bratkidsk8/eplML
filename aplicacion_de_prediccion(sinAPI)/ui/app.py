import sys
from pathlib import Path

import gradio as gr
import pandas as pd

# Permite importar 'servicios.predictor' sin importar desde qué carpeta se ejecute app.py
APP_DIR = Path(__file__).resolve().parent.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from servicios.predictor import MatchPredictor

predictor = MatchPredictor(default_threshold=0.35)
EQUIPOS = predictor.get_teams()


def ejecutar_prediccion(home_team: str, away_team: str, umbral: float):
    if home_team == away_team:
        raise gr.Error("El equipo local y el visitante deben ser distintos.")

    res = predictor.predict(home_team, away_team, threshold=umbral)
    alerta = "🚨 ALERTA DE BATACAZO" if res["is_upset_alert"] else "✅ PARTIDO NORMAL (SIN ALERTA)"

    resumen = f"""
### {alerta}
* **Partido:** **{res['home_team']}** (Local) vs **{res['away_team']}** (Visita)
* **Underdog:** **{res['underdog_team']}** | **Favorito:** **{res['favorite_team']}**
* **Probabilidad de batacazo (XGBoost):** **`{res['upset_prob'] * 100:.2f}%`** (Umbral: `{res['threshold'] * 100:.0f}%`)
* **Goles esperados (Poisson):** Local `{res['lambda_home']:.2f}` — Visita `{res['lambda_away']:.2f}`
* **Probabilidades 1X2 (Poisson):** Local `{res['prob_home'] * 100:.1f}%` | Empate `{res['prob_draw'] * 100:.1f}%` | Visita `{res['prob_away'] * 100:.1f}%`
"""

    df_features = pd.DataFrame(
        [
            {"Feature": k, "Valor": round(v, 4) if isinstance(v, float) else v}
            for k, v in res["features"].items()
        ]
    )
    return resumen, df_features


with gr.Blocks(title="EPL Surprise Predictor") as demo:
    gr.Markdown("# ⚽ EPL Surprise Predictor — Análisis de Batacazos")

    with gr.Row():
        dd_home = gr.Dropdown(
            choices=EQUIPOS,
            value="Brentford" if "Brentford" in EQUIPOS else EQUIPOS[0],
            label="Equipo Local",
        )
        dd_away = gr.Dropdown(
            choices=EQUIPOS,
            value="Man City" if "Man City" in EQUIPOS else EQUIPOS[1],
            label="Equipo Visitante",
        )
        sl_umbral = gr.Slider(0.10, 0.80, value=0.35, step=0.05, label="Umbral de Batacazo")

    btn = gr.Button("Predecir", variant="primary")
    out_md = gr.Markdown()
    out_tbl = gr.Dataframe(label="35 Features evaluadas")

    btn.click(ejecutar_prediccion, inputs=[dd_home, dd_away, sl_umbral], outputs=[out_md, out_tbl])

if __name__ == "__main__":
    demo.launch()