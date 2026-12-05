import os
import sys
from pathlib import Path

import gradio as gr
import pandas as pd

# Permite importar 'servicios.predictor' sin importar desde qué carpeta se ejecute app.py
BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from servicios.predictor import MatchPredictor

predictor = MatchPredictor(default_threshold=0.35)
EQUIPOS = predictor.get_teams()


def ejecutar_prediccion(
    home_team: str,
    away_team: str,
    umbral: float,
    api_token: str,
    usar_api: bool,
):
    if home_team == away_team:
        raise gr.Error("El equipo local y el visitante deben ser distintos.")

    token_limpio = (api_token or "").strip() or os.getenv("FOOTBALL_DATA_API_KEY", "").strip()
    if usar_api and not token_limpio:
        raise gr.Error("Ingresa tu API Token de football-data.org o desactiva la casilla 'Usar API en vivo'.")

    try:
        res = predictor.predict(
            home_team,
            away_team,
            threshold=umbral,
            api_key=token_limpio if usar_api else None,
        )
    except Exception as e:
        raise gr.Error(f"Error al predecir: {e}")

    alerta = "🚨 ALERTA DE BATACAZO" if res["is_upset_alert"] else "✅ PARTIDO NORMAL (SIN ALERTA)"
    fuente = res.get("data_source", "API football-data.org" if usar_api else "Dataset local")

    resumen = f"""
### {alerta}
- **Fuente de datos:** `{fuente}`
- **Partido:** **{res['home_team']}** (Local) vs **{res['away_team']}** (Visita)
- **Underdog:** **{res['underdog_team']}** | **Favorito:** **{res['favorite_team']}**
- **Probabilidad de batacazo (XGBoost):** **`{res['upset_prob'] * 100:.2f}%`** (Umbral: `{res['threshold'] * 100:.0f}%`)
- **Goles esperados (Poisson):** Local `{res['lambda_home']:.2f}` — Visita `{res['lambda_away']:.2f}`
- **Probabilidades 1X2 (Poisson):** Local `{res['prob_home'] * 100:.1f}%` | Empate `{res['prob_draw'] * 100:.1f}%` | Visita `{res['prob_away'] * 100:.1f}%`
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
        tb_token = gr.Textbox(
            label="API Token (football-data.org)",
            placeholder="Pega tu token aquí (opcional si ya exportaste FOOTBALL_DATA_API_KEY)",
            type="password",
            scale=3,
        )
        chk_api = gr.Checkbox(
            label="Usar API en vivo",
            value=True,
            scale=1,
        )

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

    btn.click(
        ejecutar_prediccion,
        inputs=[dd_home, dd_away, sl_umbral, tb_token, chk_api],
        outputs=[out_md, out_tbl],
    )

if __name__ == "__main__":
    demo.launch()