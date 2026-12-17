---
title: ALLOUSH AI Trading Vision
emoji: 📈
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
---

# ALLOUSH AI Trading Vision

Arabic-first, mobile-friendly visual chart analysis prototype.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy to Hugging Face Spaces
1. Create a new Space at https://huggingface.co/new-space
2. Select **Docker** as the SDK.
3. Upload `app.py`, `requirements.txt`, `Dockerfile`, and this README.
4. Wait for the build, then open the Space URL in Android Chrome.

## Important limitations
This is a prototype using computer vision heuristics to detect common red/green chart marks. It does not connect to Olymp Trade, does not access private platform data, and does not predict future prices reliably. The displayed pattern-strength score is not a win probability. Always validate with out-of-sample historical data and paper trading before considering real-money use.
