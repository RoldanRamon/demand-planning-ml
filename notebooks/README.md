# Kaggle notebook

`m5_demand_planning.ipynb` is a self-contained Kaggle version of this project —
same analysis and numbers as the pipeline in `../src/`, rendered with static
charts (the interactive Streamlit dashboard doesn't run on Kaggle).

It auto-detects its data location: on Kaggle it reads from
`/kaggle/input/m5-forecasting-accuracy/`; locally it falls back to `../data/`.

## Option A — upload through the Kaggle website (simplest)

1. Go to <https://www.kaggle.com/code> → **New Notebook** → **File → Import Notebook**.
2. Upload `m5_demand_planning.ipynb`.
3. In the right-hand panel: **Add Data** → search *"M5 Forecasting - Accuracy"*
   → add the competition dataset (this mounts it at `/kaggle/input/...`).
4. **Run All**, then **Save Version**. Keep it **private** first, review it, and
   only then set it public (Settings → Sharing).

## Option B — publish via the Kaggle API

Requires the classic Kaggle credentials (`~/.kaggle/kaggle.json` with
`username` + `key`). The newer `KGAT_...` access-token format used for
`kagglehub` downloads is **not** accepted by the `kaggle kernels` command, so
this path needs the legacy token.

1. Edit `kernel-metadata.json`: replace `YOUR_KAGGLE_USERNAME` with your handle.
2. From this folder:
   ```bash
   kaggle kernels push -p .
   ```
   It uploads and runs the notebook server-side, attached to the M5 competition
   data, as a **private** kernel (`is_private: true`).
3. Review it on Kaggle, then flip `is_private` to `false` and push again to make
   it public — or toggle sharing in the web UI.

## Before making it public

- Add your GitHub repo link in the intro and conclusion cells (marked
  *"add your … link here"*).
- The notebook states clearly that it runs on a **sample** (one store, 60
  items/category); keep that caveat so the results aren't mistaken for a
  full-dataset or leaderboard score.
