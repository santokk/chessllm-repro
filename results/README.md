# results/

Outputs of our Colab run (3 seeds, 12.5M tokens, 2,000 eval positions, 20 games per seed vs Stockfish skill 0).

| File | Content |
| --- | --- |
| `elo_recheck.csv` | Elo recheck from Table 1 of the paper |
| `baselines_eval_full.csv` | Random legal move and GPT-2 without fine-tuning |
| `curve_all_full.csv`, `curve_seed{0,1,2}_full.csv` | Legal-move and best-move accuracy, training loss and time at each token budget |
| `curve_summary_full.csv` | Mean and std over 3 seeds |
| `games_summary_full.csv` | Games vs Stockfish skill 0: W/L/D, average tries, forced random moves |
| `curve_full.png` | Learning curves |

These files were restored from the saved outputs of `chessllm_tier3_colab.ipynb`, because the Colab runtime was reset before `results.zip` was downloaded.
The per-game logs (`games_seed*_full.csv`) and `run_config_full.json` could not be restored; the run settings are in cell 2 of the notebook.
Running the notebook again creates all files.
