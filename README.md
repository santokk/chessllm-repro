# [Re] Complete Chess Games Enable LLM Become A Chess Master — Tier 3 reproduction

Reproduction of Zhang et al., *Complete Chess Games Enable LLM Become A Chess Master*, NAACL 2025 ([arXiv:2501.17186](https://arxiv.org/abs/2501.17186)).

HSE research seminar, fall 2026. Authors: Sanzhar Tokkozhin, Alexander Uminsky.

**Tier 3 (re-scale):** the same claims, tested with GPT-2 124M instead of open-llama-3B and 12.5M training tokens instead of billions.

The full report is in [report/report.md](report/report.md).

## Main results

| Claim in the paper | Our result |
| --- | --- |
| 1788 Elo against Stockfish (Table 1) | Not supported. The paper's own win/loss/draw counts give about 1530 Elo (95% CIs per level: 1442–1588, 1504–1645, 1420–1571). |
| Legal moves are learned fast, and both accuracies grow with tokens (Fig. 3) | The trend reproduces on 3 seeds: legal moves 27% → 49%, best move 0.8% → 6.7% from 1.56M to 12.5M tokens. The absolute level (99% legal) is not reached at our scale. |
| The model beats Stockfish (61 wins out of 100 vs skill 0) | Not testable at our scale: 0 wins, 59 losses and 1 draw in 60 games vs skill 0. |

## How to reproduce

**Elo recheck** (CPU, a few seconds, only the Python standard library):

```bash
python elo.py
```

**Training and evaluation** (one command: open the notebook on a GPU and run all cells):

1. Open `chessllm_tier3_colab.ipynb` in Google Colab and choose a T4 GPU.
2. Choose *Runtime → Run all*.
   - The first cell installs the packages and Stockfish.
   - The data comes from the Hugging Face mirror of the Lichess database (`Lichess/standard-chess-games`).
   - The last cell saves everything in `results/` and downloads `results.zip`.

Settings are in cell 2:
- `SMOKE_TEST = True` gives a 5-minute check of the pipeline.
- The settings we used: 3 seeds (0, 1, 2), 12.5M tokens, 2,000 test positions and 20 games per seed.
- Expected time: about 30 minutes of training per seed on a Colab T4, about 2 hours in total.

To run locally instead of Colab:

```bash
pip install -r requirements.txt
# plus Stockfish: brew install stockfish (macOS) or sudo apt install stockfish (Ubuntu)
jupyter notebook chessllm_tier3_colab.ipynb
```

## Repository contents

| Path | What it is |
| --- | --- |
| `chessllm_tier3_colab.ipynb` | Full pipeline: data, Stockfish labels, GPT-2 training on 3 seeds, evaluation, games. Saved with the outputs of our run. |
| `elo.py` | Elo recheck from Table 1 of the paper |
| `requirements.txt` | Python packages |
| `results/` | CSV files and the learning-curve plot from our run |
| `report/report.md` | MLRC-style reproducibility report |
| `agent_logs/` | Exported AI assistant sessions (see the Agent audit section of the report) |

## Use of AI

We used an AI assistant (Claude) to help with the analysis, code and writing. We made all the decisions ourselves, fixed the notebook and ran every experiment ourselves. Details are in Section 6 of the report and in `agent_logs/`.
