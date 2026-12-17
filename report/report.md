# [Re] Complete Chess Games Enable LLM Become A Chess Master — Tier 3 reproduction

Sanzhar Tokkozhin, Alexander Uminsky · HSE, December 2026

## Reproducibility Summary

**Scope of reproducibility.** Zhang et al. (NAACL 2025) fine-tune open-llama-3B on FEN → best-move pairs and claim (1) an Elo of 1788 against Stockfish (Table 1), (2) 99.11% legal moves after only 0.5B training tokens (Fig. 3) and (3) +350 Elo from long-round data (Fig. 1). We test claims 1 and 2; claim 3 is analysed but not re-run.

**Methodology.** No code, data or weights were released, so this is a Tier 3 (re-scale) reproduction written from the paper's text. We fine-tune GPT-2 124M on 12.5M tokens of Lichess positions labelled by Stockfish (depth 1, 0.1 s, as in Sec. 5.2), with 3 seeds on a free Google Colab T4 (about 30 min per seed). Claim 1 needs no training: we recompute Elo from the paper's own win/loss/draw counts.

**Results.** Claim 1 is not supported: the paper's own results give a performance rating of about 1530 (95% CI roughly ±70 per level), not 1788. Claim 2's trend reproduces: legal-move accuracy rises from 27.0% to 49.3% and best-move accuracy from 0.8% to 6.7% as tokens grow, with a final spread of ±0.9% across seeds. The absolute level (99.11%) is not reached at our scale, which is 24× smaller in parameters and 40× smaller in tokens than the paper's 0.5B point.

**What was easy.** The input format (Fig. 2), the decoding settings and the Elo formulas are stated clearly, so the pipeline could be rebuilt in about 400 lines of Python. Public data (Lichess) and a free engine (Stockfish) made labelling cheap: 240k positions in about 4 minutes.

**What was difficult.** The paper omits the training hyperparameters, Stockfish's time control, the colour the model played and the fallback after 10 illegal samples, and it contradicts itself on the label depth (Sec. 3 vs Sec. 5.2). Compute limited us to 12.5M tokens.

**Communication with original authors.** None yet. We plan to ask the authors how the 1788 Elo was computed.

## 1 Introduction

Zhang et al. present ChessLLM, a language model that plays complete chess games after plain supervised fine-tuning (SFT). Each board position is written as a FEN string; the target is the best move chosen by the Stockfish engine, written in standard algebraic notation (SAN). The authors fine-tune open-llama-3B on more than 20B tokens of such pairs, taken from the Chessdb database and from Stockfish self-play.

The paper evaluates the model in three ways: legal-move and best-move accuracy on 10,000 unseen positions, games against Stockfish at skill levels 0–2 with an Elo estimate, and games against other language models. Its headline result is a "professional-level" Elo of 1788.

We chose this paper because its main claims are tied to concrete numbers in one table and one figure, its model and data sources are open, and its evaluation can be rebuilt with free tools (python-chess and Stockfish). Its scale (3B parameters, 20B tokens) does not fit a free GPU, which defines our Tier 3 setting.

## 2 Scope of reproducibility

We test two of the paper's three quantitative claims and analyse the third without re-running it.

| Claim | Where in the paper | What we do | Tier |
| --- | --- | --- | --- |
| C1: Elo 1788 against Stockfish, with up to 10 samples per move | Abstract, Table 1 | Recompute Elo from the paper's own W/L/D counts; play our model vs Stockfish skill 0 | Recheck, no training |
| C2: 99.11% legal moves after 0.5B tokens; best-move accuracy grows with tokens | Fig. 3 | Train GPT-2 124M on up to 12.5M tokens, 3 seeds, and measure both curves | Tier 3 (re-scale) |
| C3: +350 Elo from long-round over short-round data | Fig. 1 | Analyse the experimental design only | Not re-run |

**Why Tier 3.** The authors released no code (so Tier 1 is impossible), and a 3B model on 20B tokens does not fit a free Colab GPU (so Tier 2 is impossible). We therefore keep the method and the evaluation, and shrink the model and the token budget.

**Out of scope.** Games against other language models (Table 3), the general-policy evaluation by player rating (Table 2) and the long-round data generation.

## 3 Methodology

We re-implemented the method from the paper's text in one Jupyter notebook; the Elo recheck is also a standalone script, `elo.py`.

### 3.1 Paper vs our setup

| Item | Paper | Our run (Tier 3) |
| --- | --- | --- |
| Model | open-llama-3B | GPT-2 124M, pretrained (24× smaller) |
| Training tokens | 20B; Fig. 3 claim at 0.5B | 12.5M, about 1 epoch |
| Data | Chessdb + Stockfish self-play | 238,634 train positions from 4,361 Lichess games (January 2013) |
| Labels | Stockfish; depth 1, 0.1 s (Sec. 5.2) | Same |
| Seeds | 1 run | 3 seeds (0, 1, 2) |
| Evaluation set | 10,000 positions | 2,000 held-out positions; intermediate points on 1,000 |
| Games vs Stockfish skill 0 | 100 | 20 per seed, 60 in total |
| Hardware | Not stated | Google Colab T4, about 30 min of training per seed |

### 3.2 Data and labels

Games come from the official Lichess mirror on Hugging Face (dataset `Lichess/standard-chess-games`, January 2013). Every 20th game goes to the evaluation split, so no evaluation game is seen in training; evaluation positions start after ply 10, and any evaluation position is removed from the training set. Positions are de-duplicated by board state. Each position is labelled with Stockfish's move at depth 1 and 0.1 s, run in two parallel engines (240,634 positions in 245 s).

### 3.3 Input format and training

The format copies Fig. 2 of the paper: the FEN string with slashes replaced by spaces, then `{what is the next best move} <sep>`, then the SAN move and `<eos>`. We add `<sep>` and `<eos>` as special tokens to the GPT-2 tokenizer; an example is 54.2 tokens on average.

Training is plain causal-LM fine-tuning on the whole sequence, as the paper describes. The paper gives no hyperparameters, so we chose: AdamW, learning rate 3e-4, weight decay 0.01, cosine schedule with 300 warm-up steps, batch size 64, gradient clipping at 1.0, fp16 mixed precision. We evaluate at 1.56M, 3.13M, 6.25M and 12.5M tokens.

### 3.4 Evaluation

- **Legal-move accuracy:** share of greedy outputs that parse as a legal move in the position (python-chess).
- **Best-move accuracy:** share of outputs equal to the Stockfish label.
- **Baselines:** a random legal move, and GPT-2 without fine-tuning.
- **Games:** our model vs Stockfish skill 0 with the paper's decoding (temperature 0.7, top-p 0.7, top-k 50, up to 10 samples per move). Colours alternate, Stockfish gets 0.1 s per move, and a game is a draw after 300 plies.

### 3.5 Elo recheck (claim 1)

For each skill level we compute the score S = (W + 0.5·D) / N from Table 1 and the performance rating against the midpoint of the paper's Stockfish Elo range:

```latex
R = R_{\mathrm{opp}} + 400 \log_{10} \frac{S}{1 - S}
```

The 95% CI comes from the binomial standard error of S. We also fit one rating to all 300 games, and simulate the paper's own sequential update (Eq. 1–2, K = 10 and 20, 2,000 random game orders).

### 3.6 Deviations and assumptions

- Lichess games instead of Chessdb and self-play data (the paper's data is not released).
- Hyperparameters, Stockfish time per move, colour and the fallback after 10 illegal samples are our choices; the paper does not state them. The fallback plays a random legal move, and we count these moves.
- Batches are padded to equal length; this does not change the loss.
- Budget cut to 12.5M tokens, 2,000 evaluation positions and 20 games per seed because of time and a free GPU.

### 3.7 Computational requirements

One Colab T4 GPU. Data download and labelling took about 5 minutes; training took about 30 minutes per seed; the whole notebook, including games, ran in about 1.5 hours.

## 4 Results

Claim 1 is not supported by the paper's own data, and claim 2 reproduces as a trend but not as a level at our scale.

### 4.1 Claim 1: the Elo recheck

The paper's own win/loss/draw counts give about 1530 Elo, and every reported value lies outside our 95% interval.

| Stockfish level (Elo range) | W / L / D | Score | Paper Elo | Our Elo (95% CI) | Expected score if the paper's Elo were true |
| --- | --- | --- | --- | --- | --- |
| Skill 0 (1350–1440) | 61 / 29 / 10 | 66.0% | 1632 | 1510 (1442–1588) | 80% |
| Skill 1 (1450–1560) | 56 / 37 / 7 | 59.5% | 1753 | 1572 (1504–1645) | 81% |
| Skill 2 (1570–1720) | 30 / 69 / 1 | 30.5% | 1788 | 1502 (1420–1571) | 69% |
| All 300 games | 147 / 135 / 18 | 52.0% | 1788 | ≈1530 | — |

The paper's own sequential update (Eq. 1–2), simulated over 2,000 random game orders, gives mean ratings of 1507 → 1556 → 1517 across the three levels with K = 10 and 1510 → 1569 → 1507 with K = 20. It never reaches 1788, and the rating falls after the skill 2 games instead of rising. The skill-to-Elo ranges in Table 1 agree with the paper's Eq. 3–4, so the mapping is not the cause.

### 4.2 Claim 2: learning curves

Both metrics grow with tokens on all three seeds, as in Fig. 3, but stay far below the paper's level.

| Training tokens | Legal moves (mean ± std) | Best move (mean ± std) | Evaluation positions |
| --- | --- | --- | --- |
| 1.56M | 27.0 ± 5.0% | 0.8 ± 0.3% | 1,000 |
| 3.13M | 33.3 ± 3.8% | 2.0 ± 0.2% | 1,000 |
| 6.25M | 41.1 ± 3.8% | 4.9 ± 0.3% | 1,000 |
| 12.5M | 49.3 ± 0.9% | 6.7 ± 0.7% | 2,000 |
| Baseline: random legal move | 100% | 6.5% | 2,000 |
| Baseline: GPT-2, no fine-tuning | 0% | 0% | 1,000 |
| Paper, open-llama-3B | 99.11% at 0.5B tokens | 40.11% at 2.75B tokens | 10,000 |

Training loss fell from 1.18 to 0.91 on every seed. At 12.5M tokens the model produces a legal move about half the time, and its best-move accuracy equals a random legal move (6.7% vs 6.5%).

### 4.3 Games against Stockfish skill 0

| Player | Games | W / L / D | Average samples per legal move | Forced random moves |
| --- | --- | --- | --- | --- |
| GPT-2 SFT, seed 0 | 20 | 0 / 19 / 1 | 3.72 | 79 |
| GPT-2 SFT, seed 1 | 20 | 0 / 20 / 0 | 4.05 | 100 |
| GPT-2 SFT, seed 2 | 20 | 0 / 20 / 0 | 3.34 | 65 |
| Random legal move | 10 | 0 / 10 / 0 | 1.00 | 0 |
| Paper, open-llama-3B | 100 | 61 / 29 / 10 | Not reported | Not reported |

Our model scores 1 draw in 60 games. A "forced random move" is played when all 10 samples are illegal; the paper does not say what it does in that case.

### 4.4 Results beyond the original paper

Fig. 1 of the paper draws the Stockfish reference lines in the opposite order to Table 1: skill 0 at about 1640 Elo and skill 2 at about 1400, while Table 1 places skill 2 highest (1570–1720). The figure and the table cannot both be right.

## 5 Discussion

### 5.1 What the results mean

The paper's own game counts do not support its headline number. A model that scores 30.5% against Stockfish skill 2 plays at about 1500 Elo, not 1788. Our recheck gives about 1530 overall, which still beats the weakest Stockfish setting and is a real result. But it is roughly 250 points below the reported value. Either the Elo was computed in a way the paper does not describe, or the reported numbers contain an error.

The learning-curve claim holds in shape. On three seeds, legal-move and best-move accuracy both grow steadily as training tokens increase, with small spread between seeds. Our small model at 12.5M tokens is about 40–200 times smaller in data than the paper's checkpoints, so we cannot confirm the absolute level (99% legal, 40% best move). At this scale the model learns the move format and part of the rules, but not move quality: its best-move accuracy equals a random legal move. As a result, claim 3 (playing strength) cannot be tested at our scale: the model loses almost every game, mostly because it cannot produce legal moves often enough.

### 5.2 What was easy

- The data format is simple and fully described: FEN with "/" replaced by spaces, a fixed instruction, a separator and the SAN move.
- Stockfish and python-chess make labelling positions and running games straightforward.
- Table 1 gives raw win/loss/draw counts, which made the Elo recheck possible without the authors' code.

### 5.3 What was difficult

- Compute. The paper trains a 3B model on billions of tokens. On a free Colab GPU we could train GPT-2 124M on 12.5M tokens per seed, about 30 minutes per seed.
- Missing details. The paper does not give the exact Elo procedure (order of games, starting rating, K value), the learning-rate schedule, what happens when all 10 samples are illegal, or how evaluation positions were chosen.
- Data access. lichess.org was blocked in our network, so we used the Hugging Face mirror of the Lichess database.
- Time. The full run took about three times longer than first planned.

### 5.4 Communication with the original authors

We have not contacted the authors yet. We plan to email them about the Elo computation and the Fig. 1 vs Table 1 order, and to ask whether code or checkpoints can be shared.

### 5.5 Next steps

- Train on 50M+ tokens, or use a larger base model, to see where legal-move accuracy saturates.
- Evaluate on 10,000 positions and play 100 games per Stockfish level, as in the paper.
- Compute Elo with several documented procedures to see if any of them gives 1788.

## 6 Agent audit

**Mode:** agent-assisted. We used an AI assistant (Claude) as a helper for parts of the analysis, code and writing. We chose the paper and the plan, made all decisions, adapted and debugged the code, ran all experiments ourselves and checked every number in this report.

| Task | How the AI helped | What we did |
| --- | --- | --- |
| Course fit | Helped compare the paper with the course criteria | Chose the Tier 3 plan and confirmed the paper and plan with the teacher |
| Finding gaps | Helped list missing details in the paper | Read the paper, checked Table 1, Eq. 1–4 and Fig. 1, and confirmed the Elo and Fig. 1 inconsistencies |
| Elo recheck | Helped write the first version of elo.py | Reviewed the method, ran the script and checked the output against the paper's Table 1 |
| Training notebook | Helped draft the first version of the pipeline code | Fixed data loading (Hugging Face mirror) and batch padding, chose the run settings and ran it in Colab on 3 seeds |
| Results | Helped format tables and the chart | Produced all numbers in our runs and checked them against the notebook output and results/ files |
| Slides, talk, report | Helped with wording and structure | Wrote and edited the final text and checked it against the paper and our runs |

### Where the AI fell short

- It did not know that lichess.org is blocked in our network. The first notebook could not download data; we switched to the Hugging Face mirror ourselves.
- Its batching code failed on examples of different length; we added padding.
- Its runtime estimate was about three times too optimistic, which nearly cost us the full run before the deadline.
- It could not run GPU code itself, so all experimental numbers come from our own Colab runs.

Full AI session logs are in agent\_logs/ in the repository.

## References

1. Zhang, Y. et al. Complete Chess Games Enable LLM Become A Chess Master. NAACL 2025 (short paper). [arXiv:2501.17186](https://arxiv.org/abs/2501.17186)
2. Lichess open database, Hugging Face mirror: [Lichess/standard-chess-games](https://huggingface.co/datasets/Lichess/standard-chess-games)
3. Stockfish chess engine: [stockfishchess.org](https://stockfishchess.org)
4. python-chess library: [python-chess.readthedocs.io](https://python-chess.readthedocs.io)
5. Radford, A. et al. Language Models are Unsupervised Multitask Learners (GPT-2), 2019.
6. Elo, A. The Rating of Chessplayers, Past and Present. Arco, 1978.

## Repository contents

All results can be reproduced with one command: open chessllm\_tier3\_colab.ipynb in Colab (GPU) and choose Run all. Set SMOKE\_TEST = True for a 5-minute check.

| File | Purpose |
| --- | --- |
| chessllm\_tier3\_colab.ipynb | Full pipeline: data, Stockfish labels, GPT-2 training on 3 seeds, evaluation, games |
| elo.py | Elo recheck from the paper's Table 1 (Section 3.5, Section 4.1) |
| requirements.txt | Python package versions |
| results/ | CSV files with learning curves, games and summaries; the learning-curve plot |
| agent\_logs/ | Exported AI assistant sessions (Section 6) |
| README.md | How to run, hardware used, expected runtime (about 30 min per seed on a Colab T4) |
