# AI-801 Penn State Coursework

My term project for AI-801, Artificial Intelligence, in the Penn State Master of Artificial Intelligence. It is a 5x5 Tic-Tac-Toe game where you play against an AI that teaches itself by Q-learning.

## What it does

A win needs five in a row, column or diagonal, so most games between careless players end in a draw. The AI learns by playing 5,000 practice games against a random opponent, half of them moving first and half moving second.

It uses Q-learning with function approximation. In place of a table with one entry per board, it scores a move by a few features of the board that move leads to, such as how many open lines each player is building and how far along they are. One small set of weights covers every board, so what it learns on one board carries over to boards it has never seen.

## Results

Measured by `evaluate.py` over 1,000 games per row. Random picks any legal move. Blocker wins when it can, blocks any four in a line, and otherwise plays at random.

| Matchup | Win | Draw | Loss |
| --- | --- | --- | --- |
| Random vs Random (baseline, first player) | 22.8% | 59.9% | 17.3% |
| AI first vs Random | 98.2% | 1.5% | 0.3% |
| AI second vs Random | 90.8% | 8.9% | 0.3% |
| AI first vs Blocker | 0.0% | 95.4% | 4.6% |
| AI second vs Blocker | 0.0% | 93.7% | 6.3% |

Against a random player the AI wins more than 9 games in 10 from either side. Against Blocker it almost always draws, because Blocker never lets a fourth mark turn into a fifth. Beating it would take the AI setting up two winning lines at once, which this simple feature set does not plan for. That is the next step I would take.

## Updated in 2026

I first posted this in August 2024. Looking at it again in December 2026, I found the original version learned very little. It stored one table entry per board, and a 5x5 board has far too many positions for 1,000 practice games to cover, so most of its moves were on boards it had never seen. I measured it at about the same level as random play, so I removed the win rate the old README claimed. I also fixed two bugs in the game window. The AI could crash on a board it had not trained on, and it skipped its turn when its top choice was a taken square.

The rewrite keeps Q-learning but adds the features above, trains from both sides, and keeps the best weights found during training.

## Run it

Needs Python 3.8 or newer and NumPy. Tkinter ships with most Python installs.

```
cd Tic-Tac-Toe
python Tic_Tac_Toe_5.py   # play, after about 20 seconds of training
python evaluate.py        # reproduce the results table
```
