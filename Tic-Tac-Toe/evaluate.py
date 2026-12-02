"""
Measures how well the trained AI plays.

Trains the AI exactly as the game does, then plays 1,000 games against each of
two opponents, once with the AI moving first and once moving second.

- Random picks any legal move.
- Blocker wins when it can, blocks when the AI has four in a line, and otherwise
  plays at random.

A random player against itself is shown first as the baseline.

    python evaluate.py
"""

import random
import sys
import types

import numpy as np

# The game imports tkinter for its window. Evaluation needs no window, so a stand-in
# lets this run on machines without Tk.
if "tkinter" not in sys.modules:
    try:
        import tkinter  # noqa: F401
    except ImportError:
        stub = types.ModuleType("tkinter")
        stub.messagebox = types.ModuleType("tkinter.messagebox")
        sys.modules["tkinter"] = stub
        sys.modules["tkinter.messagebox"] = stub.messagebox

import Tic_Tac_Toe_5 as game  # noqa: E402

GAMES = 1000
SEED = 801


def random_player(board, me):
    return random.choice(game.legal_moves(board))


def blocker(board, me):
    moves = game.legal_moves(board)
    for target in (me, game.other(me)):  # win first, then block
        for m in moves:
            board[m] = target
            done = game.is_winner(board, target)
            board[m] = game.EMPTY
            if done:
                return m
    return random.choice(moves)


def ai_player(board, me):
    return game.best_move(board, me)[0]


def play(first, second):
    board = game.new_board()
    players = {'O': first, 'X': second}
    turn = 'O'
    while True:
        board[players[turn](board, turn)] = turn
        if game.is_winner(board, turn):
            return turn
        if game.EMPTY not in board:
            return None
        turn = game.other(turn)


def report(label, first, second, side):
    results = [play(first, second) for _ in range(GAMES)]
    win = sum(r == side for r in results) / GAMES
    loss = sum(r == game.other(side) for r in results) / GAMES
    draw = 1 - win - loss
    print(f"| {label} | {win:.1%} | {draw:.1%} | {loss:.1%} |")


def main():
    random.seed(SEED)
    np.random.seed(SEED)

    print("| Matchup | Win | Draw | Loss |")
    print("| --- | --- | --- | --- |")
    report("Random vs Random (baseline, first player)", random_player, random_player, 'O')

    game.train_ai(game.EPISODES)
    report("AI first vs Random", ai_player, random_player, 'O')
    report("AI second vs Random", random_player, ai_player, 'X')
    report("AI first vs Blocker", ai_player, blocker, 'O')
    report("AI second vs Blocker", blocker, ai_player, 'X')
    print(f"\nTrained on {game.EPISODES:,} games. Weights: {np.round(game.weights, 3).tolist()}")


if __name__ == "__main__":
    main()
