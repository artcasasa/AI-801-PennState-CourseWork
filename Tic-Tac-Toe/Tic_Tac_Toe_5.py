"""
5x5 Tic-Tac-Toe with a Q-learning AI
====================================

Term project for AI-801, Artificial Intelligence, at Penn State.
Updated December 2026 to fix how the agent learns and two bugs in the game window.

How it works
------------
A win needs five in a row, column or diagonal. The AI learns by Q-learning with
function approximation. In place of a table with one entry per board, it scores a
move by a few features of the board that move leads to (how many open lines each
player is building, and how far along they are). One small set of weights covers
every board, so what the AI learns on one board carries over to boards it has
never seen. It trains by playing against a random opponent, half the games as each
side, learns from the true outcome of each game, and keeps the weights that tested
best along the way.

How to play
-----------
    python Tic_Tac_Toe_5.py

Choose Human vs AI or AI vs AI. For Human vs AI, pick your symbol and who goes
first, then click the grid to move. Needs Python 3.8+ and NumPy. Tkinter ships
with most Python installs.

To measure how well the AI plays, run evaluate.py.

Developed by Art Casasa
"""

import random
import tkinter as tk
from tkinter import messagebox

import numpy as np

BOARD_SIZE = 5
CELLS = BOARD_SIZE * BOARD_SIZE
EMPTY = ' '

EPISODES = 5000          # Training games against a random opponent
LEARNING_RATE = 0.05     # Step size for weight updates
DISCOUNT_FACTOR = 0.95   # Weight on the value of the next position
EXPLORATION_START = 0.3  # Chance of a random move early in training
EXPLORATION_MIN = 0.05   # Floor for the exploration rate
EXPLORATION_DECAY = 0.999
CHECK_EVERY = 500        # Episodes between progress checks
CHECK_GAMES = 200        # Games per progress check

# Every row, column and the two diagonals, as lists of cell indexes
LINES = ([[r * BOARD_SIZE + c for c in range(BOARD_SIZE)] for r in range(BOARD_SIZE)]
         + [[r * BOARD_SIZE + c for r in range(BOARD_SIZE)] for c in range(BOARD_SIZE)]
         + [[i * BOARD_SIZE + i for i in range(BOARD_SIZE)]]
         + [[i * BOARD_SIZE + BOARD_SIZE - 1 - i for i in range(BOARD_SIZE)]])

N_FEATURES = 9
weights = np.zeros(N_FEATURES)


def other(player):
    return 'X' if player == 'O' else 'O'


def new_board():
    return [EMPTY] * CELLS


def legal_moves(board):
    return [i for i in range(CELLS) if board[i] == EMPTY]


def is_winner(board, player):
    """True when the player holds every cell of a row, column or diagonal."""
    return any(all(board[i] == player for i in line) for line in LINES)


def is_draw(board):
    """True when the board is full and nobody has won."""
    return EMPTY not in board and not is_winner(board, 'X') and not is_winner(board, 'O')


def features(board, me):
    """
    Describes a board from one player's side.

    Features 0 to 3 count open lines (no opponent mark) holding 1, 2, 3 or 4 of my
    marks. Features 4 to 7 count the same for the opponent. Feature 8 is a constant.
    Counts are scaled down by the number of lines so the weights stay small.
    """
    opp = other(me)
    f = np.zeros(N_FEATURES)
    for line in LINES:
        mine = sum(board[i] == me for i in line)
        theirs = sum(board[i] == opp for i in line)
        if theirs == 0 and 1 <= mine <= 4:
            f[mine - 1] += 1
        if mine == 0 and 1 <= theirs <= 4:
            f[3 + theirs] += 1
    f[:8] /= len(LINES)
    f[8] = 1.0
    return f


def q_value(board, move, me):
    """Estimated value of playing `move` for player `me`. A winning move is worth 1."""
    board[move] = me
    value = 1.0 if is_winner(board, me) else float(weights @ features(board, me))
    board[move] = EMPTY
    return value


def best_move(board, me):
    """The legal move with the highest Q-value, breaking ties at random."""
    scored = [(q_value(board, m, me), m) for m in legal_moves(board)]
    top = max(v for v, _ in scored)
    return random.choice([m for v, m in scored if v >= top - 1e-12]), top


def train_ai(episodes=EPISODES):
    """
    Trains the AI by Q-learning against an opponent that plays random legal moves.

    The AI alternates between moving first and second. After each of its moves it
    remembers the features of the position it created. When its next turn comes,
    or the game ends, it moves the weights toward the reward plus the discounted
    value of its best next move (the standard Q-learning target).

    Every CHECK_EVERY games it plays a short test against the random opponent and
    keeps the weights that scored best. Q-learning with shared weights can drift
    into an overly defensive style that draws far more than it wins, and this
    check keeps the training from ending there.
    """
    global weights
    exploration = EXPLORATION_START
    best_weights, best_score = weights.copy(), -1.0
    for episode in range(episodes):
        me = 'O' if episode % 2 == 0 else 'X'
        board = new_board()
        turn = 'O'
        last = None  # features after the AI's previous move

        while True:
            if turn == me:
                move, best_value = best_move(board, me)
                if random.random() < exploration:
                    move = random.choice(legal_moves(board))
                if last is not None:
                    weights += LEARNING_RATE * (DISCOUNT_FACTOR * best_value - weights @ last) * last
                board[move] = me
                after = features(board, me)
                if is_winner(board, me):
                    weights += LEARNING_RATE * (1.0 - weights @ after) * after
                    break
                if EMPTY not in board:
                    weights += LEARNING_RATE * (0.0 - weights @ after) * after
                    break
                last = after
            else:
                board[random.choice(legal_moves(board))] = turn
                if is_winner(board, turn):
                    weights += LEARNING_RATE * (-1.0 - weights @ last) * last
                    break
                if EMPTY not in board:
                    weights += LEARNING_RATE * (0.0 - weights @ last) * last
                    break
            turn = other(turn)

        exploration = max(EXPLORATION_MIN, exploration * EXPLORATION_DECAY)

        if (episode + 1) % CHECK_EVERY == 0:
            score = test_score(CHECK_GAMES)
            if score > best_score:
                best_weights, best_score = weights.copy(), score

    weights = best_weights


def test_score(games):
    """Share of games won against a random opponent, half as each side, with no exploration."""
    wins = 0
    for g in range(games):
        me = 'O' if g % 2 == 0 else 'X'
        board = new_board()
        turn = 'O'
        while True:
            move = best_move(board, me)[0] if turn == me else random.choice(legal_moves(board))
            board[move] = turn
            if is_winner(board, turn):
                wins += turn == me
                break
            if EMPTY not in board:
                break
            turn = other(turn)
    return wins / games


class TicTacToeGame:
    """The game window. Supports Human vs AI and AI vs AI."""

    def __init__(self, root, player_symbol, ai_symbol, human_starts, ai_vs_ai=False):
        self.root = root
        self.root.title("5x5 Tic-Tac-Toe with Q-learning AI")
        self.human_symbol = player_symbol
        self.ai_symbol = ai_symbol
        self.human_starts = human_starts
        self.ai_vs_ai = ai_vs_ai
        self.buttons = []
        for i in range(CELLS):
            button = tk.Button(root, text=EMPTY, font='Arial 20 bold', width=5, height=2,
                               command=lambda cell=i: self.human_move(cell))
            button.grid(row=i // BOARD_SIZE, column=i % BOARD_SIZE)
            self.buttons.append(button)
        self.reset_game()

    def place(self, cell, symbol):
        self.board[cell] = symbol
        self.buttons[cell].config(text=symbol)
        if is_winner(self.board, symbol):
            who = f"AI ({symbol})" if self.ai_vs_ai or symbol == self.ai_symbol else f"Player {symbol}"
            self.end_game(f"{who} wins!")
            return True
        if EMPTY not in self.board:
            self.end_game("It's a draw!")
            return True
        return False

    def human_move(self, cell):
        """Plays the clicked cell if it is empty and it is the human's turn, then lets the AI reply."""
        if self.ai_vs_ai or self.board[cell] != EMPTY or self.current_player != self.human_symbol:
            return
        if not self.place(cell, self.human_symbol):
            self.current_player = self.ai_symbol
            self.root.after(250, self.ai_move)

    def ai_move(self):
        """Plays the AI's best legal move. Always a legal move, so the AI never skips a turn."""
        symbol = self.current_player
        move, _ = best_move(self.board, symbol)
        if self.place(move, symbol):
            return
        if self.ai_vs_ai:
            self.current_player = other(symbol)
            self.root.after(400, self.ai_move)
        else:
            self.current_player = self.human_symbol

    def end_game(self, message):
        messagebox.showinfo("Game Over", message)
        self.reset_game()

    def reset_game(self):
        """Clears the board. The same side starts every game."""
        self.board = new_board()
        for button in self.buttons:
            button.config(text=EMPTY)
        if self.ai_vs_ai:
            self.current_player = 'O'
            self.root.after(400, self.ai_move)
        elif self.human_starts:
            self.current_player = self.human_symbol
        else:
            self.current_player = self.ai_symbol
            self.root.after(250, self.ai_move)


if __name__ == "__main__":
    print(f"Training the AI on {EPISODES:,} games...")
    train_ai(EPISODES)

    print("Select Game Mode:")
    print("1: Human vs AI")
    print("2: AI vs AI")
    game_mode = int(input("Enter choice (1 or 2): "))

    root = tk.Tk()
    if game_mode == 1:
        human_symbol = input("Choose your symbol (X or O): ").strip().upper()
        if human_symbol not in ('X', 'O'):
            human_symbol = 'X'
        human_starts = int(input("Who starts first? (1: Human, 2: AI): ")) == 1
        TicTacToeGame(root, human_symbol, other(human_symbol), human_starts)
    elif game_mode == 2:
        TicTacToeGame(root, 'X', 'O', human_starts=False, ai_vs_ai=True)
    else:
        print("Invalid choice. Please restart the program and choose 1 or 2.")
        raise SystemExit(1)
    root.mainloop()
