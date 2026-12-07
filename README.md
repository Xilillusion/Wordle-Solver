# Wordle Solver

A Python Wordle assistant that compares several guess-selection strategies, including entropy, two-step entropy lookahead, minimax, letter-based binary splitting, and a simple fixed-index baseline.

The project includes:

- a Tkinter desktop assistant for use alongside the official Wordle game;
- an interactive command-line solver;
- a local command-line Wordle game;
- a benchmark that evaluates every solver against all 2,309 possible answers;
- reusable JSON decision trees for cached guess paths.

## Setup

Requirements:

- Python 3.12 or later
- Tkinter (normally included with standard Python distributions)

Install the project and its dependencies:

```powershell
uv sync
```

Prefix the Python commands below with `uv run`.

## Use the desktop assistant

```powershell
python -m app.wordle_solver
```

1. Select a solver.
2. Select **Start Game**.
3. Enter the suggested word in Wordle.
4. Click each letter tile until its color matches the Wordle feedback.
5. Select **Submit Feedback**.

The tile order is gray, yellow, then green:

- gray: the letter does not contribute to the answer;
- yellow: the letter is present in another position;
- green: the letter is correct and in the right position.

The **Pre-Trained Solver** option uses the project's decision-tree wrapper. Uncheck it to run the selected solver directly.

### Build a Windows executable

From the repository root, with the virtual environment activated:

```powershell
python -m pip install pyinstaller
python -m PyInstaller --noconfirm --onedir -w --name WordleSolver --paths src app\wordle_solver.py
Copy-Item -Recurse -Force dict dist\WordleSolver\dict
Copy-Item -Recurse -Force trees dist\WordleSolver\trees
```

Run `dist\WordleSolver\WordleSolver.exe`. Keep the entire `WordleSolver`
folder together, including `dict` and `trees`. The app writes saved trees to
that folder, so place it somewhere you can write to. Back up any saved trees
before rebuilding: `--noconfirm` replaces the existing output folder. The `-w`
option hides the console window.

## Command-line tools

Run a local Wordle game with a randomly selected answer:

```powershell
python -m game
```

Run the interactive solver. Enter feedback as five digits, using `0` for gray, `1` for yellow, and `2` for green:

```powershell
python -m solvers
```

## Solver comparison

Run the full benchmark:

```powershell
python -m app.summary
```

The benchmark evaluates each solver against all possible answers from `dict/answers.txt`. It writes:

- `results/summary.csv`: failure rate and mean guesses;
- `results/solver_comparison.png`: guess-count distribution;
- versioned JSON decision trees under `trees/` when saving is enabled.

A game is counted as a failure when it takes more than six guesses.

### Current results

The checked-in benchmark covers 2,309 answers and uses all 12,972 allowed guesses.

| Rank | Solver | Failure rate | Average guesses | Average on solved games |
| ---: | --- | ---: | ---: | ---: |
| 1 | LookaheadEntropy | 0.000% | 3.4283 | 3.4283 |
| 2 | Entropy | 0.000% | 3.4322 | 3.4322 |
| 3 | Minimax | 0.000% | 3.5219 | 3.5219 |
| 4 | BinarySplit | 0.000% | 3.6081 | 3.6081 |
| 5 | FixedIndex | 1.386% | 3.8302 | 3.7826 |

LookaheadEntropy achieved the lowest mean at **3.4283 guesses per game**, narrowly ahead of Entropy. Both entropy solvers solved every tested answer within six guesses. The FixedIndex baseline had the highest average and was the only solver with failures.

![Guess-count distribution for each solver](results/solver_comparison.png)

The distributions show that LookaheadEntropy and Entropy solve roughly 93% of games in three or four guesses. BinarySplit is more variable, while FixedIndex is the only solver with a visible tail beyond the normal six-guess limit.

## Strategies

| Solver | Strategy |
| --- | --- |
| `LookaheadEntropy` | Starts with SALET, uses entropy search for large candidate sets, then evaluates a beam-searched two-step plan for smaller sets. |
| `Entropy` | Chooses the allowed guess with the highest expected information gain, with a small tie-break favoring possible answers. |
| `Minimax` | Minimizes the size of the largest feedback group, favoring a remaining answer when worst cases tie. |
| `BinarySplit` | Scores words by how well their distinct letters split the remaining answers into similarly sized groups. |
| `FixedIndex` | Selects an answer by a fixed position in the remaining candidate list as a simple baseline. |

All solvers maintain the remaining candidate answers after every result. The implementation precomputes feedback for every allowed guess and possible answer in a shared NumPy lookup matrix, then filters candidates by a single indexed comparison.

## Word lists

- `dict/allowed.txt`: valid guesses
- `dict/answers.txt`: possible benchmark answers

The lists are local files and are not updated automatically. See `dict/README.md` for their source.

## Repository layout

| Path | Contents |
| --- | --- |
| `app/wordle_solver.py` | Tkinter Wordle assistant |
| `app/summary.py` | Solver benchmark, CSV output, and comparison plot |
| `src/game.py` | Word-list loading, feedback encoding, and local game |
| `src/solvers.py` | Solver implementations and interactive CLI |
| `src/decision_tree.py` | JSON decision-tree loading, traversal, and saving |
| `dict/` | Allowed words and possible answers |
| `results/` | Checked-in benchmark CSV and graph |
| `trees/` | Generated decision trees, named by solver and mean guesses |
