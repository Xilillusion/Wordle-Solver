from collections import Counter
from typing import Iterable

import matplotlib.pyplot as plt
from tqdm import tqdm

from core.decision_tree import DecisionTree, FakeTree
from core.game import MAX_ATTEMPTS, get_result
from core.solvers import *


SolverType = type[Handler]
Distribution = Counter[int]


def evaluate_solver(agent: Handler, tree: DecisionTree | FakeTree) -> Distribution:
    results: Distribution = Counter()
    total_attempts = 0
    progress = tqdm(ANSWERS, desc=f"Evaluating {agent}", unit="word")

    for index, answer in enumerate(progress):
        tree.reset()
        attempt = 1
        result = None

        while True:
            guess = tree.get_or_create_guess(agent.make_guess, result)
            if guess is None:
                raise RuntimeError(f"Solver {agent} returned an empty guess.")

            result = get_result(guess, answer)
            if result == WIN_RESULT:
                results[attempt] += 1
                total_attempts += attempt
                break

            agent.filter(guess, result)
            attempt += 1

        agent.reset()
        progress.set_postfix(avg=f"{total_attempts / (index + 1):.3f}")
    return results


def calculate_metrics(results: Distribution) -> tuple[float, float, float]:
    total_games = sum(results.values())
    failed_games = sum(count for attempts, count in results.items() if attempts > MAX_ATTEMPTS)
    solved_games = total_games - failed_games

    total_attempts = sum(attempts * count for attempts, count in results.items())
    solved_attempts = sum(
        attempts * count
        for attempts, count in results.items()
        if attempts <= MAX_ATTEMPTS
    )

    return (
        failed_games / total_games * 100,
        total_attempts / total_games,
        solved_attempts / solved_games,
    )


def print_summary(rows: list[tuple[str, float, float, float]]) -> None:
    headers = ("Solver", "Fail Rate", "Avg Guesses", "Avg Guesses (Solved Games)")
    rows.sort(key=lambda x: x[2])
    formatted_rows = [
        (name, f"{fail_rate:.2f}%", f"{average:.4f}", f"{solved_average:.4f}")
        for name, fail_rate, average, solved_average in rows
    ]
    widths = [
        max(len(header), *(len(row[index]) for row in formatted_rows))
        for index, header in enumerate(headers)
    ]

    def format_row(row: tuple[str, ...]) -> str:
        return "  ".join(value.ljust(width) for value, width in zip(row, widths))

    print()
    print(format_row(headers))
    print("  ".join("-" * width for width in widths))
    for row in formatted_rows:
        print(format_row(row))


def plot_comparison(stats: dict[str, Distribution]) -> None:
    all_attempts = list(range(1, MAX_ATTEMPTS + 2))

    # 1. Process data and compute mean attempts per solver
    processed_data = []
    for solver, dist in stats.items():
        total_games = sum(dist.values())
        if total_games == 0:
            continue

        pcts = [dist.get(att, 0) / total_games * 100 for att in all_attempts]
        mean_val = sum(att * count for att, count in dist.items()) / total_games
        processed_data.append((solver, pcts, mean_val))

    # Sort solvers ascending by mean (best performer at the top)
    processed_data.sort(key=lambda item: item[2])

    n_rows = len(processed_data)
    n_cols = len(all_attempts)

    matrix = [row[1] for row in processed_data]
    y_labels = [f"{row[0]}\nμ={row[2]:.4f}" for row in processed_data]
    x_labels = [
        str(att) if att <= MAX_ATTEMPTS else f">{MAX_ATTEMPTS}"
        for att in all_attempts
    ]

    # 2. Render heatmap using ax.imshow
    fig, ax = plt.subplots(figsize=(9, max(4, n_rows * 0.6)))
    cmap = plt.cm.Blues
    im = ax.imshow(matrix, cmap=cmap, aspect="auto", vmin=0, vmax=100)

    # Configure axes and ticks
    ax.set_xticks(range(n_cols))
    ax.set_xticklabels(x_labels)
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(y_labels)

    # 3. Add text annotations inside each cell
    for r in range(n_rows):
        for c in range(n_cols):
            val = matrix[r][c]
            # Use white text for darker backgrounds, dark text for lighter
            text_color = "white" if val > 50 else "black"
            ax.text(
                c,
                r,
                f"{val:.2f}%",
                ha="center",
                va="center",
                color=text_color,
                fontsize=9,
            )

    # Add colorbar and labels
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Percentage of Games (%)")

    ax.set_title("Distribution of Guesses by Solver (%)")
    ax.set_xlabel("Number of Guesses")
    ax.set_ylabel("Solver (Ranked by Mean)")

    plt.tight_layout()
    plt.show()


def summary(
    solvers: Iterable[SolverType],
    no_tree_solvers: set[str],
    load: bool = False,
    save: bool = False,
) -> None:
    stats: dict[str, Distribution] = {}
    rows = []

    for solver in solvers:
        agent = solver()
        solver_name = str(agent)
        tree = (
            FakeTree()
            if solver_name in no_tree_solvers
            else DecisionTree(solver_name)
        )
        if load:
            tree.load()

        results = evaluate_solver(agent, tree)
        stats[solver_name] = results
        metrics = calculate_metrics(results)
        rows.append((solver_name, *metrics))
        
        if save:
            tree.save(mean_guess=metrics[1])

    print_summary(rows)
    plot_comparison(stats)


if __name__ == "__main__":
    solvers = [
        # FixedIndex,
        # BinarySplit,
        # Minimax,
        # Entropy,
        # LookaheadEntropy,
        EntropyAlphaBeta,
    ]
    no_tree_solvers = {"FixedIndex"}
    summary(solvers, no_tree_solvers, load=False, save=True)
