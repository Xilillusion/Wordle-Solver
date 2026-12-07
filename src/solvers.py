import numpy as np

from game import (
    ALLOWED, 
    ANSWERS, 
    WIN_RESULT,
    WORD_LENGTH
)

ANSWERS_LEN = len(ANSWERS)
ALLOWED_LEN = len(ALLOWED)

ANSWERS_IDX = np.arange(ANSWERS_LEN, dtype=np.uint16)
ALLOWED_IDX = np.arange(ALLOWED_LEN, dtype=np.uint16)

ALLOWED_TO_IDX = {w: i for i, w in enumerate(ALLOWED)}
ANS_TO_ALLOWED_IDX = np.array(
    [ALLOWED_TO_IDX[w] for w in ANSWERS],
    dtype=np.uint16
)

def build_lookup_table() -> np.ndarray:
    answer_letters = np.asarray(
        [[ord(c) - ord("A") for c in ans] for ans in ANSWERS],
        dtype=np.uint8,
    )

    answer_letter_counts = np.zeros((26, ANSWERS_LEN), dtype=np.uint8)
    for letter in range(26):
        answer_letter_counts[letter] = np.count_nonzero(
            answer_letters == letter, axis=1
        )

    powers = np.asarray([3**pos for pos in range(WORD_LENGTH)], dtype=np.uint8)
    matrix = np.empty((ALLOWED_LEN, ANSWERS_LEN), dtype=np.uint8)
    batch_size = 512

    for start in range(0, ALLOWED_LEN, batch_size):
        end = min(start + batch_size, ALLOWED_LEN)
        guess_letters = np.asarray(
            [[ord(c) - ord("A") for c in word] for word in ALLOWED[start:end]],
            dtype=np.uint8,
        )
        green = guess_letters[:, None, :] == answer_letters[None, :, :]
        feedback = np.zeros(green.shape, dtype=np.uint8)
        feedback[green] = 2

        for pos in range(WORD_LENGTH):
            guess_pos = guess_letters[:, pos, None]
            available = answer_letter_counts[guess_letters[:, pos]].copy()
            green_matches = np.zeros(available.shape, dtype=np.uint8)
            previous_guesses = np.zeros(available.shape, dtype=np.uint8)

            for other_pos in range(WORD_LENGTH):
                same_letter = guess_letters[:, other_pos, None] == guess_pos
                green_matches += green[:, :, other_pos] & same_letter
                if other_pos < pos:
                    previous_guesses += (~green[:, :, other_pos]) & same_letter

            yellow = (~green[:, :, pos]) & (
                previous_guesses + green_matches < available
            )
            feedback[:, :, pos][yellow] = 1

        matrix[start:end] = np.sum(feedback * powers, axis=2)

    return matrix

LOOKUP_MATRIX = build_lookup_table()


class Handler:
    """
    Optimized base Handler using a shared precomputed feedback matrix.
    Maintains indices internally while exposing strings for API compatibility.
    """
    def __init__(self, opening: str = "SALET"):
        self.opening = opening.upper()
        # Keep answer candidates as an array of integer indices
        self.answer_indices = ANSWERS_IDX

    def __str__(self) -> str:
        return self.__class__.__name__

    def reset(self) -> None:
        self.answer_indices = ANSWERS_IDX

    def filter(self, guess: str, result: int) -> None:
        """Filters remaining answer indices using a single matrix row lookup."""
        guess_idx = ALLOWED_TO_IDX[guess]
        # Fast vector comparison on active answer subset
        matched_mask = LOOKUP_MATRIX[guess_idx, self.answer_indices] == result
        self.answer_indices = self.answer_indices[matched_mask]

    def _get_candidates(self):
        # Narrow candidate search pool when 3 or fewer candidates remain
        if len(self.answer_indices) <= 3:
            return np.array(
                [ALLOWED_TO_IDX[ANSWERS[i]] for i in self.answer_indices],
                dtype=np.uint16,
            )
        return ALLOWED_IDX

    def _is_in_answers(self, candidate_indices: np.ndarray) -> np.ndarray:
        # Boolean mask: which answer indices are currently active
        active_mask = np.zeros(ALLOWED_LEN, dtype=bool)
        active_mask[ANS_TO_ALLOWED_IDX[self.answer_indices]] = True
        return active_mask[candidate_indices]

    def make_guess(self) -> str | None:
        total = len(self.answer_indices)
        if total == 0:
            return None
        if total <= 2:
            return ANSWERS[self.answer_indices[0]]
        if self.opening and total == ANSWERS_LEN:
            return self.opening

        return self._step()

    def _step(self) -> str:
        raise NotImplementedError


# --- Solvers ---

class Entropy(Handler):
    """Apply Bayesian search to find the word with highest entropy in the word list"""
    def _step(self) -> str:
        candidate_indices = self._get_candidates()
        scores = (
            self._compute_entropies(candidate_indices)
            + self._is_in_answers(candidate_indices) * np.float32(1e-5)
        )
        best_idx = candidate_indices[int(np.argmax(scores))]
        return ALLOWED[best_idx]

    def _compute_entropies(self, candidate_indices: np.ndarray) -> np.ndarray:
        cand_count = len(self.answer_indices)
        # Sliced view: shape (len(candidates), len(current_answers))
        sub_matrix = LOOKUP_MATRIX[candidate_indices[:, None], self.answer_indices[None, :]]

        # 2D bin count using flat index offsets
        total = len(candidate_indices)
        offsets = (np.arange(total, dtype=np.int32)[:, None] * (WIN_RESULT + 1)) + sub_matrix
        counts = np.bincount(
            offsets.ravel(), minlength=total * (WIN_RESULT + 1)
        ).reshape(total, (WIN_RESULT + 1))

        # Precompute -p * log2(p) table for all possible group sizes
        p_table = np.zeros(cand_count + 1, dtype=np.float32)
        c = np.arange(1, cand_count + 1, dtype=np.float32)
        p = c / cand_count
        p_table[1:] = -p * np.log2(p)

        return np.sum(p_table[counts], axis=1)


class LookaheadEntropy(Entropy):
    """
    Beam-Search accelerated Two-step lookahead solver.
    """
    LOOKAHEAD_THRESHOLD = 50
    BEAM_WIDTH = 10

    def __init__(self, opening = "SALET"):
        super().__init__(opening)

    def _step(self):
        if len(self.answer_indices) > self.LOOKAHEAD_THRESHOLD:
            return super()._step()
        return self._two_step()

    def _two_step(self):
        # Evaluate 1-step entropy across all ALLOWED words to form the beam
        total = len(self.answer_indices)
        entropies = self._compute_entropies(ALLOWED_IDX)

        # Select top-K candidates by entropy
        beam_k = min(self.BEAM_WIDTH, ALLOWED_LEN)
        top_k_indices = np.argpartition(-entropies, beam_k - 1)[:beam_k]

        # Beam candidates = Top-K allowed words UNION all current answer words
        beam_set = set(top_k_indices.tolist())
        for ans_idx in self.answer_indices:
            beam_set.add(int(ANS_TO_ALLOWED_IDX[ans_idx]))
        beam_candidates = np.array(list(beam_set), dtype=np.int32)

        # Slice 2D feedback
        patterns = LOOKUP_MATRIX[beam_candidates[:, None], self.answer_indices[None, :]]
        in_answers_mask = self._is_in_answers(beam_candidates)

        min_expected_cost = float("inf")
        best_candidate_idx = beam_candidates[0]
        best_in_answers = False

        # Evaluate expected cost for each candidate in the beam
        for i, g1_idx in enumerate(beam_candidates):
            g1_patterns = patterns[i]
            
            # Count sizes for each pattern (243 possible outcomes)
            counts = np.bincount(g1_patterns, minlength=WIN_RESULT + 1)
            active_patterns = np.nonzero(counts)[0]

            total_steps = 0

            for pat in active_patterns:
                cnt = int(counts[pat])

                if pat == WIN_RESULT:
                    # Solved immediately on step 1
                    total_steps += 1
                elif cnt == 1:
                    # Solved deterministically on step 2
                    total_steps += 2
                elif cnt == 2:
                    # 1/2 chance solved on step 2, 1/2 chance solved on step 3 (2 + 3 = 5)
                    total_steps += 5
                else:
                    # 3+ candidates: evaluate optimal second guess among sub_answers
                    sub_ans_mask = (g1_patterns == pat)
                    sub_ans_indices = self.answer_indices[sub_ans_mask]
                    g2_indices = ANS_TO_ALLOWED_IDX[sub_ans_indices]

                    # Sub-matrix slice: (cnt, cnt)
                    sub_matrix = LOOKUP_MATRIX[g2_indices[:, None], sub_ans_indices[None, :]]

                    # Flattened bincount across all g2 candidates in the sub-pool
                    offsets = (np.arange(cnt, dtype=np.int32)[:, None] * (WIN_RESULT + 1)) + sub_matrix
                    sub_counts = np.bincount(
                        offsets.ravel(), minlength=cnt * (WIN_RESULT + 1)
                    ).reshape(cnt, (WIN_RESULT + 1))

                    # Cost scoring for step 2:
                    # - If pattern == WIN_RESULT: steps = 2
                    # - If cnt == 1: steps = 3
                    # - If cnt == 2: steps = 3 + 4 = 7
                    # - If cnt > 2:  steps = (3 + cnt) * cnt
                    win_cnt = sub_counts[:, WIN_RESULT]
                    non_win = np.delete(sub_counts, WIN_RESULT, axis=1)

                    sub_costs = (2 * win_cnt) + np.sum(
                        np.where(
                            non_win == 1, 3, np.where(
                                non_win == 2, 7, np.where(
                                    non_win > 2, (3 + non_win) * non_win, 0
                                )
                            )
                        ),
                        axis=1,
                    )

                    total_steps += int(np.min(sub_costs))

            expected_cost = total_steps / total
            in_ans = bool(in_answers_mask[i])

            # Prefer lower expected steps; break near-ties (< 1e-5) by favoring valid answers
            if (expected_cost < min_expected_cost) or (
                abs(expected_cost - min_expected_cost) < 1e-5
                and in_ans
                and not best_in_answers
            ):
                min_expected_cost = expected_cost
                best_candidate_idx = g1_idx
                best_in_answers = in_ans

        return ALLOWED[best_candidate_idx]


class Minimax(Handler):
    def _step(self) -> str:
        candidate_indices = self._get_candidates()
        total = len(candidate_indices)
        sub_matrix = LOOKUP_MATRIX[candidate_indices[:, None], self.answer_indices[None, :]]
        offsets = (np.arange(total, dtype=np.int32)[:, None] * (WIN_RESULT + 1)) + sub_matrix
        counts = np.bincount(
            offsets.ravel(), minlength=total * (WIN_RESULT + 1)
        ).reshape(total, (WIN_RESULT + 1))

        worst_cases = np.max(counts, axis=1)

        # Tie-breaker favoring candidate words
        curr_answer_words = {ANSWERS[i] for i in self.answer_indices}
        is_candidate = np.array(
            [ALLOWED[idx] in curr_answer_words for idx in candidate_indices],
            dtype=bool,
        )

        # Min worst_case; subtract 0.5 if candidate to win ties cleanly
        penalties = worst_cases * 2 - is_candidate
        best_idx = candidate_indices[int(np.argmin(penalties))]
        return ALLOWED[best_idx]


class BinarySplit(Handler):
    """
    Select the word that maximizes letter-frequency binary split score across candidates.
    Precomputes letter bitmasks for ALLOWED words and answers for vectorized evaluation.
    """
    def __init__(self, opening: str = "SALET"):
        super().__init__(opening)

        # Shape (26, num_answers): True if letter is present in the answer
        self.ANSWERS_PRESENCE = np.zeros(
            (26, ANSWERS_LEN), dtype=bool
        )
        for j, w in enumerate(ANSWERS):
            for c in set(w):
                self.ANSWERS_PRESENCE[ord(c) - 65, j] = True

        # Shape (num_allowed, 26): True if letter is present in the candidate word
        self.ALLOWED_UNIQUE = np.zeros(
            (ALLOWED_LEN, 26), dtype=bool
        )
        for i, w in enumerate(ALLOWED):
            for c in set(w):
                self.ALLOWED_UNIQUE[i, ord(c) - 65] = True

    def _step(self) -> str:
        # Document frequency for each of the 26 letters across remaining answers
        letter_doc_counts = np.sum(
            self.ANSWERS_PRESENCE[:, self.answer_indices],
            axis=1,
            dtype=np.int32
        )

        # Binary split score: count * (total_left - count)
        total_left = len(self.answer_indices)
        split_score = letter_doc_counts * (total_left - letter_doc_counts)
        # Suppress letters present in 0 or all remaining answers
        split_score[(letter_doc_counts == 0) | (letter_doc_counts == total_left)] = 0
       
        candidate_indices = self._get_candidates()
        char_matrix = self.ALLOWED_UNIQUE[candidate_indices]

        scores = (
            (char_matrix @ split_score) * 2
            + self._is_in_answers(candidate_indices)
        )
        best_idx = candidate_indices[int(np.argmax(scores))]

        return ALLOWED[best_idx]


class FixedIndex(Handler):
    """Select the word at a fixed position the word list"""
    POS = 2

    def _step(self):
        idx = self.answer_indices[len(self.answer_indices) // self.POS]
        return ANSWERS[idx]


SOLVERS = [
    LookaheadEntropy,
    Entropy,
    Minimax,
    BinarySplit,
    FixedIndex,
]

if __name__ == "__main__":
    from game import WORD_LENGTH, encode

    Solver = LookaheadEntropy
    agent = Solver()

    print("Current solver:", agent)

    while True:
        attempt = 1
        while True:
            guess = agent.make_guess()
            print(f"Attempt {attempt}: {guess}")
            if guess is None:
                print("No words left matching criteria!")
                break

            # Result promot
            while True:
                input_result = input(
                    "Pls enter the result (5 digits, 0:gray, 1:yellow, 2:green): "
                ).strip()
                result_list = [int(ch) for ch in input_result if ch in "012"]
                if len(result_list) != WORD_LENGTH:
                    print(f"Invalid input {result_list}. Must be 5 digits (0, 1, or 2).")
                    continue
                break

            result = encode(result_list)
            if result == WIN_RESULT:
                print(f"Solved in {attempt} attempts!")
                break
            
            print(f"Result: {result_list}")
            agent.filter(guess, result)

            attempt += 1

        if input("Press Enter to play again... "):
            break
        agent.reset()
        print()
