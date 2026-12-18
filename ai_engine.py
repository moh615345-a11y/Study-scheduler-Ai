"""
ai_engine.py
Core AI Search & Adversarial Decision Algorithms for the Cognitive-Load Study Scheduler.

Implements ALL course algorithms directly over a REAL State-Space built from the student's
actual subjects, lectures, available hours, energy state, and learned behavioral profile:
1. BFS (Breadth-First Search)       - FIFO Queue (collections.deque.popleft)
2. DFS (Depth-First Search)         - LIFO Stack (list.pop)
3. Greedy Best-First Search         - Priority Queue ordered by h(n) only
4. A* Search (Optimal)              - Priority Queue ordered by f(n) = g(n) + h(n)
                                      with a mathematically admissible heuristic h(n) <= h*(n)
5. Minimax                          - Adversarial game tree: Student (MAX) vs. Fatigue (MIN)
"""

from collections import deque
import heapq
import time
from typing import Any, Callable, Dict, List, Optional, Tuple


# Minimum possible cognitive cost per 1-hour study action.
# Because EVERY real study step has cost >= MIN_STUDY_COST_PER_HOUR,
# h(n) = remaining_blocks * MIN_STUDY_COST_PER_HOUR is strictly ADMISSIBLE (h(n) <= h*(n)).
MIN_STUDY_COST_PER_HOUR = 0.8

ENERGY_LABELS = {0: "Low", 1: "Normal", 2: "High"}
ALGORITHM_NAMES = ["A* Search", "Greedy Best-First", "BFS", "DFS"]


def _hour_to_slot(hour_24: int) -> str:
    h = hour_24 % 24
    if 5 <= h < 12:
        return "Morning"
    if 12 <= h < 17:
        return "Afternoon"
    if 17 <= h < 21:
        return "Evening"
    return "Night"


def _diff_to_bucket(diff: int) -> str:
    if diff >= 4:
        return "Hard"
    if diff == 3:
        return "Medium"
    return "Easy"


def build_day_problem(
    day_items: List[Dict[str, Any]],
    start_hour: int,
    max_hours: int,
    energy_state: str,
    peak_slot: str = "Morning",
    procrastination_slot: str = "Night",
    drop_detected: bool = False,
    exam_mode: bool = False,
    prob_fn: Optional[Callable[[str, str, str], float]] = None,
) -> Dict[str, Any]:
    """
    Constructs a real daily scheduling State-Space search problem from actual student items.
    Each item is represented as discrete 1-hour blocks (remaining_counts tuple).
    """
    clean_items = []
    for it in day_items:
        blocks = max(0, int(it.get("blocks", 1)))
        if blocks > 0:
            clean_items.append(
                {
                    "subject_name": it["subject_name"],
                    "diff": max(1, min(5, int(it["diff"]))),
                    "blocks": blocks,
                    "color": it.get("color", "#0f5c4d"),
                    "lectures": it.get("lectures", []),
                }
            )

    init_remaining = tuple(it["blocks"] for it in clean_items)
    if energy_state == "Tired / Low Energy" or drop_detected:
        init_energy = 1 if (energy_state != "Tired / Low Energy" and not drop_detected) else 0
    else:
        init_energy = 2

    return {
        "items": clean_items,
        "start_hour": int(start_hour),
        "max_hours": max(1, int(max_hours)),
        "init_remaining": init_remaining,
        "init_energy": init_energy,
        "peak_slot": peak_slot,
        "procrastination_slot": procrastination_slot,
        "drop_detected": drop_detected,
        "exam_mode": exam_mode,
        "prob_fn": prob_fn,
    }


def _heuristic(state: Tuple[int, Tuple[int, ...], int], max_hours: int) -> float:
    """
    Admissible Heuristic h(n):
    Estimates the minimum remaining cognitive load to complete the remaining blocks
    that can still fit within the available time slots.
    Always <= true optimal remaining cost because every study block costs >= MIN_STUDY_COST_PER_HOUR.
    """
    slot_idx, remaining, _ = state
    slots_left = max(0, max_hours - slot_idx)
    blocks_to_do = min(sum(remaining), slots_left)
    return round(blocks_to_do * MIN_STUDY_COST_PER_HOUR, 4)


def _is_goal(state: Tuple[int, Tuple[int, ...], int], max_hours: int) -> bool:
    slot_idx, remaining, _ = state
    return sum(remaining) == 0 or slot_idx >= max_hours


def _step_cognitive_cost(
    problem: Dict[str, Any],
    slot_idx: int,
    item: Dict[str, Any],
    energy: int,
) -> float:
    """
    Calculates strictly positive cognitive-load edge cost g(s, a, s') >= MIN_STUDY_COST_PER_HOUR.
    Combines difficulty, energy mismatch, learned peak/procrastination slot, and P(completion).
    """
    hour_24 = (problem["start_hour"] + slot_idx) % 24
    tod = _hour_to_slot(hour_24)
    diff = item["diff"]
    diff_bucket = _diff_to_bucket(diff)
    energy_label = ENERGY_LABELS[energy]

    base = 0.8 + 0.35 * diff

    # Learned cognitive pattern alignment
    if tod == problem["peak_slot"]:
        slot_adj = -0.30 if diff >= 4 else -0.10
    elif tod == problem["procrastination_slot"]:
        slot_adj = 1.40 if diff >= 4 else 0.70
    else:
        slot_adj = 0.25 if diff >= 4 else 0.10

    # Fatigue mismatch penalty
    if energy == 0:
        fatigue_adj = 2.10 if diff >= 4 else 0.65
    elif energy == 1:
        fatigue_adj = 0.65 if diff >= 4 else 0.15
    else:
        fatigue_adj = 0.0

    # Exam mode gives slight priority boost (lower effective cost) to hard subjects during peak
    exam_adj = -0.25 if (problem["exam_mode"] and diff >= 4 and energy == 2) else 0.0

    # Conditional probability penalty from Bayesian model
    prob_adj = 0.0
    if problem["prob_fn"] is not None:
        p_comp = float(problem["prob_fn"](tod, diff_bucket, energy_label))
        prob_adj = (1.0 - max(0.05, min(0.99, p_comp))) * 1.8

    cost = base + slot_adj + fatigue_adj + exam_adj + prob_adj
    return round(max(MIN_STUDY_COST_PER_HOUR, cost), 3)


def _get_successors(
    state: Tuple[int, Tuple[int, ...], int],
    problem: Dict[str, Any],
) -> List[Tuple[Tuple[int, Tuple[int, ...], int], Dict[str, Any], float]]:
    """Generates valid successor states: studying an available subject block or taking a Break."""
    slot_idx, remaining, energy = state
    if _is_goal(state, problem["max_hours"]):
        return []

    items = problem["items"]
    successors = []
    hour_24 = (problem["start_hour"] + slot_idx) % 24
    time_range = f"{hour_24:02d}:00 - {(hour_24 + 1) % 24:02d}:00"

    # Study actions for subjects with remaining blocks
    for idx, rem in enumerate(remaining):
        if rem <= 0:
            continue
        item = items[idx]
        next_rem = list(remaining)
        next_rem[idx] = rem - 1

        # Hard tasks drain energy faster
        drain = 1 if item["diff"] >= 4 or energy == 2 else 0
        next_energy = max(0, energy - drain)
        cost = _step_cognitive_cost(problem, slot_idx, item, energy)
        action = {
            "type": "study",
            "subject_name": item["subject_name"],
            "time_range": time_range,
            "hours": 1.0,
            "diff": item["diff"],
            "color": item["color"],
            "is_break": False,
            "lectures": item["lectures"],
            "step_cost": cost,
            "energy_before": ENERGY_LABELS[energy],
        }
        successors.append(((slot_idx + 1, tuple(next_rem), next_energy), action, cost))

    # Recovery Break action (available if energy < 2 and there is still work left)
    if energy < 2 and sum(remaining) > 0:
        next_energy = min(2, energy + 1)
        break_cost = 0.85 if energy == 0 else 1.45
        if problem["drop_detected"]:
            break_cost = max(MIN_STUDY_COST_PER_HOUR, break_cost - 0.15)
        action = {
            "type": "break",
            "subject_name": "استراحة تعافي (Break)",
            "time_range": time_range,
            "hours": 1.0,
            "diff": 1,
            "color": "#16a34a",
            "is_break": True,
            "lectures": [],
            "step_cost": round(break_cost, 3),
            "energy_before": ENERGY_LABELS[energy],
        }
        successors.append(((slot_idx + 1, remaining, next_energy), action, round(break_cost, 3)))

    return successors


def _format_search_result(
    algorithm_name: str,
    actions: List[Dict[str, Any]],
    total_g: float,
    final_h: float,
    nodes_expanded: int,
    max_frontier: int,
    elapsed_ms: float,
    is_optimal: bool,
) -> Dict[str, Any]:
    path_trace = [
        f"{a['time_range']}: {a['subject_name']} (cost={a['step_cost']}, energy={a['energy_before']})"
        for a in actions
    ]
    return {
        "algorithm": algorithm_name,
        "sessions": actions,
        "total_cost_g": round(total_g, 2),
        "final_h": round(final_h, 2),
        "nodes_expanded": nodes_expanded,
        "max_frontier_size": max_frontier,
        "runtime_ms": round(elapsed_ms, 3),
        "is_optimal": is_optimal,
        "steps": len(actions),
        "path_trace": path_trace,
    }


def _evaluate_plan_cost(actions: List[Dict[str, Any]]) -> float:
    return round(sum(float(a["step_cost"]) for a in actions), 2)


# =====================================================================
# 1. UNINFORMED SEARCH: BFS (FIFO Queue via collections.deque)
# =====================================================================

def bfs_schedule(problem: Dict[str, Any], max_expansions: int = 2500) -> Dict[str, Any]:
    t0 = time.perf_counter()
    start_state = (0, problem["init_remaining"], problem["init_energy"])
    queue = deque([(start_state, [], 0.0)])
    visited = {start_state}
    nodes_expanded = 0
    max_frontier = 1

    best_actions: List[Dict[str, Any]] = []
    best_g = 0.0
    best_state = start_state

    while queue and nodes_expanded < max_expansions:
        max_frontier = max(max_frontier, len(queue))
        state, actions, g_cost = queue.popleft()  # Proper FIFO dequeue
        nodes_expanded += 1

        if _is_goal(state, problem["max_hours"]):
            best_actions = actions
            best_g = g_cost
            best_state = state
            break

        if len(actions) >= len(best_actions):
            best_actions, best_g, best_state = actions, g_cost, state

        for next_state, action, step_cost in _get_successors(state, problem):
            if next_state not in visited:
                visited.add(next_state)
                queue.append((next_state, actions + [action], g_cost + step_cost))

    elapsed = (time.perf_counter() - t0) * 1000.0
    return _format_search_result(
        "BFS (Queue / FIFO)",
        best_actions,
        _evaluate_plan_cost(best_actions),
        _heuristic(best_state, problem["max_hours"]),
        nodes_expanded,
        max_frontier,
        elapsed,
        is_optimal=False,  # Optimal only in unweighted graphs, not weighted cognitive cost
    )


# =====================================================================
# 2. UNINFORMED SEARCH: DFS (LIFO Stack)
# =====================================================================

def dfs_schedule(problem: Dict[str, Any], max_expansions: int = 2500) -> Dict[str, Any]:
    t0 = time.perf_counter()
    start_state = (0, problem["init_remaining"], problem["init_energy"])
    stack: List[Tuple[Any, List[Dict[str, Any]], float]] = [(start_state, [], 0.0)]
    visited = set()
    nodes_expanded = 0
    max_frontier = 1

    best_actions: List[Dict[str, Any]] = []
    best_g = 0.0
    best_state = start_state

    while stack and nodes_expanded < max_expansions:
        max_frontier = max(max_frontier, len(stack))
        state, actions, g_cost = stack.pop()  # LIFO pop
        if state in visited:
            continue
        visited.add(state)
        nodes_expanded += 1

        if _is_goal(state, problem["max_hours"]):
            best_actions = actions
            best_g = g_cost
            best_state = state
            break

        if len(actions) >= len(best_actions):
            best_actions, best_g, best_state = actions, g_cost, state

        # Reverse so first successor is popped first
        for next_state, action, step_cost in reversed(_get_successors(state, problem)):
            if next_state not in visited:
                stack.append((next_state, actions + [action], g_cost + step_cost))

    elapsed = (time.perf_counter() - t0) * 1000.0
    return _format_search_result(
        "DFS (Stack / LIFO)",
        best_actions,
        _evaluate_plan_cost(best_actions),
        _heuristic(best_state, problem["max_hours"]),
        nodes_expanded,
        max_frontier,
        elapsed,
        is_optimal=False,
    )


# =====================================================================
# 3. INFORMED SEARCH: GREEDY BEST-FIRST SEARCH  f(n) = h(n)
# =====================================================================

def greedy_schedule(problem: Dict[str, Any], max_expansions: int = 2500) -> Dict[str, Any]:
    t0 = time.perf_counter()
    start_state = (0, problem["init_remaining"], problem["init_energy"])
    counter = 0
    heap: List[Tuple[float, int, Any, List[Dict[str, Any]], float]] = [
        (_heuristic(start_state, problem["max_hours"]), counter, start_state, [], 0.0)
    ]
    visited = set()
    nodes_expanded = 0
    max_frontier = 1

    best_actions: List[Dict[str, Any]] = []
    best_state = start_state

    while heap and nodes_expanded < max_expansions:
        max_frontier = max(max_frontier, len(heap))
        _, _, state, actions, g_cost = heapq.heappop(heap)
        if state in visited:
            continue
        visited.add(state)
        nodes_expanded += 1

        if _is_goal(state, problem["max_hours"]):
            best_actions = actions
            best_state = state
            break

        if len(actions) >= len(best_actions):
            best_actions, best_state = actions, state

        for next_state, action, step_cost in _get_successors(state, problem):
            if next_state not in visited:
                counter += 1
                h_val = _heuristic(next_state, problem["max_hours"])
                heapq.heappush(heap, (h_val, counter, next_state, actions + [action], g_cost + step_cost))

    elapsed = (time.perf_counter() - t0) * 1000.0
    return _format_search_result(
        "Greedy Best-First (f = h)",
        best_actions,
        _evaluate_plan_cost(best_actions),
        _heuristic(best_state, problem["max_hours"]),
        nodes_expanded,
        max_frontier,
        elapsed,
        is_optimal=False,
    )


# =====================================================================
# 4. INFORMED OPTIMAL SEARCH: A* SEARCH  f(n) = g(n) + h(n)
# =====================================================================

def a_star_schedule(problem: Dict[str, Any], max_expansions: int = 3500) -> Dict[str, Any]:
    t0 = time.perf_counter()
    start_state = (0, problem["init_remaining"], problem["init_energy"])
    start_h = _heuristic(start_state, problem["max_hours"])
    counter = 0
    heap: List[Tuple[float, float, int, Any, List[Dict[str, Any]]]] = [
        (start_h, 0.0, counter, start_state, [])
    ]
    best_g_seen: Dict[Any, float] = {start_state: 0.0}
    nodes_expanded = 0
    max_frontier = 1

    best_actions: List[Dict[str, Any]] = []
    best_state = start_state
    found_goal = False

    while heap and nodes_expanded < max_expansions:
        max_frontier = max(max_frontier, len(heap))
        f_val, g_cost, _, state, actions = heapq.heappop(heap)
        if g_cost > best_g_seen.get(state, float("inf")) + 1e-9:
            continue
        nodes_expanded += 1

        if _is_goal(state, problem["max_hours"]):
            best_actions = actions
            best_state = state
            found_goal = True
            break

        if len(actions) >= len(best_actions):
            best_actions, best_state = actions, state

        for next_state, action, step_cost in _get_successors(state, problem):
            new_g = round(g_cost + step_cost, 4)
            if new_g < best_g_seen.get(next_state, float("inf")) - 1e-9:
                best_g_seen[next_state] = new_g
                h_val = _heuristic(next_state, problem["max_hours"])
                new_f = round(new_g + h_val, 4)
                counter += 1
                heapq.heappush(heap, (new_f, new_g, counter, next_state, actions + [action]))

    elapsed = (time.perf_counter() - t0) * 1000.0
    return _format_search_result(
        "A* Search (f = g + h)",
        best_actions,
        _evaluate_plan_cost(best_actions),
        _heuristic(best_state, problem["max_hours"]),
        nodes_expanded,
        max_frontier,
        elapsed,
        is_optimal=found_goal,
    )


def run_search_algorithm(algorithm: str, problem: Dict[str, Any]) -> Dict[str, Any]:
    norm = (algorithm or "A* Search").strip().lower()
    if norm in ("bfs", "bfs (queue / fifo)"):
        return bfs_schedule(problem)
    if norm in ("dfs", "dfs (stack / lifo)"):
        return dfs_schedule(problem)
    if norm in ("greedy", "greedy best-first", "greedy best-first search", "greedy best-first (f = h)"):
        return greedy_schedule(problem)
    return a_star_schedule(problem)


def compare_all_algorithms(problem: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Runs all 4 course search algorithms on the EXACT same problem for fair comparison."""
    return [
        a_star_schedule(problem),
        greedy_schedule(problem),
        bfs_schedule(problem),
        dfs_schedule(problem),
    ]


# =====================================================================
# 5. ADVERSARIAL DECISION MAKING: MINIMAX
# =====================================================================

DEFAULT_MINIMAX_TREE: Dict[str, List[str]] = {
    "Start_Day": ["Heavy_First", "Delay_Heavy"],
    "Heavy_First": ["Heavy_HighFocus", "Heavy_Fatigue"],
    "Delay_Heavy": ["Delay_HighFocus", "Delay_Fatigue"],
}


def minimax(
    node: str,
    depth: int,
    is_maximizing: bool,
    tree: Dict[str, List[str]],
    scores: Dict[str, float],
) -> float:
    """
    Recursive Minimax:
    - MAX (Student) selects strategy maximizing guaranteed score.
    - MIN (Fatigue / Procrastination) selects worst-case energy drop.
    """
    if node not in tree:
        return scores[node]

    if is_maximizing:
        best_score = float("-inf")
        for child in tree.get(node, []):
            best_score = max(best_score, minimax(child, depth + 1, False, tree, scores))
        return best_score
    else:
        best_score = float("inf")
        for child in tree.get(node, []):
            best_score = min(best_score, minimax(child, depth + 1, True, tree, scores))
        return best_score


def evaluate_minimax_strategy(
    energy_state: str,
    completion_prob_high: float = 0.85,
    completion_prob_low: float = 0.35,
    drop_detected: bool = False,
) -> Dict[str, Any]:
    """
    Builds a personalized Minimax game tree whose payoffs react genuinely to energy state,
    completion probabilities, and behavioral drop detection.
    """
    p_hi = max(0.05, min(0.99, float(completion_prob_high)))
    p_lo = max(0.05, min(0.99, float(completion_prob_low)))

    # When fatigued or experiencing a Drop, forcing heavy work first carries a heavy burnout penalty.
    burnout_penalty = 38.0 if (energy_state == "Tired / Low Energy" or drop_detected) else 0.0

    scores = {
        "Heavy_HighFocus": round(72.0 + 28.0 * p_hi - 0.3 * burnout_penalty, 1),
        "Heavy_Fatigue": round(52.0 + 30.0 * p_lo - burnout_penalty, 1),
        "Delay_HighFocus": round(64.0 + 22.0 * p_hi, 1),
        "Delay_Fatigue": round(46.0 + 26.0 * p_lo, 1),
    }

    best_score = minimax("Start_Day", 0, True, DEFAULT_MINIMAX_TREE, scores)
    heavy_worst = minimax("Heavy_First", 1, False, DEFAULT_MINIMAX_TREE, scores)
    delay_worst = minimax("Delay_Heavy", 1, False, DEFAULT_MINIMAX_TREE, scores)

    optimal_branch = "Heavy_First" if heavy_worst >= delay_worst else "Delay_Heavy"

    if optimal_branch == "Heavy_First":
        recommendation = (
            "Minimax اختار فرع Heavy_First: ابدأ بالمواد الثقيلة فوراً خلال ذروة تركيزك "
            f"لضمان أعلى حد أدنى للإنجاز ({heavy_worst} مقابل {delay_worst})."
        )
    else:
        recommendation = (
            "Minimax اختار فرع Delay_Heavy: ابدأ باستراحة تعافي ومراجعة خفيفة قبل المهام الثقيلة "
            f"لتفادي عقوبة الإرهاق والتسويف ({delay_worst} مقابل {heavy_worst})."
        )

    return {
        "best_guaranteed_score": best_score,
        "heavy_first_min_score": heavy_worst,
        "delay_heavy_min_score": delay_worst,
        "optimal_branch": optimal_branch,
        "leaf_scores": scores,
        "recommendation": recommendation,
    }
