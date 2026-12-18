"""
stochastic_model.py
Stochastic Cognitive-Load Modeling using NumPy & standard-library math.

1. ConditionalCompletionModel:
   P(Task Completion | Time of Day, Task Difficulty, Energy Level)
   learned dynamically from the student's historical study logs using a
   Beta-Binomial conjugate update blended with a logistic cognitive prior.

2. CognitiveMDP:
   Markov Decision Process solved via Value Iteration:
   - States: Active_Peak, Normal, Fatigued, Behind
   - Actions: Heavy_Task, Medium_Task, Light_Review, Take_Break
   - Computes optimal policy pi*(s), state values V*(s), and Burnout/Behind Risk.
"""

import math
from typing import Dict, List, Any
import numpy as np


TIME_SLOTS = ["Morning", "Afternoon", "Evening", "Night"]
DIFFICULTIES = ["Hard", "Medium", "Easy"]
ENERGY_LEVELS = ["High", "Medium", "Low"]

MDP_STATES = ["Active_Peak", "Normal", "Fatigued", "Behind"]
MDP_ACTIONS = ["Heavy_Task", "Medium_Task", "Light_Review", "Take_Break"]


class ConditionalCompletionModel:
    """
    Estimates P(Task Completion | Time of Day, Task Difficulty, Energy Level)
    by blending a logistic prior with the student's observed completion logs
    via Beta-Binomial smoothing.
    """

    def __init__(self, prior_strength: float = 2.0):
        self.prior_strength = prior_strength

    @staticmethod
    def _prior_probability(time_of_day: str, difficulty: str, energy_level: str) -> float:
        time_bias = {"Morning": 0.6, "Afternoon": 0.25, "Evening": 0.0, "Night": -0.55}.get(
            time_of_day, 0.0
        )
        diff_bias = {"Easy": 1.1, "Medium": 0.2, "Hard": -0.65}.get(difficulty, 0.0)
        energy_bias = {"High": 1.25, "Medium": 0.15, "Low": -1.15}.get(energy_level, 0.0)

        logit = time_bias + diff_bias + energy_bias
        return 1.0 / (1.0 + math.exp(-logit))

    def predict(
        self,
        logs: List[Dict[str, Any]],
        time_of_day: str,
        difficulty: str,
        energy_level: str,
    ) -> float:
        """Computes posterior P(Completion = 1 | time_of_day, difficulty, energy_level)."""
        prior_p = self._prior_probability(time_of_day, difficulty, energy_level)

        matched = [
            row
            for row in logs
            if row["time_of_day"] == time_of_day
            and row["task_difficulty"] == difficulty
            and row["energy_level"] == energy_level
        ]
        n = len(matched)
        k = sum(1 for row in matched if row["completed"])

        alpha_0 = prior_p * self.prior_strength
        beta_0 = (1.0 - prior_p) * self.prior_strength
        posterior = (k + alpha_0) / (n + alpha_0 + beta_0)
        return round(float(posterior), 4)

    def build_energy_curve(self, logs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Builds a daily energy & completion-probability curve across the 4 time slots."""
        default_focus = {"Morning": 82.0, "Afternoon": 68.0, "Evening": 58.0, "Night": 42.0}
        curve = []

        for slot in TIME_SLOTS:
            slot_logs = [r for r in logs if r["time_of_day"] == slot]
            if slot_logs:
                avg_focus = float(np.mean([r["focus_score"] for r in slot_logs]))
                completion_rate = float(np.mean([1.0 if r["completed"] else 0.0 for r in slot_logs]))
            else:
                avg_focus = default_focus[slot]
                completion_rate = self._prior_probability(slot, "Medium", "Medium")

            p_hard_high = self.predict(logs, slot, "Hard", "High")
            p_hard_low = self.predict(logs, slot, "Hard", "Low")

            curve.append(
                {
                    "time_of_day": slot,
                    "avg_focus": round(avg_focus, 1),
                    "observed_logs": len(slot_logs),
                    "observed_completion_rate": round(completion_rate * 100.0, 1),
                    "p_hard_high_energy": round(p_hard_high * 100.0, 1),
                    "p_hard_low_energy": round(p_hard_low * 100.0, 1),
                }
            )

        return curve


class CognitiveMDP:
    """
    Markov Decision Process (MDP) for Stochastic Cognitive-Load Scheduling.
    Uses Value Iteration to find the optimal action policy pi*(s) that maximizes
    academic achievement while minimizing burnout and falling-behind risk.
    """

    def __init__(self, gamma: float = 0.9, theta: float = 1e-5):
        self.gamma = gamma
        self.theta = theta

    def solve(
        self,
        p_complete_high: float,
        p_complete_low: float,
    ) -> Dict[str, Any]:
        """Runs Value Iteration over MDP_STATES x MDP_ACTIONS."""
        p_hi = max(0.05, min(0.99, float(p_complete_high)))
        p_lo = max(0.05, min(0.99, float(p_complete_low)))

        n_states = len(MDP_STATES)
        n_actions = len(MDP_ACTIONS)

        T = np.zeros((n_states, n_actions, n_states), dtype=float)
        R = np.zeros((n_states, n_actions), dtype=float)

        # States: 0=Active_Peak, 1=Normal, 2=Fatigued, 3=Behind
        # Actions: 0=Heavy_Task, 1=Medium_Task, 2=Light_Review, 3=Take_Break

        # From Active_Peak (0) — each row sums explicitly to 1.0
        T[0, 0] = [0.25 * p_hi, 0.50, 0.15 + 0.15 * (1.0 - p_hi), 0.10 * (1.0 - p_hi) + 0.10 * p_hi]
        R[0, 0] = 95.0 * p_hi - 10.0 * (1.0 - p_hi)

        T[0, 1] = [0.35, 0.50, 0.12, 0.03]
        R[0, 1] = 65.0

        T[0, 2] = [0.45, 0.45, 0.05, 0.05]
        R[0, 2] = 35.0

        T[0, 3] = [0.65, 0.25, 0.02, 0.08]
        R[0, 3] = 10.0

        # From Normal (1)
        T[1, 0] = [0.10, 0.40 * p_hi, 0.40, 0.10 + 0.40 * (1.0 - p_hi)]
        R[1, 0] = 75.0 * p_hi - 20.0 * (1.0 - p_hi)

        T[1, 1] = [0.15, 0.55, 0.22, 0.08]
        R[1, 1] = 62.0

        T[1, 2] = [0.25, 0.55, 0.12, 0.08]
        R[1, 2] = 40.0

        T[1, 3] = [0.50, 0.38, 0.05, 0.07]
        R[1, 3] = 15.0

        # From Fatigued (2)
        T[2, 0] = [0.02, 0.10, 0.58, 0.30]
        R[2, 0] = 25.0 * p_lo - 45.0 * (1.0 - p_lo)

        T[2, 1] = [0.05, 0.25, 0.50, 0.20]
        R[2, 1] = 30.0 * p_lo - 15.0

        T[2, 2] = [0.15, 0.40, 0.35, 0.10]
        R[2, 2] = 38.0

        T[2, 3] = [0.35, 0.48, 0.12, 0.05]
        R[2, 3] = 48.0

        # From Behind (3)
        T[3, 0] = [0.10, 0.30 * p_hi, 0.35, 0.25 + 0.30 * (1.0 - p_hi)]
        R[3, 0] = 70.0 * p_hi - 30.0

        T[3, 1] = [0.12, 0.42, 0.26, 0.20]
        R[3, 1] = 58.0

        T[3, 2] = [0.15, 0.45, 0.20, 0.20]
        R[3, 2] = 36.0

        T[3, 3] = [0.30, 0.40, 0.10, 0.20]
        R[3, 3] = 20.0

        # Guard normalization
        T = T / T.sum(axis=2, keepdims=True)

        V = np.zeros(n_states, dtype=float)
        iterations = 0

        while True:
            iterations += 1
            Q = R + self.gamma * np.einsum("ijk,k->ij", T, V)
            V_new = np.max(Q, axis=1)
            if np.max(np.abs(V_new - V)) < self.theta or iterations > 500:
                V = V_new
                break
            V = V_new

        Q_final = R + self.gamma * np.einsum("ijk,k->ij", T, V)
        policy_indices = np.argmax(Q_final, axis=1)

        policy = {}
        for idx, state in enumerate(MDP_STATES):
            best_action = MDP_ACTIONS[int(policy_indices[idx])]
            risk_prob = float(T[idx, int(policy_indices[idx]), 2] + T[idx, int(policy_indices[idx]), 3])
            policy[state] = {
                "optimal_action": best_action,
                "state_value": round(float(V[idx]), 2),
                "burnout_or_behind_risk_pct": round(risk_prob * 100.0, 1),
            }

        # Include all 4 states (Active_Peak, Normal, Fatigued, Behind)
        overall_risk = round(
            float(
                0.20 * policy["Active_Peak"]["burnout_or_behind_risk_pct"]
                + 0.30 * policy["Normal"]["burnout_or_behind_risk_pct"]
                + 0.30 * policy["Fatigued"]["burnout_or_behind_risk_pct"]
                + 0.20 * policy["Behind"]["burnout_or_behind_risk_pct"]
            ),
            1,
        )

        return {
            "iterations": iterations,
            "gamma": self.gamma,
            "policy": policy,
            "overall_burnout_risk_pct": overall_risk,
        }
