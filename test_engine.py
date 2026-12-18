"""
test_engine.py
Automated verification tests for Study Scheduler AI v3.0.
Run: python test_engine.py
"""

import os
import tempfile

import agents
import ai_engine
import database
import stochastic_model


def test_heuristic_admissibility_and_optimality():
    items = [
        {"subject_name": "Math 3", "diff": 5, "blocks": 2, "color": "#b91c1c"},
        {"subject_name": "Data Structures", "diff": 4, "blocks": 2, "color": "#15803d"},
        {"subject_name": "Logic", "diff": 2, "blocks": 1, "color": "#0f766e"},
    ]
    problem = ai_engine.build_day_problem(
        day_items=items,
        start_hour=9,
        max_hours=5,
        energy_state="High Focus",
        peak_slot="Morning",
        procrastination_slot="Night",
    )

    comp = ai_engine.compare_all_algorithms(problem)
    assert len(comp) == 4, "Expected all 4 algorithms (A*, Greedy, BFS, DFS)"
    astar = comp[0]
    assert astar["algorithm"].startswith("A*")
    assert astar["is_optimal"] is True

    # Verify h(start) <= optimal total cost (admissibility check)
    start_state = (0, problem["init_remaining"], problem["init_energy"])
    h_start = ai_engine._heuristic(start_state, problem["max_hours"])
    assert h_start <= astar["total_cost_g"], f"Heuristic {h_start} > optimal cost {astar['total_cost_g']}"

    # Verify A* cost <= Greedy, BFS, DFS costs
    for other in comp[1:]:
        assert astar["total_cost_g"] <= other["total_cost_g"] + 1e-6, (
            f"A* ({astar['total_cost_g']}) was worse than {other['algorithm']} ({other['total_cost_g']})"
        )
    print("[PASS] Heuristic admissibility & A* optimality over Greedy/BFS/DFS")


def test_minimax_switches_branches():
    hi = ai_engine.evaluate_minimax_strategy("High Focus", 0.88, 0.45, drop_detected=False)
    lo = ai_engine.evaluate_minimax_strategy("Tired / Low Energy", 0.65, 0.25, drop_detected=True)
    assert hi["optimal_branch"] == "Heavy_First", f"Expected Heavy_First, got {hi['optimal_branch']}"
    assert lo["optimal_branch"] == "Delay_Heavy", f"Expected Delay_Heavy, got {lo['optimal_branch']}"
    assert "Heavy_First" in hi["recommendation"]
    assert "Delay_Heavy" in lo["recommendation"]
    print("[PASS] Minimax genuinely switches branches based on energy & Drop detection")


def test_mdp_and_behavioral_drop_on_demo_accounts():
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tf:
        tmp_db = tf.name
    try:
        database.init_db(tmp_db)
        tracker = agents.BehavioralTrackerAgent()
        model = stochastic_model.ConditionalCompletionModel()
        mdp = stochastic_model.CognitiveMDP()

        # Check Omar (Peak) vs Salma (Drop)
        conn = database.get_connection(tmp_db)
        cur = conn.cursor()
        cur.execute("SELECT id, username FROM users")
        users = {r["username"]: r["id"] for r in cur.fetchall()}
        conn.close()

        omar_logs = database.get_study_logs(users["omar_peak"], tmp_db)
        salma_logs = database.get_study_logs(users["salma_drop"], tmp_db)

        omar_beh = tracker.analyze_week(omar_logs)
        salma_beh = tracker.analyze_week(salma_logs)
        assert omar_beh["drop_detected"] is False, "Omar should NOT trigger a Drop"
        assert salma_beh["drop_detected"] is True, "Salma SHOULD trigger a Drop"

        omar_subjs = database.get_subjects(users["omar_peak"], tmp_db)
        weekly = tracker.build_weekly_schedule(
            subjects=omar_subjs,
            lectures=[],
            behavior=omar_beh,
            daily_hours=5,
            start_hour=9,
            energy_state="High Focus",
            algorithm="A* Search",
            exam_mode=True,
        )
        assert weekly["search_summary"]["total_nodes_expanded"] > 0
        assert len(weekly["search_summary"]["comparison"]) == 4

        p_hi = model.predict(salma_logs, "Morning", "Hard", "High")
        p_lo = model.predict(salma_logs, "Night", "Hard", "Low")
        mdp_res = mdp.solve(p_hi, p_lo)
        assert "Behind" in mdp_res["policy"]
        assert 0.0 <= mdp_res["overall_burnout_risk_pct"] <= 100.0
        print("[PASS] Demo accounts, weekly A* scheduling, Drop detection, and MDP")
    finally:
        if os.path.exists(tmp_db):
            os.remove(tmp_db)


if __name__ == "__main__":
    test_heuristic_admissibility_and_optimality()
    test_minimax_switches_branches()
    test_mdp_and_behavioral_drop_on_demo_accounts()
    print("\nALL TESTS PASSED SUCCESSFULLY.")
