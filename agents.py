"""
agents.py
Two-Agent AI System for the Cognitive-Load Study Scheduler:

1. GeminiLectureAgent (Agent 1 - "Gemini Brain"):
   Extracts content from uploaded lecture files (PDF, TXT, MD), calls Google Gemini
   (gemini-2.5-flash when GEMINI_API_KEY is set, with a deterministic local analyzer
   fallback when offline), estimates natural difficulty (1-5), and compares it against
   the student's self-rated difficulty to adjust required study time.

2. BehavioralTrackerAgent (Agent 2 - 7-Day Habit & Drop-Detection Agent):
   Analyzes the student's 7-day behavioral logs (focus scores, completion rates,
   peak & procrastination time slots), detects Daily/Weekly Drops, and builds the
   Weekly Schedule (Saturday to Friday) DIRECTLY using AI Search Algorithms
   (A* Search, Greedy Best-First, BFS, DFS) from ai_engine.py.
"""

import io
import json
from datetime import date
import math
import os
import re
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

import ai_engine

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None


HARD_KEYWORDS = {
    "proof", "theorem", "lemma", "integral", "derivative", "eigenvalue",
    "matrix", "complexity", "np-complete", "recursion", "dynamic programming",
    "markov", "bellman", "heuristic", "admissible", "minimax", "alpha-beta",
    "probability", "bayesian", "gradient", "differential", "algorithm",
    "graph", "dijkstra", "backtracking", "stochastic", "convergence",
}

WEEK_DAYS = [
    "السبت",
    "الأحد",
    "الاثنين",
    "الثلاثاء",
    "الأربعاء",
    "الخميس",
    "الجمعة",
]


def _load_backend_gemini_key() -> str:
    env_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key
    env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if os.path.exists(env_path):
        try:
            with open(env_path, "r", encoding="utf-8") as ef:
                for line in ef:
                    stripped = line.strip()
                    if stripped.startswith("GEMINI_API_KEY="):
                        return stripped.split("=", 1)[1].strip().strip('"').strip("'")
        except OSError:
            pass
    return ""


class GeminiLectureAgent:
    """Agent 1: Analyzes uploaded lecture files using Gemini (or local fallback analyzer)."""

    def __init__(self) -> None:
        self.api_key = _load_backend_gemini_key()
        self.model = "gemini-2.5-flash"

    def extract_text(self, file_bytes: bytes, filename: str) -> Tuple[str, int]:
        lower = filename.lower()
        if lower.endswith(".pdf"):
            if PdfReader is not None:
                try:
                    reader = PdfReader(io.BytesIO(file_bytes))
                    total_pages = len(reader.pages)
                    pages_to_read = reader.pages[:15]
                    chunks = [page.extract_text() or "" for page in pages_to_read]
                    return "\n".join(chunks).strip(), max(1, total_pages)
                except Exception:
                    pass
            return "", max(1, len(file_bytes) // 15000)

        try:
            text = file_bytes.decode("utf-8", errors="ignore")
        except Exception:
            text = ""
        pages_est = max(1, len(text.splitlines()) // 40)
        return text.strip(), pages_est

    def _call_gemini(self, text_sample: str, filename: str, pages: int, api_key: str = "") -> Dict[str, Any]:
        prompt = (
            "You are an expert Computer Science & Math university teaching assistant. "
            "Analyze the following lecture excerpt and respond ONLY with valid JSON containing:\n"
            '{"natural_difficulty": <int 1-5>, "recommended_minutes": <int 30-360>, '
            '"key_topics": [<up to 4 short topic strings>], '
            '"reasoning": "<1-2 concise sentences explaining why this difficulty was assigned>"}\n\n'
            f"Filename: {filename} ({pages} pages)\n"
            f"Excerpt:\n{text_sample[:4500]}"
        )
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent?key={api_key or self.api_key}"
        )
        body = json.dumps(
            {
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0.2},
            }
        ).encode("utf-8")

        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            payload = json.loads(resp.read().decode("utf-8"))

        raw_text = payload["candidates"][0]["content"]["parts"][0]["text"]
        match = re.search(r"\{.*\}", raw_text, re.DOTALL)
        if not match:
            raise ValueError("Gemini did not return JSON.")
        parsed = json.loads(match.group(0))
        return {
            "natural_difficulty": max(1, min(5, int(parsed.get("natural_difficulty", 3)))),
            "recommended_minutes": max(30, min(360, int(parsed.get("recommended_minutes", pages * 12)))),
            "key_topics": list(parsed.get("key_topics", []))[:4],
            "ai_reasoning": str(parsed.get("reasoning", "Analyzed via Gemini 2.5 Flash.")),
            "engine_used": "Gemini 2.5 Flash",
        }

    def _local_heuristic_analysis(self, text: str, filename: str, pages: int) -> Dict[str, Any]:
        words = re.findall(r"[a-zA-Z0-9_\-]+", text.lower())
        word_count = len(words)
        hard_hits = sum(1 for kw in HARD_KEYWORDS if kw in text.lower())
        math_symbols = len(re.findall(r"[=+\-*/^∑∫≤≥→]|O\(", text))

        score = 2.0
        if pages >= 15 or word_count > 2500:
            score += 1.0
        if hard_hits >= 4:
            score += 1.0
        if hard_hits >= 9 or math_symbols >= 20:
            score += 1.0
        if any(tag in filename.lower() for tag in ["math", "algo", "a*", "mdp", "minimax", "proof"]):
            score += 0.5

        natural_diff = max(1, min(5, int(round(score))))
        rec_minutes = max(30, min(300, pages * (10 + natural_diff * 2)))
        rec_minutes = max(30, int(round(rec_minutes / 30.0) * 30))

        found_topics = [kw for kw in sorted(HARD_KEYWORDS) if kw in text.lower()][:4]
        if not found_topics:
            found_topics = [filename.rsplit(".", 1)[0]]

        rec_hours = round(rec_minutes / 60.0, 1)
        reasoning = (
            f"تم تحليل {pages} صفحة ({word_count} كلمة) ورصد {hard_hits} مصطلحاً علمياً متقدماً، "
            f"الصعوبة الطبيعية {natural_diff}/5 والوقت الطبيعي المقترح {rec_hours} ساعة."
        )
        return {
            "natural_difficulty": natural_diff,
            "recommended_minutes": int(rec_minutes),
            "key_topics": found_topics,
            "ai_reasoning": reasoning,
            "engine_used": "Gemini Brain (Local Fallback Analyzer)",
        }

    def analyze_lecture(
        self,
        file_bytes: bytes,
        filename: str,
        user_difficulty: int,
        api_key: str = "",
    ) -> Dict[str, Any]:
        text, pages = self.extract_text(file_bytes, filename)
        if not text or len(text.split()) < 20:
            raise ValueError("تعذر استخراج نص كافٍ من الملف. تأكد أنه PDF نصي غير مشفر أو ارفع ملف TXT.")

        effective_key = (api_key or self.api_key).strip()
        if effective_key and text:
            try:
                analysis = self._call_gemini(text, filename, pages, api_key=effective_key)
            except Exception:
                analysis = self._local_heuristic_analysis(text, filename, pages)
        else:
            analysis = self._local_heuristic_analysis(text, filename, pages)

        nat_diff = analysis["natural_difficulty"]
        rec_mins = analysis["recommended_minutes"]
        diff_gap = user_difficulty - nat_diff

        if diff_gap > 0:
            multiplier = 1.0 + 0.30 * diff_gap
            adjusted_mins = int(round((rec_mins * multiplier) / 30.0) * 30)
            level_assessment = (
                f"تقييمك ({user_difficulty}/5) أعلى من الصعوبة الطبيعية ({nat_diff}/5) — "
                f"تحتاج دعماً إضافياً، تم زيادة الوقت إلى {round(adjusted_mins / 60.0, 1)} ساعة."
            )
        elif diff_gap < 0:
            multiplier = max(0.75, 1.0 + 0.12 * diff_gap)
            adjusted_mins = max(30, int(round((rec_mins * multiplier) / 30.0) * 30))
            level_assessment = (
                f"تقييمك ({user_difficulty}/5) أقل من الصعوبة الطبيعية ({nat_diff}/5) — "
                f"مستواك متقدم في هذا الجزء ({round(adjusted_mins / 60.0, 1)} ساعة)."
            )
        else:
            adjusted_mins = rec_mins
            level_assessment = (
                f"تقييمك ({user_difficulty}/5) مطابق للصعوبة الطبيعية ({nat_diff}/5) — "
                f"مستواك متوازن ({round(adjusted_mins / 60.0, 1)} ساعة)."
            )

        return {
            "filename": filename,
            "pages": pages,
            "natural_difficulty": nat_diff,
            "user_difficulty": user_difficulty,
            "recommended_minutes": rec_mins,
            "adjusted_minutes": adjusted_mins,
            "level_assessment": level_assessment,
            "key_topics": analysis["key_topics"],
            "ai_reasoning": analysis["ai_reasoning"],
            "engine_used": analysis["engine_used"],
        }


class BehavioralTrackerAgent:
    """
    Agent 2: Learns the student's 7-day behavioral habits, detects daily/weekly drops,
    and builds a Weekly Schedule (Saturday -> Friday) using real AI Search Algorithms.
    """

    def analyze_week(self, logs: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not logs:
            return {
                "has_week_data": False,
                "days_tracked": 0,
                "total_sessions": 0,
                "baseline_focus": 75.0,
                "recent_focus": 75.0,
                "completion_rate_pct": 75.0,
                "drop_detected": False,
                "drop_type": "None",
                "drop_message": "لا توجد بيانات أسبوعية كافية بعد — سجّل جلساتك ليتعلم النظام نمطك.",
                "peak_slot": "Morning",
                "procrastination_slot": "Night",
                "slot_stats": {},
            }

        chron = list(logs)
        unique_days = len({row["log_date"] for row in chron})
        focus_scores = [float(row["focus_score"]) for row in chron]
        completed_flags = [1.0 if row["completed"] else 0.0 for row in chron]

        overall_focus = float(np.mean(focus_scores))
        overall_comp = float(np.mean(completed_flags)) * 100.0

        if len(chron) >= 4:
            split = max(1, len(chron) - 3)
            baseline_focus = float(np.mean(focus_scores[:split]))
            recent_focus = float(np.mean(focus_scores[split:]))
            recent_comp = float(np.mean(completed_flags[split:])) * 100.0
        else:
            baseline_focus = overall_focus
            recent_focus = overall_focus
            recent_comp = overall_comp

        focus_drop = baseline_focus - recent_focus
        latest_focus = focus_scores[-1]

        drop_detected = False
        drop_type = "None"
        drop_message = "أداؤك مستقر مقارنة بمعدلك الأسبوعي."

        if focus_drop >= 18.0 or recent_comp < 50.0:
            drop_detected = True
            drop_type = "Weekly Drop"
            drop_message = (
                f"تم رصد هبوط أسبوعي (Weekly Drop): انخفض متوسط تركيزك من {baseline_focus:.0f}% إلى "
                f"{recent_focus:.0f}% (إنجاز أخير {recent_comp:.0f}%). تم إعادة جدولة الأسبوع وإدراج استراحات تعافي."
            )
        elif (baseline_focus - latest_focus) >= 20.0 or (not chron[-1]["completed"] and latest_focus < 55):
            drop_detected = True
            drop_type = "Daily Drop"
            drop_message = (
                f"تم رصد هبوط يومي (Daily Drop) في آخر جلسة ({latest_focus:.0f}% مقابل معدل {baseline_focus:.0f}%). "
                "تم تعديل تكلفة البحث المعرفية لتجنب الإرهاق والتسويف."
            )

        slot_stats: Dict[str, Dict[str, Any]] = {}
        for slot in ["Morning", "Afternoon", "Evening", "Night"]:
            s_logs = [r for r in chron if r["time_of_day"] == slot]
            if s_logs:
                avg_f = float(np.mean([r["focus_score"] for r in s_logs]))
                comp_r = float(np.mean([1.0 if r["completed"] else 0.0 for r in s_logs])) * 100.0
                slot_stats[slot] = {
                    "count": len(s_logs),
                    "avg_focus": round(avg_f, 1),
                    "completion_pct": round(comp_r, 1),
                }

        if slot_stats:
            peak_slot = max(slot_stats.items(), key=lambda kv: kv[1]["avg_focus"] + kv[1]["completion_pct"])[0]
            procrastination_slot = min(
                slot_stats.items(), key=lambda kv: kv[1]["completion_pct"] + kv[1]["avg_focus"]
            )[0]
        else:
            peak_slot = "Morning"
            procrastination_slot = "Night"

        return {
            "has_week_data": len(chron) >= 5,
            "days_tracked": unique_days,
            "total_sessions": len(chron),
            "baseline_focus": round(baseline_focus, 1),
            "recent_focus": round(recent_focus, 1),
            "completion_rate_pct": round(overall_comp, 1),
            "drop_detected": drop_detected,
            "drop_type": drop_type,
            "drop_message": drop_message,
            "peak_slot": peak_slot,
            "procrastination_slot": procrastination_slot,
            "slot_stats": slot_stats,
        }

    @staticmethod
    def compute_consecutive_days(logs: List[Dict[str, Any]]) -> int:
        """Returns the longest streak of consecutive calendar days present in study_logs."""
        dates = set()
        for row in logs or []:
            raw = row.get("log_date")
            if not raw:
                continue
            try:
                dates.add(date.fromisoformat(str(raw)[:10]))
            except ValueError:
                continue
        if not dates:
            return 0
        sorted_dates = sorted(dates)
        best = 1
        cur = 1
        for i in range(1, len(sorted_dates)):
            if (sorted_dates[i] - sorted_dates[i - 1]).days == 1:
                cur += 1
                best = max(best, cur)
            else:
                cur = 1
        return best

    @staticmethod
    def compute_subject_pace_factors(feedback_rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        """
        Learns a damped per-subject Pace Factor (actual_hours / planned_hours) from
        the student's session feedback during the 1-week mental tracking period and beyond.
        Clamped to [0.6, 2.0] so a single outlier never destabilizes the schedule.
        """
        by_subj: Dict[str, List[Dict[str, Any]]] = {}
        for row in feedback_rows or []:
            key = row["subject_name"].strip().lower()
            by_subj.setdefault(key, []).append(row)

        factors: Dict[str, Dict[str, Any]] = {}
        for key, rows in by_subj.items():
            factor = 1.0
            planned_list = []
            actual_list = []
            followed_count = 0
            for r in rows:
                planned = max(0.25, float(r["planned_hours"]))
                actual = max(0.0, float(r["actual_hours"]))
                planned_list.append(planned)
                actual_list.append(actual)
                if r.get("followed"):
                    followed_count += 1
                ratio = actual / planned if actual > 0 else (1.0 if r.get("followed") else 1.25)
                ratio = max(0.6, min(2.0, ratio))
                factor = 0.6 * factor + 0.4 * ratio
                factor = max(0.6, min(2.0, factor))

            avg_planned = round(sum(planned_list) / len(planned_list), 2)
            avg_actual = round(sum(actual_list) / len(actual_list), 2)
            adherence = round((followed_count / len(rows)) * 100.0, 1)

            if factor >= 1.15:
                status = "يحتاج وقتاً أطول"
            elif factor <= 0.88:
                status = "أسرع من المتوقع"
            else:
                status = "متوازن مع الجدول"

            factors[key] = {
                "subject_name": rows[-1]["subject_name"],
                "pace_factor": round(factor, 2),
                "sessions_logged": len(rows),
                "followed_count": followed_count,
                "adherence_pct": adherence,
                "avg_planned_hours": avg_planned,
                "avg_actual_hours": avg_actual,
                "status": status,
            }
        return factors

    def build_weekly_schedule(
        self,
        subjects: List[Dict[str, Any]],
        lectures: List[Dict[str, Any]],
        behavior: Dict[str, Any],
        daily_hours: int,
        start_hour: int,
        energy_state: str,
        algorithm: str = "A* Search",
        exam_mode: bool = False,
        prob_fn: Optional[Callable[[str, str, str], float]] = None,
        feedback_rows: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """
        Builds a full Weekly Schedule (السبت -> الجمعة) by solving each day's
        State-Space scheduling problem with the chosen AI Search Algorithm
        (A* Search, Greedy Best-First, BFS, or DFS).
        """
        pace_factors = self.compute_subject_pace_factors(feedback_rows or [])
        lectures_by_subject: Dict[str, List[Dict[str, Any]]] = {}
        for lec in lectures:
            key = lec["subject_name"].strip().lower()
            lectures_by_subject.setdefault(key, []).append(lec)

        items: List[Dict[str, Any]] = []
        seen_lec_keys = set()
        for subj in subjects:
            s_key = subj["name"].strip().lower()
            s_lecs = lectures_by_subject.get(s_key, [])
            seen_lec_keys.add(s_key)
            extra_mins = sum(int(l["adjusted_minutes"]) for l in s_lecs)
            base_mins = int(round(float(subj["hours"]) * 60))
            total_mins = max(base_mins, extra_mins) if extra_mins > 0 else base_mins
            max_diff = max(
                [int(subj["user_difficulty"])]
                + [max(l["natural_difficulty"], l["user_difficulty"]) for l in s_lecs]
            )
            pf_info = pace_factors.get(s_key)
            if pf_info:
                factor = pf_info["pace_factor"]
                total_mins = max(30, int(round(total_mins * factor)))
                if factor >= 1.35:
                    max_diff = min(5, max_diff + 1)
            if exam_mode and max_diff >= 4:
                total_mins = int(round(total_mins * 1.25))

            items.append(
                {
                    "subject_name": subj["name"],
                    "diff": max_diff,
                    "remaining_blocks": max(1, int(math.ceil(total_mins / 60.0))),
                    "color": subj.get("color", "#0f5c4d"),
                    "lectures": [
                        {
                            "id": l.get("id"),
                            "filename": l["filename"],
                            "natural_difficulty": l["natural_difficulty"],
                            "user_difficulty": l["user_difficulty"],
                            "adjusted_hours": round(l["adjusted_minutes"] / 60.0, 1),
                            "level_assessment": l["level_assessment"],
                        }
                        for l in s_lecs
                    ],
                }
            )

        for s_key, s_lecs in lectures_by_subject.items():
            if s_key not in seen_lec_keys:
                total_mins = sum(int(l["adjusted_minutes"]) for l in s_lecs)
                max_diff = max(max(l["natural_difficulty"], l["user_difficulty"]) for l in s_lecs)
                items.append(
                    {
                        "subject_name": s_lecs[0]["subject_name"],
                        "diff": max_diff,
                        "remaining_blocks": max(1, int(math.ceil(total_mins / 60.0))),
                        "color": "#0284c7",
                        "lectures": [
                            {
                                "id": l.get("id"),
                                "filename": l["filename"],
                                "natural_difficulty": l["natural_difficulty"],
                                "user_difficulty": l["user_difficulty"],
                                "adjusted_hours": round(l["adjusted_minutes"] / 60.0, 1),
                                "level_assessment": l["level_assessment"],
                            }
                            for l in s_lecs
                        ],
                    }
                )

        total_required_hours = float(sum(i["remaining_blocks"] for i in items))
        days_map: Dict[str, Dict[str, Any]] = {}

        total_nodes_expanded = 0
        total_cost_g = 0.0
        total_runtime_ms = 0.0
        selected_algo_label = algorithm
        comparison_results: List[Dict[str, Any]] = []
        sample_trace: List[str] = []

        for day_idx, day_name in enumerate(WEEK_DAYS):
            max_day_hours = max(1, daily_hours // 2) if day_name == "الجمعة" else max(1, daily_hours)
            max_day_hours = min(max_day_hours, max(1, 23 - start_hour))

            # Prepare candidate pool for this day (rotate so subjects stay balanced across the week)
            available_items = [it for it in items if it["remaining_blocks"] > 0]
            if not available_items:
                days_map[day_name] = {
                    "day_name": day_name,
                    "sessions": [],
                    "planned_hours": 0.0,
                    "search_cost": 0.0,
                    "nodes_expanded": 0,
                }
                continue

            rotated = (
                available_items[day_idx % len(available_items):]
                + available_items[:day_idx % len(available_items)]
            )

            # Cap candidate blocks per day so State-Space Search stays fast (< 20 ms/day)
            day_candidates = []
            for it in rotated[:5]:
                day_candidates.append(
                    {
                        "subject_name": it["subject_name"],
                        "diff": it["diff"],
                        "blocks": min(it["remaining_blocks"], 2),
                        "color": it["color"],
                        "lectures": it["lectures"],
                    }
                )

            problem = ai_engine.build_day_problem(
                day_items=day_candidates,
                start_hour=start_hour,
                max_hours=max_day_hours,
                energy_state=energy_state,
                peak_slot=behavior.get("peak_slot", "Morning"),
                procrastination_slot=behavior.get("procrastination_slot", "Night"),
                drop_detected=bool(behavior.get("drop_detected", False)),
                exam_mode=exam_mode,
                prob_fn=prob_fn,
            )

            search_res = ai_engine.run_search_algorithm(algorithm, problem)
            selected_algo_label = search_res["algorithm"]
            total_nodes_expanded += search_res["nodes_expanded"]
            total_cost_g += search_res["total_cost_g"]
            total_runtime_ms += search_res["runtime_ms"]

            if day_idx == 0:
                comparison_results = ai_engine.compare_all_algorithms(problem)
                sample_trace = search_res["path_trace"]

            # Deduct scheduled study blocks from global weekly remaining counts
            for sess in search_res["sessions"]:
                if not sess.get("is_break"):
                    for it in items:
                        if it["subject_name"] == sess["subject_name"] and it["remaining_blocks"] > 0:
                            it["remaining_blocks"] -= 1
                            break

            study_hours = sum(float(s["hours"]) for s in search_res["sessions"] if not s.get("is_break"))
            days_map[day_name] = {
                "day_name": day_name,
                "sessions": search_res["sessions"],
                "planned_hours": round(study_hours, 1),
                "total_with_breaks": round(sum(float(s["hours"]) for s in search_res["sessions"]), 1),
                "search_cost": search_res["total_cost_g"],
                "nodes_expanded": search_res["nodes_expanded"],
            }

        total_planned_hours = round(sum(d["planned_hours"] for d in days_map.values()), 1)
        unscheduled = [
            {"name": i["subject_name"], "remaining_hours": float(i["remaining_blocks"]), "color": i["color"]}
            for i in items
            if i["remaining_blocks"] > 0
        ]

        return {
            "days": days_map,
            "week_days": WEEK_DAYS,
            "total_planned_hours": total_planned_hours,
            "total_required_hours": total_required_hours,
            "unscheduled": unscheduled,
            "exam_mode": exam_mode,
            "pace_factors": list(pace_factors.values()),
            "search_summary": {
                "algorithm_used": selected_algo_label,
                "total_cognitive_cost": round(total_cost_g, 2),
                "total_nodes_expanded": total_nodes_expanded,
                "total_runtime_ms": round(total_runtime_ms, 2),
                "sample_trace": sample_trace,
                "comparison_day": WEEK_DAYS[0],
                "comparison": comparison_results,
            },
        }
