"""
app.py
FastAPI Backend for the Cognitive-Load Study Scheduler.

Connects:
- Student Auth & 3 Demo Accounts (Supabase Cloud PostgreSQL or local SQLite fallback)
- Agent 1: GeminiLectureAgent (Lecture upload & natural vs. student difficulty analysis)
- Agent 2: BehavioralTrackerAgent (7-day habit learning, Drop detection & AI-Search Weekly Schedule)
- Course AI Algorithms: BFS, DFS, Greedy Best-First, A* Search (Admissible Heuristic), Minimax
- Stochastic Model: Conditional Completion Probability (Beta-Binomial) & MDP Value Iteration
"""

import os
from datetime import date
from typing import Optional

import uvicorn
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import agents
import ai_engine
import database
import stochastic_model


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")

app = FastAPI(
    title="Cognitive-Load Study Scheduler",
    description="AI Study Scheduler driven by BFS, DFS, Greedy Best-First, A* Search, Minimax, and MDP",
    version="3.0.0",
)

allowed_origins = os.environ.get("ALLOWED_ORIGINS", "*").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in allowed_origins if o.strip()],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

database.init_db()
completion_model = stochastic_model.ConditionalCompletionModel()
mdp_solver = stochastic_model.CognitiveMDP()
lecture_agent = agents.GeminiLectureAgent()
behavior_agent = agents.BehavioralTrackerAgent()


# =====================================================================
# PYDANTIC SCHEMAS
# =====================================================================

class RegisterRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=40)
    email: str = Field(..., min_length=5, max_length=120)
    full_name: str = Field(..., min_length=2, max_length=80)
    password: str = Field(..., min_length=6, max_length=128)


class LoginRequest(BaseModel):
    identifier: str = Field(..., min_length=3)
    password: str = Field(..., min_length=1)


class DemoLoginRequest(BaseModel):
    username: str = Field(..., pattern="^(omar_peak|salma_drop|youssef_procrastinator)$")


class SubjectRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)
    natural_difficulty: int = Field(default=3, ge=1, le=5)
    user_difficulty: int = Field(..., ge=1, le=5)
    hours: float = Field(..., gt=0, le=50)
    color: str = Field(default="#0f5c4d")


class StudyLogRequest(BaseModel):
    log_date: Optional[str] = None
    time_of_day: str = Field(..., pattern="^(Morning|Afternoon|Evening|Night)$")
    energy_level: str = Field(..., pattern="^(High|Medium|Low)$")
    task_difficulty: str = Field(..., pattern="^(Hard|Medium|Easy)$")
    task_name: str = Field(..., min_length=2, max_length=120)
    completed: bool
    focus_score: int = Field(..., ge=0, le=100)


class AdaptiveScheduleRequest(BaseModel):
    energy_state: str = Field(..., pattern="^(High Focus|Tired / Low Energy)$")
    avail_hours: int = Field(default=6, ge=1, le=12)
    start_hour: int = Field(default=9, ge=5, le=22)
    algorithm: str = Field(
        default="A* Search",
        pattern="^(A\\* Search|Greedy Best-First|BFS|DFS)$",
    )
    exam_mode: bool = False


class SessionFeedbackRequest(BaseModel):
    subject_name: str = Field(..., min_length=1, max_length=80)
    day_name: str = Field(..., min_length=2, max_length=20)
    time_range: str = Field(..., min_length=3, max_length=30)
    planned_hours: float = Field(..., gt=0, le=12)
    actual_hours: float = Field(..., ge=0, le=16)
    followed: bool
    log_date: Optional[str] = None


class CompareRequest(BaseModel):
    energy_state: str = Field(default="High Focus", pattern="^(High Focus|Tired / Low Energy)$")
    avail_hours: int = Field(default=6, ge=1, le=12)
    start_hour: int = Field(default=9, ge=5, le=22)
    exam_mode: bool = False


# =====================================================================
# AUTH HELPER
# =====================================================================

def _require_user(authorization: Optional[str]) -> dict:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing or invalid Authorization header.")
    token = authorization.split(" ", 1)[1].strip()
    user = database.get_user_by_token(token)
    if not user:
        raise HTTPException(status_code=401, detail="Session expired or invalid token.")
    return user


def _get_onboarding_status(user: dict) -> dict:
    logs = database.get_study_logs(user["id"])
    streak = behavior_agent.compute_consecutive_days(logs)
    req_flag = bool(user.get("onboarding_required", False))
    if req_flag and streak >= 7:
        database.unlock_user_onboarding(user["id"])
        user["onboarding_required"] = False
        req_flag = False
    return {
        "onboarding_required": req_flag,
        "locked": req_flag and streak < 7,
        "unlocked": not (req_flag and streak < 7),
        "consecutive_days": min(7, streak),
        "target_days": 7,
    }


# =====================================================================
# STATIC & HEALTH
# =====================================================================

if os.path.isdir(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def serve_home():
    index_path = os.path.join(STATIC_DIR, "index.html")
    if not os.path.exists(index_path):
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(index_path)


@app.get("/api/health")
def health_check():
    return {
        "status": "ok",
        "service": "cognitive-load-scheduler-v3",
        "database_backend": database.get_db_backend(),
        "is_cloud_db": database.is_cloud_db(),
    }


# =====================================================================
# AUTHENTICATION & DEMO ACCOUNTS
# =====================================================================

@app.post("/api/auth/register")
def register(req: RegisterRequest):
    try:
        database.create_user(req.username, req.email, req.full_name, req.password, onboarding_required=True)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    auth = database.authenticate_user(req.username, req.password)
    if auth:
        auth["onboarding"] = _get_onboarding_status(auth["user"])
    return auth


@app.post("/api/auth/login")
def login(req: LoginRequest):
    auth = database.authenticate_user(req.identifier, req.password)
    if not auth:
        raise HTTPException(status_code=401, detail="Invalid username/email or password.")
    auth["onboarding"] = _get_onboarding_status(auth["user"])
    return auth


ALLOW_DEMO_LOGIN = os.environ.get("ALLOW_DEMO_LOGIN", "1") != "0"


@app.post("/api/auth/demo-login")
def demo_login(req: DemoLoginRequest):
    if not ALLOW_DEMO_LOGIN:
        raise HTTPException(status_code=403, detail="Demo login disabled.")
    database.seed_demo_accounts()
    auth = database.authenticate_user(req.username, "123456")
    if not auth:
        raise HTTPException(status_code=500, detail="Demo account unavailable.")
    auth["onboarding"] = _get_onboarding_status(auth["user"])
    return auth


@app.get("/api/auth/me")
def get_me(authorization: Optional[str] = Header(default=None)):
    user = _require_user(authorization)
    return {"user": user, "onboarding": _get_onboarding_status(user)}


@app.post("/api/auth/logout")
def logout(authorization: Optional[str] = Header(default=None)):
    if authorization and authorization.startswith("Bearer "):
        database.delete_session(authorization.split(" ", 1)[1].strip())
    return {"status": "logged_out"}


# =====================================================================
# SUBJECTS & LECTURE UPLOAD (AGENT 1: GEMINI BRAIN)
# =====================================================================

@app.get("/api/subjects")
def list_subjects(authorization: Optional[str] = Header(default=None)):
    user = _require_user(authorization)
    return {"subjects": database.get_subjects(user["id"])}


@app.post("/api/subjects")
def create_subject(req: SubjectRequest, authorization: Optional[str] = Header(default=None)):
    user = _require_user(authorization)
    subj = database.add_subject(
        user["id"], req.name, req.natural_difficulty, req.user_difficulty, req.hours, req.color
    )
    return {"subject": subj}


@app.delete("/api/subjects/{subject_id}")
def remove_subject(subject_id: int, authorization: Optional[str] = Header(default=None)):
    user = _require_user(authorization)
    database.delete_subject(user["id"], subject_id)
    return {"status": "deleted"}


@app.get("/api/lectures")
def list_lectures(authorization: Optional[str] = Header(default=None)):
    user = _require_user(authorization)
    return {"lectures": database.get_lectures(user["id"])}


@app.delete("/api/lectures/{lecture_id}")
def remove_lecture(lecture_id: int, authorization: Optional[str] = Header(default=None)):
    user = _require_user(authorization)
    database.delete_lecture(user["id"], lecture_id)
    return {"status": "deleted"}


@app.post("/api/lectures/upload")
def upload_lecture(
    file: UploadFile = File(...),
    subject_name: str = Form(...),
    user_difficulty: int = Form(...),
    api_key: str = Form(default=""),
    authorization: Optional[str] = Header(default=None),
):
    user = _require_user(authorization)
    if user_difficulty < 1 or user_difficulty > 5:
        raise HTTPException(status_code=400, detail="user_difficulty must be between 1 and 5.")

    content = file.file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        analysis = lecture_agent.analyze_lecture(
            content, file.filename or "lecture.pdf", user_difficulty, api_key=api_key
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    saved = database.save_lecture(user["id"], subject_name, analysis)
    return {"lecture": saved}


# =====================================================================
# LOGS, BEHAVIORAL TRACKER & STOCHASTIC ANALYTICS
# =====================================================================

@app.get("/api/logs")
def list_logs(authorization: Optional[str] = Header(default=None)):
    user = _require_user(authorization)
    return {"logs": database.get_study_logs(user["id"])}


@app.post("/api/logs")
def create_log(req: StudyLogRequest, authorization: Optional[str] = Header(default=None)):
    user = _require_user(authorization)
    if req.log_date:
        try:
            date.fromisoformat(req.log_date)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Invalid log_date format. Use YYYY-MM-DD.") from exc
        log_date = req.log_date
    else:
        log_date = date.today().isoformat()
    created = database.add_study_log(
        user_id=user["id"],
        log_date=log_date,
        time_of_day=req.time_of_day,
        energy_level=req.energy_level,
        task_difficulty=req.task_difficulty,
        task_name=req.task_name,
        completed=req.completed,
        focus_score=req.focus_score,
    )
    return {"log": created, "onboarding": _get_onboarding_status(user)}


@app.get("/api/analytics")
def get_analytics(
    time_of_day: str = "Morning",
    authorization: Optional[str] = Header(default=None),
):
    user = _require_user(authorization)
    status = _get_onboarding_status(user)
    if status["locked"]:
        raise HTTPException(status_code=403, detail=f"أكمل أسبوع التتبع الذهني ({status['consecutive_days']}/7 أيام متتالية) لفتح تحليلات الـ AI.")
    logs = database.get_study_logs(user["id"])

    curve = completion_model.build_energy_curve(logs)
    p_high = completion_model.predict(logs, time_of_day, "Hard", "High")
    p_low = completion_model.predict(logs, time_of_day, "Hard", "Low")
    mdp_result = mdp_solver.solve(p_high, p_low)
    behavior = behavior_agent.analyze_week(logs)

    prob_matrix = []
    for diff in stochastic_model.DIFFICULTIES:
        row = {"difficulty": diff}
        for en in stochastic_model.ENERGY_LEVELS:
            row[en] = round(completion_model.predict(logs, time_of_day, diff, en) * 100.0, 1)
        prob_matrix.append(row)

    return {
        "total_logs": len(logs),
        "time_of_day": time_of_day,
        "energy_curve": curve,
        "conditional_probability_matrix": prob_matrix,
        "mdp": mdp_result,
        "behavior": behavior,
    }


# =====================================================================
# SCHEDULING: WEEKLY AI-SEARCH SCHEDULE & COMPARISON
# =====================================================================

@app.post("/api/agents/weekly-schedule")
def generate_weekly_schedule(
    req: AdaptiveScheduleRequest,
    authorization: Optional[str] = Header(default=None),
):
    user = _require_user(authorization)
    onboarding = _get_onboarding_status(user)
    if onboarding["locked"] and req.exam_mode:
        raise HTTPException(status_code=403, detail=f"أكمل أسبوع التتبع الذهني ({onboarding['consecutive_days']}/7 أيام متتالية) لفتح وضع الامتحانات.")
    logs = database.get_study_logs(user["id"])
    subjects = database.get_subjects(user["id"])
    lectures = database.get_lectures(user["id"])
    feedback_rows = database.get_session_feedback(user["id"])

    behavior = behavior_agent.analyze_week(logs)

    def prob_fn(tod: str, diff_bucket: str, energy_label: str) -> float:
        en_key = "Medium" if energy_label == "Normal" else energy_label
        return completion_model.predict(logs, tod, diff_bucket, en_key)

    weekly = behavior_agent.build_weekly_schedule(
        subjects=subjects,
        lectures=lectures,
        behavior=behavior,
        daily_hours=req.avail_hours,
        start_hour=req.start_hour,
        energy_state=req.energy_state,
        algorithm=req.algorithm,
        exam_mode=req.exam_mode,
        prob_fn=prob_fn,
        feedback_rows=feedback_rows,
    )

    slot = "Morning" if req.start_hour < 12 else "Afternoon" if req.start_hour < 17 else "Evening"
    p_high = completion_model.predict(logs, slot, "Hard", "High")
    p_low = completion_model.predict(logs, slot, "Hard", "Low")
    mdp_result = mdp_solver.solve(p_high, p_low)
    minimax_res = ai_engine.evaluate_minimax_strategy(
        req.energy_state,
        p_high,
        p_low,
        drop_detected=bool(behavior.get("drop_detected", False)),
    )
    curve = completion_model.build_energy_curve(logs)

    database.save_schedule_record(
        user_id=user["id"],
        algorithm=f"{weekly['search_summary']['algorithm_used']} + Minimax + MDP",
        energy_state=req.energy_state,
        schedule_payload={"weekly": weekly, "behavior": behavior},
        minimax_score=minimax_res["best_guaranteed_score"],
        burnout_risk=mdp_result["overall_burnout_risk_pct"],
    )

    return {
        "behavior": behavior,
        "weekly": weekly,
        "minimax": minimax_res,
        "mdp": mdp_result,
        "energy_curve": curve,
        "pace_factors": weekly.get("pace_factors", []),
        "onboarding": onboarding,
        "tracking_progress": {
            "days_tracked": onboarding["consecutive_days"],
            "target_days": 7,
            "completed_week": onboarding["consecutive_days"] >= 7,
            "feedback_count": len(feedback_rows),
        },
    }


@app.post("/api/search/compare")
def compare_search_algorithms(
    req: CompareRequest,
    authorization: Optional[str] = Header(default=None),
):
    user = _require_user(authorization)
    status = _get_onboarding_status(user)
    if status["locked"]:
        raise HTTPException(status_code=403, detail=f"أكمل أسبوع التتبع الذهني ({status['consecutive_days']}/7 أيام متتالية) لفتح هذه الميزة.")
    logs = database.get_study_logs(user["id"])
    subjects = database.get_subjects(user["id"])
    behavior = behavior_agent.analyze_week(logs)

    items = [
        {
            "subject_name": s["name"],
            "diff": max(int(s["natural_difficulty"]), int(s["user_difficulty"])),
            "blocks": min(2, max(1, int(round(float(s["hours"]) / 2.0)))),
            "color": s.get("color", "#0f5c4d"),
            "lectures": [],
        }
        for s in subjects[:5]
    ]
    if not items:
        return {"comparison": [], "message": "Add subjects first to compare algorithms."}

    def prob_fn(tod: str, diff_bucket: str, energy_label: str) -> float:
        en_key = "Medium" if energy_label == "Normal" else energy_label
        return completion_model.predict(logs, tod, diff_bucket, en_key)

    problem = ai_engine.build_day_problem(
        day_items=items,
        start_hour=req.start_hour,
        max_hours=min(req.avail_hours, max(1, 23 - req.start_hour)),
        energy_state=req.energy_state,
        peak_slot=behavior.get("peak_slot", "Morning"),
        procrastination_slot=behavior.get("procrastination_slot", "Night"),
        drop_detected=bool(behavior.get("drop_detected", False)),
        exam_mode=req.exam_mode,
        prob_fn=prob_fn,
    )
    return {"comparison": ai_engine.compare_all_algorithms(problem), "behavior": behavior}


@app.get("/api/schedule/history")
def schedule_history(authorization: Optional[str] = Header(default=None)):
    user = _require_user(authorization)
    return {"history": database.get_saved_schedules(user["id"])}




# =====================================================================
# SESSION FEEDBACK (1-WEEK MENTAL TRACKING & ACTUAL HOURS)
# =====================================================================

def _time_range_to_slot(time_range: str) -> str:
    try:
        start_h = int(time_range.split(":")[0].strip())
    except Exception:
        return "Morning"
    if 5 <= start_h < 12:
        return "Morning"
    if 12 <= start_h < 17:
        return "Afternoon"
    if 17 <= start_h < 21:
        return "Evening"
    return "Night"


@app.get("/api/feedback/summary")
def get_feedback_summary(authorization: Optional[str] = Header(default=None)):
    user = _require_user(authorization)
    rows = database.get_session_feedback(user["id"])
    logs = database.get_study_logs(user["id"])
    behavior = behavior_agent.analyze_week(logs)
    pace_factors = list(behavior_agent.compute_subject_pace_factors(rows).values())
    return {
        "feedback_count": len(rows),
        "pace_factors": pace_factors,
        "tracking_progress": {
            "days_tracked": min(7, behavior.get("days_tracked", 0)),
            "target_days": 7,
            "completed_week": behavior.get("days_tracked", 0) >= 7,
        },
    }


@app.post("/api/feedback")
def submit_session_feedback(
    req: SessionFeedbackRequest,
    authorization: Optional[str] = Header(default=None),
):
    user = _require_user(authorization)
    saved = database.add_session_feedback(
        user_id=user["id"],
        subject_name=req.subject_name,
        day_name=req.day_name,
        time_range=req.time_range,
        planned_hours=req.planned_hours,
        actual_hours=req.actual_hours,
        followed=req.followed,
    )

    # Also record in study_logs so peak_slot, procrastination_slot, Drop & MDP learn immediately
    slot = _time_range_to_slot(req.time_range)
    ratio = (req.actual_hours / req.planned_hours) if req.planned_hours > 0 else 1.0
    if req.followed and ratio <= 1.15:
        energy, focus = "High", 88
    elif req.followed:
        energy, focus = "Medium", 70
    else:
        energy, focus = "Low", 42

    subjects = database.get_subjects(user["id"])
    subj_diff = 3
    for s in subjects:
        if s["name"].strip().lower() == req.subject_name.strip().lower():
            subj_diff = max(int(s["natural_difficulty"]), int(s["user_difficulty"]))
            break
    diff_bucket = "Hard" if subj_diff >= 4 else "Medium" if subj_diff == 3 else "Easy"

    database.add_study_log(
        user_id=user["id"],
        log_date=req.log_date if req.log_date else date.today().isoformat(),
        time_of_day=slot,
        energy_level=energy,
        task_difficulty=diff_bucket,
        task_name=req.subject_name,
        completed=req.followed,
        focus_score=focus,
    )

    all_fb = database.get_session_feedback(user["id"])
    pace_factors = list(behavior_agent.compute_subject_pace_factors(all_fb).values())
    return {
        "feedback": saved,
        "pace_factors": pace_factors,
        "onboarding": _get_onboarding_status(user),
    }


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=False)
