"""Career Brain — full enterprise pipeline.
All context pre-loaded by Context Manager into BrainState.
"""
import re
import json
import time
import logging
from recruitment_ai.brains.base import Brain, BrainState, BrainResult
from recruitment_ai.config.settings import settings
from recruitment_ai.llm import llm_service
from recruitment_ai.validators.json_validator import validate_json_strict
from recruitment_ai.prompts import get_prompt, get_system_prompt
from recruitment_ai.brains.candidate.career_switch_intent import (
    ensure_clarification_response,
    extract_user_question,
    resolve_career_switch_state,
)

logger = logging.getLogger(__name__)

CAREER_SYSTEM = get_system_prompt("career")
CAREER_CHAT_SYSTEM_TPL = get_prompt("career_chat_system", user_context="{user_context}")
INTERVIEW_SYSTEM = get_system_prompt("interview")
SKILL_ASSESSMENT_SYSTEM = get_system_prompt("skill_assessment")
RESUME_BUILDER_SYSTEM_TMPL = """You are the ZyncJobs Resume Builder AI.
If the input contains specific technologies/skills/tools, use ONLY those. Do NOT invent or assume any.
If the input only mentions a role title with no specifics, suggest commonly used technologies for that role.
Return ONLY valid JSON as specified. No extra text, no markdown, no explanation."""


class CareerBrain(Brain):
    def __init__(self):
        super().__init__()

    async def run(self, state: BrainState) -> BrainResult:
        start = time.perf_counter()
        intent = state.intent or "CAREER_ADVICE"
        query = state.request.query or state.query or ""
        ctx = state.context_data

        if intent == "ASSESSMENT_MENTOR":
            return await self._assessment_mentor(state, query, start)
        elif intent == "SKILL_ASSESSMENT":
            return await self._skill_assessment(state, ctx, start)
        elif intent == "INTERVIEW_PREP":
            return await self._interview_chat(state, query, start)
        elif intent == "RESUME_BUILDER":
            return await self._resume_builder(state, ctx, start)
        elif intent == "CAREER_ADVICE":
            return await self._chat_advice(state, query, start)
        else:
            return await self._chat_advice(state, query, start)

    def _build_user_context(self, state: BrainState, include_target_role: bool = True) -> str:
        parts = []
        resume = state.context_data.resume
        prefs = state.context_data.user_preferences

        # Name
        name = prefs.get("user_name") or state.user.name
        if name:
            parts.append(f"Name: {name}")

        # Current role — from prefs (sent by frontend buildUserContext)
        current_role = prefs.get("current_role") or prefs.get("jobTitle")
        if current_role:
            parts.append(f"Current Role: {current_role}")

        # Target role
        if include_target_role:
            target_role = prefs.get("confirmed_target_role") or prefs.get("target_role") or prefs.get("careerGoal")
            if target_role:
                parts.append(f"Target Role: {target_role}")

        # Skills — merge resume.skills + prefs skills
        skills = resume.skills or []
        pref_skills = prefs.get("skills", [])
        if isinstance(pref_skills, list):
            skills = list(dict.fromkeys(skills + pref_skills))  # deduplicate
        if skills:
            parts.append(f"Skills: {', '.join(skills[:15])}")

        # Experience
        exp = prefs.get("experience_years")
        if exp:
            parts.append(f"Experience: {exp} years")

        # ATS score
        ats = prefs.get("ats_score")
        if ats:
            parts.append(f"ATS Score: {ats}%")

        # Missing skills
        missing = prefs.get("missing_skills", [])
        if missing:
            parts.append(f"Missing Skills: {', '.join(missing[:5])}")

        # Location
        location = prefs.get("location")
        if location:
            parts.append(f"Location: {location}")

        return "\n".join(parts) if parts else "No profile data available."

    async def _chat_advice(self, state: BrainState, query: str, start: float) -> BrainResult:
        clean_query = extract_user_question(query)
        prefs = state.context_data.user_preferences
        history = prefs.get("history", [])
        history_text = ""
        for turn in history[-6:]:
            history_text += f"{turn.get('role', 'user')}: {turn.get('content', '')}\n"

        resolution = resolve_career_switch_state(clean_query, history=history, prefs=prefs)
        system_override = prefs.get("systemPrompt")
        resume_text = prefs.get("resume_text", "")
        include_profile_target = resolution.status == "not_applicable"
        user_context = self._build_user_context(state, include_target_role=include_profile_target)

        # Build system — always inject resume_text into system so LLM treats it as ground truth
        if system_override:
            system = system_override
            if user_context and user_context != "No profile data available.":
                system += f"\n\nCandidate Profile:\n{user_context}"
        else:
            system = get_prompt("career_chat_system", user_context=user_context)

        # Resume text always goes into system prompt — small models ignore it in user prompt
        if resume_text:
            system += f"\n\nUPLOADED RESUME (use ONLY these skills and details in your response):\n{resume_text}"

        # Enforce explicit target-role intent handling for Career Switch
        is_clarification = resolution.status in ("needs_clarification", "ambiguous")
        if is_clarification:
            ambiguous_note = (
                f"The user mentioned multiple possible directions ({', '.join(resolution.ambiguous_options)}). Ask them to choose one."
                if resolution.ambiguous_options
                else "The user has NOT specified a target career or role."
            )
            system = (
                "You are ZyncJobs AI Career Mentor.\n"
                f"{ambiguous_note}\n"
                "STRICT CLARIFICATION RULES:\n"
                "1. Do NOT assume, invent, or select a target role as the user's intended career.\n"
                "2. Do NOT generate a career switch plan, roadmap, phases, or timelines yet.\n"
                "3. Ask a clear clarification question asking which specific target role they want to switch to.\n"
                "4. You may briefly list 2-3 relevant career options based on their profile skills ONLY as choices for them to pick from.\n"
                f"\nCandidate Profile:\n{user_context}"
            )
            if resume_text:
                system += f"\n\nUPLOADED RESUME:\n{resume_text}"
        elif resolution.status == "confirmed" and resolution.target_role:
            system += (
                f"\n\nConfirmed Target Role: {resolution.target_role}\n"
                f"STRICT TARGET ROLE RULE: The user's confirmed target role is \"{resolution.target_role}\". "
                "Base your entire response and career switch plan on this exact target role. "
                "Do NOT substitute or switch to a different target role."
            )

        # User prompt: just history + question
        parts = []
        if history_text:
            parts.append(f"Previous conversation:\n{history_text}")
        parts.append(clean_query)
        prompt = "\n\n".join(parts)
        try:
            gen_result = await llm_service.generate_with_metadata(
                brain_name="career_advice",
                prompt=prompt,
                system=system,
                temperature=0.0 if is_clarification else 0.4,
                max_tokens=500 if is_clarification else settings.CAREER_ADVICE_MAX_TOKENS,
            )
            reply = re.sub(r"<think>.*?</think>", "", gen_result.text, flags=re.DOTALL).strip()

            if is_clarification:
                skills_list = list(dict.fromkeys(
                    (state.context_data.resume.skills or [])
                    + (prefs.get("skills", []) if isinstance(prefs.get("skills"), list) else [])
                ))
                reply = ensure_clarification_response(
                    reply,
                    status=resolution.status,
                    current_role=str(prefs.get("current_role") or prefs.get("jobTitle") or ""),
                    skills=skills_list,
                    ambiguous_options=resolution.ambiguous_options,
                )

            if not reply:
                return BrainResult(
                    success=False,
                    error="Empty response from AI provider",
                    response={
                        "reply": "I'm having trouble right now. Please try again in a moment.",
                        "intent": "CAREER_ADVICE",
                        "target_role": resolution.target_role,
                        "target_role_status": resolution.status,
                        "needs_clarification": is_clarification,
                        "incomplete": True,
                    },
                    metadata={
                        "finish_reason": gen_result.finish_reason,
                        "truncated": True,
                        "incomplete": True,
                        "target_role": resolution.target_role,
                        "target_role_status": resolution.status,
                        "needs_clarification": is_clarification,
                    },
                )
            return BrainResult(
                response={
                    "reply": reply,
                    "intent": "CAREER_ADVICE",
                    "target_role": resolution.target_role,
                    "target_role_status": resolution.status,
                    "needs_clarification": is_clarification,
                    "finish_reason": gen_result.finish_reason,
                    "truncated": gen_result.truncated,
                },
                metadata={
                    "finish_reason": gen_result.finish_reason,
                    "truncated": gen_result.truncated,
                    "provider": gen_result.provider,
                    "model": gen_result.model,
                    "target_role": resolution.target_role,
                    "target_role_status": resolution.status,
                    "needs_clarification": is_clarification,
                },
                execution_time=time.perf_counter() - start,
            )
        except Exception as e:
            logger.error("CareerBrain._chat_advice failed | error=%s", e, exc_info=True)
            if is_clarification:
                skills_list = list(dict.fromkeys(
                    (state.context_data.resume.skills or [])
                    + (prefs.get("skills", []) if isinstance(prefs.get("skills"), list) else [])
                ))
                clarification = ensure_clarification_response(
                    "",
                    status=resolution.status,
                    current_role=str(prefs.get("current_role") or prefs.get("jobTitle") or ""),
                    skills=skills_list,
                    ambiguous_options=resolution.ambiguous_options,
                )
                return BrainResult(
                    response={
                        "reply": clarification,
                        "intent": "CAREER_ADVICE",
                        "target_role": None,
                        "target_role_status": resolution.status,
                        "needs_clarification": True,
                    },
                    metadata={
                        "target_role": None,
                        "target_role_status": resolution.status,
                        "needs_clarification": True,
                    },
                    execution_time=time.perf_counter() - start,
                )
            return BrainResult(
                success=False,
                error=str(e),
                response={
                    "reply": "I'm having trouble right now. Please try again in a moment.",
                    "intent": "CAREER_ADVICE",
                    "incomplete": True,
                },
                metadata={"fallback": True, "incomplete": True},
            )

    async def _interview_chat(self, state: BrainState, query: str, start: float) -> BrainResult:
        """Handles mock interview chat — uses systemPrompt override from frontend."""
        clean_query = re.sub(r'^interview:\s*', '', query, flags=re.IGNORECASE).strip()
        prefs = state.context_data.user_preferences
        history = prefs.get("history", [])
        system = prefs.get("systemPrompt", "You are a professional interviewer. Ask one question at a time and score answers.")

        history_text = ""
        for turn in history[-6:]:
            history_text += f"{turn.get('role', 'user')}: {turn.get('content', '')}\n"

        prompt = f"{history_text}\ncandidate: {clean_query}" if history_text else clean_query
        try:
            reply = await llm_service.generate(
                brain_name="interview_chat", prompt=prompt, system=system,
                temperature=0.3, max_tokens=500,
            )
            reply = re.sub(r"<think>.*?</think>", "", reply, flags=re.DOTALL).strip()
            return BrainResult(
                response={"reply": reply, "intent": "INTERVIEW_PREP"},
                execution_time=time.perf_counter() - start,
            )
        except Exception:
            return BrainResult(
                response={"reply": "I'm having trouble right now. Please try again.", "intent": "INTERVIEW_PREP"},
            )

    async def _assessment_mentor(self, state: BrainState, query: str, start: float) -> BrainResult:
        clean_query = re.sub(r'^mentor:\s*', '', query, flags=re.IGNORECASE).strip()
        prefs = state.context_data.user_preferences

        skill = prefs.get("skill", "")
        score = prefs.get("score", 0)
        questions = prefs.get("questions", [])  # list of {num, question, options, userAnswer, correctAnswer, isCorrect}

        # Find which question number user is asking about
        num_match = re.search(
            r'\b(?:q(?:uestion)?\s*#?\s*(\d+)|(\d+)(?:st|nd|rd|th)?\s*(?:question|q\b))',
            clean_query, re.IGNORECASE
        )
        target_q = None
        if num_match:
            qnum = int(num_match.group(1) or num_match.group(2))
            # num may be int or str depending on JSON serialisation
            target_q = next(
                (q for q in questions if str(q.get("num", "")) == str(qnum)),
                None
            )

        if target_q:
            system = get_system_prompt("assessment_mentor")
            prompt = (
                f"Assessment: {skill} | Score: {score}%\n\n"
                f"Question {target_q['num']}: {target_q['question']}\n"
                f"Options: {', '.join(target_q.get('options', []))}\n"
                f"Candidate answered: {target_q['userAnswer']} {'✓' if target_q.get('isCorrect') else '✗'}\n"
                f"Correct answer: {target_q['correctAnswer']}\n\n"
                f"User asks: {clean_query}\n\n"
                f"Explain:\n1. Why the candidate's answer is {'correct' if target_q.get('isCorrect') else 'incorrect'}.\n"
                f"2. Why '{target_q['correctAnswer']}' is the correct answer.\n"
                f"3. Give a short learning tip."
            )
        else:
            # General mentor question — list all wrong answers as context
            wrong = [q for q in questions if not q.get("isCorrect") and q.get("correctAnswer") != "Open ended"]
            wrong_summary = "\n".join(
                f"Q{q['num']}: {q['question']} | Your answer: {q['userAnswer']} | Correct: {q['correctAnswer']}"
                for q in wrong
            ) or "None"
            system = get_system_prompt("assessment_mentor")
            prompt = (
                f"Assessment: {skill} | Score: {score}%\n\n"
                f"Wrong answers:\n{wrong_summary}\n\n"
                f"User asks: {clean_query}"
            )

        try:
            reply = await llm_service.generate(
                brain_name="assessment_mentor", prompt=prompt, system=system,
                temperature=0.4, max_tokens=600,
            )
            reply = re.sub(r"<think>.*?</think>", "", reply, flags=re.DOTALL).strip()
            return BrainResult(
                response={"reply": reply, "intent": "ASSESSMENT_MENTOR"},
                execution_time=time.perf_counter() - start,
            )
        except Exception:
            return BrainResult(
                response={"reply": "I'm having trouble right now. Please try again.", "intent": "ASSESSMENT_MENTOR"},
            )

    async def _career_advice(self, state: BrainState, ctx, start: float) -> BrainResult:
        resume = ctx.resume
        prefs = ctx.user_preferences
        prompt = CAREER_ADVICE_PROMPT.format(
            current_role=prefs.get("current_role", "Software Engineer"),
            target_role=prefs.get("target_role", state.request.query or "Senior Software Engineer"),
            current_skills=", ".join(resume.skills or ["Python", "JavaScript"]),
            experience_years=prefs.get("experience_years", 3),
            location=prefs.get("location", "Remote"),
        )
        try:
            result = await llm_service.generate(
                brain_name="career_advice", prompt=prompt, system=CAREER_SYSTEM,
                temperature=0.3, max_tokens=2048,
            )
            parsed = validate_json_strict(result, "object") or {}
            if not isinstance(parsed, dict):
                parsed = {}
            return BrainResult(response=parsed, execution_time=time.perf_counter() - start)
        except Exception:
            return BrainResult(
                response=self._fallback_career_advice(prefs),
                metadata={"fallback": True},
            )

    async def _skill_assessment(self, state: BrainState, ctx, start: float) -> BrainResult:
        skill = ctx.user_preferences.get("skill", "Python")
        prompt = get_prompt("skill_assessment_prompt",
            skill=skill,
            level=ctx.user_preferences.get("level", "intermediate"),
            count=ctx.user_preferences.get("count", 10),
        )
        try:
            result = await llm_service.generate(
                brain_name="skill_assessment", prompt=prompt, system=SKILL_ASSESSMENT_SYSTEM,
                temperature=0.3, max_tokens=3000,
            )
            parsed = validate_json_strict(result, "object") or {}
            if not isinstance(parsed, dict):
                parsed = {}
            questions = parsed.get("questions", [])
            valid = [q for q in questions if (
                q.get("question") and isinstance(q.get("options"), list)
                and len(q["options"]) == 4
                and isinstance(q.get("correctAnswer"), (int, str))
                and 0 <= int(q["correctAnswer"]) <= 3
            )]
            for q in valid:
                q["correctAnswer"] = int(q["correctAnswer"])
            if len(valid) < 5:
                raise ValueError(f"Only {len(valid)} valid questions generated")
            return BrainResult(
                response={"questions": valid[:10]},
                execution_time=time.perf_counter() - start,
            )
        except Exception as e:
            return BrainResult(
                response={"questions": [], "error": str(e)},
                metadata={"fallback": True},
            )

    async def _interview_prep(self, state: BrainState, ctx, start: float) -> BrainResult:
        resume = ctx.resume
        prompt = INTERVIEW_PREP_PROMPT.format(
            role=ctx.user_preferences.get("role", "Software Engineer"),
            level=ctx.user_preferences.get("level", "mid"),
            skills=", ".join(resume.skills or ["Python", "JavaScript"]),
            interview_type=ctx.user_preferences.get("interview_type", "technical"),
        )
        try:
            result = await llm_service.generate(
                brain_name="interview_prep", prompt=prompt, system=INTERVIEW_SYSTEM,
                temperature=0.3, max_tokens=2048,
            )
            parsed = validate_json_strict(result, "object") or {}
            if not isinstance(parsed, dict):
                parsed = {}
            if not parsed:
                raise ValueError("Empty result")
            return BrainResult(response=parsed, execution_time=time.perf_counter() - start)
        except Exception:
            return BrainResult(
                response={"questions": [], "topics_to_review": [], "tips": []},
                metadata={"fallback": True},
            )

    async def _resume_builder(self, state: BrainState, ctx, start: float) -> BrainResult:
        query = state.request.query or state.query or ""
        if ctx.resume.parsed or ctx.resume.skills:
            prompt = RESUME_BUILDER_PROMPT.format(
                personal_info=json.dumps({"name": state.user.name}),
                experience=json.dumps(ctx.resume.experience),
                education=json.dumps(ctx.resume.education),
                skills=json.dumps(ctx.resume.skills),
                target_role=ctx.user_preferences.get("target_role", "Software Engineer"),
            )
        else:
            prompt = f"""Generate resume content based on this description:\n\n{query}\n\nIf the description has specific technologies/skills, use ONLY those. If it only mentions a role (e.g. 'Backend Developer, Fresher'), suggest commonly used technologies for that role.\n\nReturn JSON with:\n{{"summary": "...", "experience_bullets": [], "skills_formatted": {{}}, "ats_keywords": []}}"""
        try:
            result = await llm_service.generate(
                brain_name="resume_builder", prompt=prompt, system=RESUME_BUILDER_SYSTEM_TMPL,
                temperature=0.3, max_tokens=2048,
            )
            parsed = validate_json_strict(result, "object") or {}
            if not isinstance(parsed, dict):
                parsed = {}
            if not parsed:
                raise ValueError("Empty parse")
            return BrainResult(response=parsed, execution_time=time.perf_counter() - start)
        except Exception:
            return BrainResult(
                response={"summary": "", "experience_bullets": [], "skills_formatted": {}, "ats_keywords": []},
            )

    def _fallback_career_advice(self, prefs: dict) -> dict:
        return {
            "career_path": [{"step": 1, "title": "Learn " + prefs.get("target_role", "target role"), "skills_to_learn": [], "estimated_months": 12}],
            "skill_gaps": ["Identify missing skills from job descriptions"],
            "recommended_courses": [], "certifications": [], "timeline_months": 12,
            "advice": "Focus on building projects that demonstrate target role skills.",
        }


CAREER_ADVICE_PROMPT = """Provide career advice for a candidate.

Current Role: {current_role}
Target Role: {target_role}
Current Skills: {current_skills}
Experience Years: {experience_years}
Location: {location}

Return JSON with:
{{
  "career_path": [
    {{"step": 1, "title": "Junior Developer", "skills_to_learn": ["skill1"], "estimated_months": 6}}
  ],
  "skill_gaps": ["gap1", "gap2"],
  "recommended_courses": [{{"title": "Course", "platform": "Coursera", "url": ""}}],
  "certifications": ["cert1"],
  "timeline_months": 18,
  "advice": "Brief actionable advice"
}}"""

SKILL_ASSESSMENT_PROMPT = """Generate exactly {count} multiple choice questions about {skill} for a {level} level assessment.

Return ONLY this JSON structure:
{{
  "questions": [
    {{
      "question": "...",
      "options": ["A", "B", "C", "D"],
      "correctAnswer": 0
    }}
  ]
}}

Rules:
- EXACTLY {count} questions about {skill}
- Each question must have exactly 4 real options
- correctAnswer is 0-based index
- Return ONLY the JSON object"""

INTERVIEW_PREP_PROMPT = """Generate interview preparation for a role.

Role: {role}
Level: {level}
Skills: {skills}
Interview Type: {interview_type}

Return JSON with:
{{
  "questions": [{{"question": "...", "type": "technical|behavioral", "difficulty": "easy|medium|hard", "expected_answer": "..."}}],
  "topics_to_review": ["topic1"],
  "tips": ["tip1", "tip2"]
}}"""

RESUME_BUILDER_PROMPT = """Generate resume content for a candidate.

Personal Info: {personal_info}
Experience: {experience}
Education: {education}
Skills: {skills}
Target Role: {target_role}

Return JSON with:
{{
  "summary": "Professional summary (3-4 lines)",
  "experience_bullets": [{{"company": "", "bullets": ["bullet1"]}}],
  "skills_formatted": {{"technical": [], "soft": []}},
  "ats_keywords": ["keyword1", "keyword2"]
}}"""


career_brain = CareerBrain()
