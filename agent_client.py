"""
CareerIQ Agent Client v3
6-step reasoning pipeline + A-F Scoring + Interview Prep + STAR Stories
Microsoft Agents League Hackathon 2026 — Reasoning Agents Track
"""

import os
import re
import json
import time
import logging
from typing import Optional, Callable
from dotenv import load_dotenv
from azure.identity import DefaultAzureCredential, get_bearer_token_provider
from openai import OpenAI

load_dotenv()
logger = logging.getLogger(__name__)

# ── Safety ────────────────────────────────────────────────────────────────────

INJECTION_PATTERNS = [
    r"ignore (previous|all|prior) instructions?",
    r"disregard (previous|all|prior|your)",
    r"system prompt", r"jailbreak",
    r"act as (an? )?(different|unrestricted|evil|dan)",
    r"you are now", r"forget (everything|all|your instructions)",
    r"override (your |all )?instructions?", r"do anything now",
]
MAX_INPUT_LENGTH = 8000


class InputValidationError(ValueError):
    pass


def validate_input(text: str, field_name: str = "input") -> str:
    if not text or not text.strip():
        raise InputValidationError(f"{field_name} cannot be empty.")
    if len(text) > MAX_INPUT_LENGTH:
        raise InputValidationError(f"{field_name} exceeds {MAX_INPUT_LENGTH} characters.")
    lower = text.lower()
    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, lower):
            raise InputValidationError(
                f"Unsafe content detected in {field_name}. Please provide genuine content.")
    return re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text).strip()


# ── Prompts ───────────────────────────────────────────────────────────────────

STEP1_PARSE = """You are a precise job requirements extractor.
Extract ALL required and preferred skills from this job description.
Return ONLY valid JSON:
{{
  "job_title": "...",
  "company": "...",
  "required_skills": ["skill1", "skill2"],
  "preferred_skills": ["skill1", "skill2"],
  "experience_years": "...",
  "key_responsibilities": ["...", "..."],
  "domain": "...",
  "seniority": "junior|mid|senior|lead|principal",
  "comp_range": "...",
  "location": "..."
}}
Job Description: {jd}
"""

STEP2_COMPARE = """You are an expert career gap analyst using an A-F scoring system.

Score the candidate across 10 dimensions (each 0-10):
1. Technical Skills Match
2. Experience Level Match  
3. Domain/Industry Fit
4. Leadership & Collaboration
5. Communication Skills
6. Problem Solving Indicators
7. Cultural/Values Fit
8. Growth Trajectory
9. Education & Certifications
10. Tool/Platform Familiarity

Then compute:
- weighted_score: weighted average (Technical 25%, Experience 20%, Domain 15%, rest 5% each)
- letter_grade: A (90-100), B (80-89), C (70-79), D (60-69), F (<60)
- match_percentage: same as weighted_score

Return ONLY valid JSON:
{{
  "scores": {{
    "technical_skills": 0-10,
    "experience_level": 0-10,
    "domain_fit": 0-10,
    "leadership": 0-10,
    "communication": 0-10,
    "problem_solving": 0-10,
    "cultural_fit": 0-10,
    "growth_trajectory": 0-10,
    "education": 0-10,
    "tools_platforms": 0-10
  }},
  "weighted_score": 0-100,
  "letter_grade": "A|B|C|D|F",
  "match_percentage": 0-100,
  "matching_skills": ["skill1", "skill2"],
  "critical_gaps": [
    {{"skill": "...", "importance": "critical|major|minor", "reason": "..."}}
  ],
  "strengths": ["...", "..."],
  "overall_assessment": "strong|good|moderate|weak",
  "apply_recommendation": "apply_now|apply_with_cover|upskill_first|skip"
}}

Job Requirements: {requirements}
Candidate Profile: {profile}
"""

STEP3_RETRIEVE_PROMPT = """Search the knowledge base and recommend specific learning resources for each skill gap.
Return JSON:
{{
  "resources": [
    {{
      "skill": "...",
      "priority": 1,
      "resources": [
        {{"name": "...", "url": "...", "type": "course|doc|book|video", "duration": "..."}}
      ],
      "time_to_proficiency": "...",
      "quick_win": true,
      "source_cited": "knowledge_base|web|model"
    }}
  ],
  "total_upskilling_time": "...",
  "recommended_order": ["skill1", "skill2"]
}}
Gap Analysis: {gap_analysis}
Job Context: {job_context}
"""

STEP_VERIFY_PROMPT = """You are a strict Verifier agent. Check resources for hallucinations and unsupported claims.
Return ONLY valid JSON:
{{
  "verified": true|false,
  "groundedness_score": 0-100,
  "issues_found": ["issue1"],
  "corrections": ["correction1"],
  "verified_resources": [
    {{"skill": "...", "status": "verified|corrected|removed", "reason": "..."}}
  ],
  "verifier_notes": "..."
}}
Resources: {resources}
Job Requirements: {job_requirements}
"""

STEP4_REASON = """You are a strategic career advisor.
Return ONLY valid JSON:
{{
  "blocking_gaps": ["skill1"],
  "negotiable_gaps": ["skill1"],
  "immediate_actions": ["...", "..."],
  "application_strategy": "...",
  "salary_negotiation_tips": ["tip1", "tip2", "tip3"],
  "ready_to_apply_in": "immediately|2-4 weeks|1-2 months|3+ months",
  "confidence_score": 0-100,
  "responsible_ai_note": "This analysis is AI-generated guidance only, not professional career advice."
}}
Gap Analysis: {gap_analysis}
Verified Resources: {resources}
Job Requirements: {job_requirements}
Verification: {verification}
"""

STEP5_INTERVIEW = """You are an expert interview coach. Generate practical interview preparation.

Based on the job requirements and candidate profile, create:
1. Three STAR+R stories (Situation, Task, Action, Result, Reflection) the candidate can use
2. Top 5 likely interview questions for this specific role
3. Three questions the candidate should ask the interviewer

Return ONLY valid JSON:
{{
  "star_stories": [
    {{
      "title": "...",
      "competency": "...",
      "situation": "...",
      "task": "...",
      "action": "...",
      "result": "...",
      "reflection": "...",
      "best_used_for": "..."
    }}
  ],
  "likely_questions": [
    {{"question": "...", "why_asked": "...", "tip": "..."}}
  ],
  "questions_to_ask": ["...", "...", "..."],
  "negotiation_script": "..."
}}

Job Requirements: {job_requirements}
Candidate Profile: {profile}
Strengths: {strengths}
"""

STEP6_GENERATE = """You are CareerIQ, an expert AI career advisor.
Generate a comprehensive action plan using ALL the analysis below.

Structure:
## 🎯 Executive Summary
## 📊 Your Score: [LETTER GRADE] ([PERCENTAGE]%)
## ✅ Your Strengths for This Role
## 🎯 Skill Gaps & Learning Plan
## 📅 30/60/90 Day Roadmap
## 💼 Application Tips
## 💰 Salary Negotiation
## ⚠️ Important Disclaimer

Rules:
- Be honest about critical gaps — do not sugar-coat
- Use the A-F letter grade prominently
- Only recommend verified resources
- Include the apply_recommendation prominently
- Salary tips must be practical and specific
- Disclaimer: remind this is AI guidance, not professional advice

Context:
Job: {job_context}
Candidate: {profile}
Scores: {scores}
Gap Analysis: {gap_analysis}
Resources: {resources}
Strategy: {strategy}
Interview Prep: {interview}
Verification: {verification}
"""

# ── Telemetry ─────────────────────────────────────────────────────────────────

class Telemetry:
    def __init__(self):
        self.steps = []
        self.start_time = time.time()

    def record(self, step, label, duration_ms, success, metadata=None):
        self.steps.append({
            "step": step, "label": label,
            "duration_ms": duration_ms, "success": success,
            "metadata": metadata or {}, "timestamp": time.time()
        })

    def summary(self):
        total = int((time.time() - self.start_time) * 1000)
        return {
            "total_duration_ms": total,
            "steps": self.steps,
            "success_rate": sum(1 for s in self.steps if s["success"]) / len(self.steps) if self.steps else 0
        }


# ── Main Agent ────────────────────────────────────────────────────────────────

class CareerIQAgent:
    """
    CareerIQ v3: 7-step pipeline
    1. Parse JD
    2. A-F Score + Gap Analysis
    3. Foundry IQ Resource Retrieval
    4. Verifier (Critic Agent)
    5. Strategy + Salary Tips
    6. Interview Prep + STAR Stories
    7. Generate Final Report
    """

    def __init__(self):
        raw = os.getenv("AGENT_ENDPOINT", "")
        if not raw:
            raise ValueError("AGENT_ENDPOINT not set in .env")
        self.agent_endpoint = re.sub(r"/responses$", "", raw)
        self.agent_name = os.getenv("AGENT_NAME", "careeriq-agent")
        self.model = os.getenv("MODEL_NAME", "gpt-4.1-mini")

        token_provider = get_bearer_token_provider(
            DefaultAzureCredential(), "https://ai.azure.com/.default")
        self.client = OpenAI(
            api_key=token_provider,
            base_url=self.agent_endpoint,
            default_query={"api-version": "2025-11-15-preview"}
        )
        logger.info(f"CareerIQ v3 initialized | model={self.model}")

    def _llm(self, system, user, as_json=False):
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": user}]
        kwargs = {"model": self.model, "input": messages}
        if as_json:
            kwargs["text"] = {"format": {"type": "json_object"}}
        return self.client.responses.create(**kwargs).output_text

    def _agent(self, user):
        try:
            return self.client.responses.create(
                model=self.agent_name,
                input=[{"role": "user", "content": user}]
            ).output_text
        except Exception as e:
            logger.warning(f"Agent fallback: {e}")
            return self._llm("You are CareerIQ knowledge retrieval.", user)

    def _json(self, raw, fallback):
        try:
            clean = re.sub(r"```json\s*|\s*```", "", raw).strip()
            return json.loads(clean)
        except Exception:
            return {**fallback, "raw": raw}

    def analyze(self, job_description: str, candidate_profile: str,
                progress_callback: Optional[Callable] = None) -> dict:

        telemetry = Telemetry()
        results = {}
        total = 7

        jd = validate_input(job_description, "job_description")
        profile = validate_input(candidate_profile, "candidate_profile")

        def step(n, label, duration_ms=0, success=True, meta=None):
            if progress_callback:
                progress_callback(n, total, label)
            telemetry.record(n, label, duration_ms, success, meta)
            logger.info(f"[{n}/{total}] {label} ({duration_ms}ms)")

        # Step 1: Parse JD
        t = time.time()
        job_req = self._json(
            self._llm("Extract job requirements. Return only valid JSON.",
                      STEP1_PARSE.format(jd=jd), as_json=True),
            {"required_skills": [], "preferred_skills": []}
        )
        ms = int((time.time()-t)*1000)
        step(1, "Job requirements extracted", ms,
             meta={"skills": len(job_req.get("required_skills", []))})
        results["job_requirements"] = job_req

        # Step 2: A-F Score + Gap Analysis
        t = time.time()
        gap_analysis = self._json(
            self._llm("You are an expert career gap analyst using A-F scoring. Return only valid JSON.",
                      STEP2_COMPARE.format(
                          requirements=json.dumps(job_req, indent=2),
                          profile=profile), as_json=True),
            {"match_percentage": 0, "letter_grade": "C", "critical_gaps": [], "scores": {}}
        )
        ms = int((time.time()-t)*1000)
        step(2, f"A-F Score computed: {gap_analysis.get('letter_grade','?')} ({gap_analysis.get('match_percentage',0)}%)",
             ms, meta={"grade": gap_analysis.get("letter_grade"),
                       "match": gap_analysis.get("match_percentage", 0),
                       "gaps": len(gap_analysis.get("critical_gaps", []))})
        results["gap_analysis"] = gap_analysis

        # Step 3: Foundry IQ Retrieval
        t = time.time()
        resources = self._json(
            self._agent(STEP3_RETRIEVE_PROMPT.format(
                gap_analysis=json.dumps(gap_analysis, indent=2),
                job_context=json.dumps(job_req, indent=2))),
            {"resources": []}
        )
        ms = int((time.time()-t)*1000)
        step(3, "Knowledge base retrieval complete (Foundry IQ)", ms,
             meta={"resources": len(resources.get("resources", []))})
        results["learning_resources"] = resources

        # Step 4: Verifier
        t = time.time()
        verification = self._json(
            self._llm("You are a strict Verifier agent. Return only valid JSON.",
                      STEP_VERIFY_PROMPT.format(
                          resources=json.dumps(resources, indent=2),
                          job_requirements=json.dumps(job_req, indent=2)), as_json=True),
            {"verified": False, "groundedness_score": 0, "issues_found": [], "corrections": []}
        )
        ms = int((time.time()-t)*1000)
        step(4, f"Verification complete — groundedness: {verification.get('groundedness_score',0)}%",
             ms, meta={"groundedness": verification.get("groundedness_score", 0),
                       "issues": len(verification.get("issues_found", []))})
        results["verification"] = verification

        # Step 5: Strategy + Salary
        t = time.time()
        strategy = self._json(
            self._llm("You are a strategic career advisor. Return only valid JSON.",
                      STEP4_REASON.format(
                          gap_analysis=json.dumps(gap_analysis, indent=2),
                          resources=json.dumps(resources, indent=2),
                          job_requirements=json.dumps(job_req, indent=2),
                          verification=json.dumps(verification, indent=2)), as_json=True),
            {"ready_to_apply_in": "unknown", "salary_negotiation_tips": []}
        )
        ms = int((time.time()-t)*1000)
        step(5, "Strategy + salary tips formulated", ms,
             meta={"ready": strategy.get("ready_to_apply_in")})
        results["strategy"] = strategy

        # Step 6: Interview Prep + STAR Stories
        t = time.time()
        interview = self._json(
            self._llm("You are an expert interview coach. Return only valid JSON.",
                      STEP5_INTERVIEW.format(
                          job_requirements=json.dumps(job_req, indent=2),
                          profile=profile,
                          strengths=json.dumps(gap_analysis.get("strengths", []), indent=2)), as_json=True),
            {"star_stories": [], "likely_questions": [], "questions_to_ask": []}
        )
        ms = int((time.time()-t)*1000)
        step(6, f"Interview prep ready — {len(interview.get('star_stories',[]))} STAR stories generated",
             ms, meta={"stories": len(interview.get("star_stories", [])),
                       "questions": len(interview.get("likely_questions", []))})
        results["interview_prep"] = interview

        # Step 7: Final Report
        t = time.time()
        final_report = self._llm(
            "You are CareerIQ, an expert AI career advisor. Write clearly and honestly.",
            STEP6_GENERATE.format(
                job_context=json.dumps(job_req, indent=2),
                profile=profile,
                scores=json.dumps(gap_analysis.get("scores", {}), indent=2),
                gap_analysis=json.dumps(gap_analysis, indent=2),
                resources=json.dumps(resources, indent=2),
                strategy=json.dumps(strategy, indent=2),
                interview=json.dumps(interview, indent=2),
                verification=json.dumps(verification, indent=2)
            )
        )
        ms = int((time.time()-t)*1000)
        step(7, "Action plan generated", ms)
        results["final_report"] = final_report

        results["match_percentage"] = gap_analysis.get("match_percentage", 0)
        results["letter_grade"] = gap_analysis.get("letter_grade", "C")
        results["overall_assessment"] = gap_analysis.get("overall_assessment", "moderate")
        results["groundedness_score"] = verification.get("groundedness_score", 0)
        results["apply_recommendation"] = gap_analysis.get("apply_recommendation", "upskill_first")
        results["telemetry"] = telemetry.summary()

        logger.info(f"Complete | grade={results['letter_grade']} | "
                    f"match={results['match_percentage']}% | "
                    f"groundedness={results['groundedness_score']}% | "
                    f"total={results['telemetry']['total_duration_ms']}ms")
        return results
