"""
CareerIQ Agent Client v3
7-step reasoning pipeline + A-F Scoring + Interview Prep + STAR Stories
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
Return ONLY valid JSON with no markdown:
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
1. Technical Skills Match (weight 25%)
2. Experience Level Match (weight 20%)
3. Domain/Industry Fit (weight 15%)
4. Leadership & Collaboration (weight 5%)
5. Communication Skills (weight 5%)
6. Problem Solving Indicators (weight 5%)
7. Cultural/Values Fit (weight 5%)
8. Growth Trajectory (weight 5%)
9. Education & Certifications (weight 5%)
10. Tool/Platform Familiarity (weight 10%)

letter_grade: A=90-100, B=80-89, C=70-79, D=60-69, F=below 60

Return ONLY valid JSON with no markdown:
{{
  "scores": {{
    "technical_skills": 8,
    "experience_level": 7,
    "domain_fit": 6,
    "leadership": 7,
    "communication": 8,
    "problem_solving": 8,
    "cultural_fit": 7,
    "growth_trajectory": 8,
    "education": 7,
    "tools_platforms": 8
  }},
  "weighted_score": 75,
  "letter_grade": "C",
  "match_percentage": 75,
  "matching_skills": ["Python", "LangChain"],
  "critical_gaps": [
    {{"skill": "Golang", "importance": "minor", "reason": "preferred not required"}}
  ],
  "strengths": ["Strong LLM experience", "Production deployments"],
  "overall_assessment": "good",
  "apply_recommendation": "apply_now"
}}

Job Requirements: {requirements}
Candidate Profile: {profile}
"""

STEP3_RETRIEVE = """You are a career learning advisor with access to a knowledge base of skill frameworks, learning resources, and job market trends.

Recommend specific learning resources for each skill gap identified.
Return ONLY valid JSON with no markdown:
{{
  "resources": [
    {{
      "skill": "Golang",
      "priority": 1,
      "resources": [
        {{"name": "Go by Example", "url": "https://gobyexample.com", "type": "doc", "duration": "1 week"}}
      ],
      "time_to_proficiency": "3-4 weeks",
      "quick_win": true,
      "source_cited": "knowledge_base"
    }}
  ],
  "total_upskilling_time": "4-6 weeks",
  "recommended_order": ["skill1", "skill2"]
}}

Gap Analysis: {gap_analysis}
Job Context: {job_context}
"""

STEP_VERIFY = """You are a strict Verifier agent. Your job is to check learning resources for accuracy and groundedness.
For each resource, verify it is real and credible.
Return ONLY valid JSON with no markdown:
{{
  "verified": true,
  "groundedness_score": 85,
  "issues_found": [],
  "corrections": [],
  "verified_resources": [
    {{"skill": "Golang", "status": "verified", "reason": "Go by Example is a well-known resource"}}
  ],
  "verifier_notes": "All resources appear credible and relevant."
}}

Resources: {resources}
Job Requirements: {job_requirements}
"""

STEP4_REASON = """You are a strategic career advisor.
Return ONLY valid JSON with no markdown:
{{
  "blocking_gaps": ["skill1"],
  "negotiable_gaps": ["skill2"],
  "immediate_actions": ["Apply this week", "Start Golang basics"],
  "application_strategy": "Strong candidate, apply with tailored cover letter highlighting LLM experience.",
  "salary_negotiation_tips": [
    "Research market rates on levels.fyi before negotiating",
    "Anchor high — start 15-20% above your target",
    "Use competing offers as leverage if available"
  ],
  "ready_to_apply_in": "immediately",
  "confidence_score": 80,
  "responsible_ai_note": "This analysis is AI-generated guidance only, not professional career advice."
}}

Gap Analysis: {gap_analysis}
Resources: {resources}
Job Requirements: {job_requirements}
Verification: {verification}
"""

STEP5_INTERVIEW = """You are an expert interview coach.
Generate 3 STAR+R stories, 5 likely questions, and 3 questions to ask.
Return ONLY valid JSON with no markdown:
{{
  "star_stories": [
    {{
      "title": "Production AI Deployment",
      "competency": "Technical Leadership",
      "situation": "...",
      "task": "...",
      "action": "...",
      "result": "...",
      "reflection": "...",
      "best_used_for": "technical leadership questions"
    }}
  ],
  "likely_questions": [
    {{"question": "Tell me about a production AI system you built.", "why_asked": "Tests real experience", "tip": "Use STAR format, focus on scale and impact"}}
  ],
  "questions_to_ask": [
    "What does success look like in the first 90 days?",
    "What AI tools does the team currently use?",
    "How does the team approach responsible AI?"
  ],
  "negotiation_script": "I am very excited about this role. Based on my research and experience, I was expecting a range of $X to $Y. Is there flexibility there?"
}}

Job Requirements: {job_requirements}
Candidate Profile: {profile}
Strengths: {strengths}
"""

STEP6_GENERATE = """You are CareerIQ, an expert AI career advisor.
Generate a comprehensive, honest action plan.

Use these exact section headers:
## 🎯 Executive Summary
## 📊 Your Score
## ✅ Your Strengths
## 🎯 Skill Gaps and Learning Plan
## 📅 30/60/90 Day Roadmap
## 💼 Application Tips
## 💰 Salary Negotiation
## ⚠️ Important Disclaimer

Rules:
- Be specific and actionable
- Mention the letter grade and percentage prominently
- Include the apply recommendation clearly
- End with a disclaimer that this is AI guidance only

Context:
Job: {job_context}
Candidate: {profile}
Scores: {scores}
Gap Analysis: {gap_analysis}
Resources: {resources}
Strategy: {strategy}
Interview: {interview}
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
    """CareerIQ v3 — 7-step reasoning pipeline"""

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
        logger.info(f"CareerIQ v3 | endpoint={self.agent_endpoint} | model={self.model}")

    def _llm(self, system: str, user: str) -> str:
        """Single LLM call — combines system + user into one string for Foundry API."""
        combined = f"{system}\n\n{user}"
        response = self.client.responses.create(
            model=self.model,
            input=combined
        )
        return response.output_text

    def _agent(self, user: str) -> str:
        """Call deployed Foundry agent (Foundry IQ knowledge base)."""
        try:
            response = self.client.responses.create(
                model=self.agent_name,
                input=user
            )
            return response.output_text
        except Exception as e:
            logger.warning(f"Agent fallback to model: {e}")
            return self._llm("You are CareerIQ knowledge retrieval specialist.", user)

    def _json(self, raw: str, fallback: dict) -> dict:
        """Safe JSON parse with fallback."""
        try:
            clean = re.sub(r"```json\s*|\s*```", "", raw).strip()
            # Find JSON object in response
            match = re.search(r'\{.*\}', clean, re.DOTALL)
            if match:
                return json.loads(match.group())
            return json.loads(clean)
        except Exception:
            logger.warning(f"JSON parse failed. Raw: {raw[:100]}")
            return {**fallback, "raw": raw}

    def analyze(self, job_description: str, candidate_profile: str,
                progress_callback: Optional[Callable] = None) -> dict:

        telemetry = Telemetry()
        results = {}
        total = 7

        jd = validate_input(job_description, "job_description")
        profile = validate_input(candidate_profile, "candidate_profile")

        def step(n, label, ms=0, success=True, meta=None):
            if progress_callback:
                progress_callback(n, total, label)
            telemetry.record(n, label, ms, success, meta)
            logger.info(f"[{n}/{total}] {label} ({ms}ms)")

        # Step 1: Parse JD
        t = time.time()
        job_req = self._json(
            self._llm("Extract job requirements. Return only valid JSON with no markdown.",
                      STEP1_PARSE.format(jd=jd)),
            {"required_skills": [], "preferred_skills": [], "job_title": "Unknown"}
        )
        ms = int((time.time()-t)*1000)
        step(1, "Job requirements extracted", ms,
             meta={"skills": len(job_req.get("required_skills", []))})
        results["job_requirements"] = job_req

        # Step 2: A-F Score
        t = time.time()
        gap_analysis = self._json(
            self._llm("You are an expert career gap analyst. Return only valid JSON with no markdown.",
                      STEP2_COMPARE.format(
                          requirements=json.dumps(job_req, indent=2),
                          profile=profile)),
            {"match_percentage": 70, "letter_grade": "C", "critical_gaps": [],
             "scores": {}, "strengths": [], "matching_skills": []}
        )
        ms = int((time.time()-t)*1000)
        step(2, f"A-F Score: {gap_analysis.get('letter_grade','?')} ({gap_analysis.get('match_percentage',0)}%)",
             ms, meta={"grade": gap_analysis.get("letter_grade"),
                       "match": gap_analysis.get("match_percentage", 0)})
        results["gap_analysis"] = gap_analysis

        # Step 3: Foundry IQ Retrieval
        t = time.time()
        resources = self._json(
            self._agent(STEP3_RETRIEVE.format(
                gap_analysis=json.dumps(gap_analysis, indent=2),
                job_context=json.dumps(job_req, indent=2))),
            {"resources": [], "total_upskilling_time": "Unknown"}
        )
        ms = int((time.time()-t)*1000)
        step(3, "Foundry IQ knowledge base retrieval complete", ms,
             meta={"resources": len(resources.get("resources", []))})
        results["learning_resources"] = resources

        # Step 4: Verifier
        t = time.time()
        verification = self._json(
            self._llm("You are a strict Verifier agent. Return only valid JSON with no markdown.",
                      STEP_VERIFY.format(
                          resources=json.dumps(resources, indent=2),
                          job_requirements=json.dumps(job_req, indent=2))),
            {"verified": True, "groundedness_score": 75, "issues_found": [], "corrections": []}
        )
        ms = int((time.time()-t)*1000)
        step(4, f"Verification complete — groundedness: {verification.get('groundedness_score',0)}%",
             ms, meta={"groundedness": verification.get("groundedness_score", 0)})
        results["verification"] = verification

        # Step 5: Strategy + Salary
        t = time.time()
        strategy = self._json(
            self._llm("You are a strategic career advisor. Return only valid JSON with no markdown.",
                      STEP4_REASON.format(
                          gap_analysis=json.dumps(gap_analysis, indent=2),
                          resources=json.dumps(resources, indent=2),
                          job_requirements=json.dumps(job_req, indent=2),
                          verification=json.dumps(verification, indent=2))),
            {"ready_to_apply_in": "2-4 weeks", "salary_negotiation_tips": [],
             "immediate_actions": [], "blocking_gaps": [], "negotiable_gaps": []}
        )
        ms = int((time.time()-t)*1000)
        step(5, "Strategy + salary tips formulated", ms,
             meta={"ready": strategy.get("ready_to_apply_in")})
        results["strategy"] = strategy

        # Step 6: Interview Prep
        t = time.time()
        interview = self._json(
            self._llm("You are an expert interview coach. Return only valid JSON with no markdown.",
                      STEP5_INTERVIEW.format(
                          job_requirements=json.dumps(job_req, indent=2),
                          profile=profile,
                          strengths=json.dumps(gap_analysis.get("strengths", []), indent=2))),
            {"star_stories": [], "likely_questions": [], "questions_to_ask": [], "negotiation_script": ""}
        )
        ms = int((time.time()-t)*1000)
        step(6, f"Interview prep — {len(interview.get('star_stories',[]))} STAR stories generated",
             ms, meta={"stories": len(interview.get("star_stories", []))})
        results["interview_prep"] = interview

        # Step 7: Final Report
        t = time.time()
        final_report = self._llm(
            "You are CareerIQ, an expert AI career advisor. Write clearly, honestly, and encouragingly.",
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
        results["overall_assessment"] = gap_analysis.get("overall_assessment", "good")
        results["groundedness_score"] = verification.get("groundedness_score", 0)
        results["apply_recommendation"] = gap_analysis.get("apply_recommendation", "apply_with_cover")
        results["telemetry"] = telemetry.summary()

        logger.info(f"Complete | grade={results['letter_grade']} | "
                    f"match={results['match_percentage']}% | "
                    f"total={results['telemetry']['total_duration_ms']}ms")
        return results