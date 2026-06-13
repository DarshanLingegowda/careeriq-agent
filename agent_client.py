"""
CareerIQ Agent Client
5-step reasoning pipeline + Verifier + Safety + Telemetry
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

# ── Safety guardrails ─────────────────────────────────────────────────────────

INJECTION_PATTERNS = [
    r"ignore (previous|all|prior) instructions?",
    r"disregard (previous|all|prior|your)",
    r"system prompt",
    r"jailbreak",
    r"act as (an? )?(different|unrestricted|evil|dan)",
    r"you are now",
    r"forget (everything|all|your instructions)",
    r"override (your |all )?instructions?",
    r"do anything now",
]

MAX_INPUT_LENGTH = 8000  # chars


class InputValidationError(ValueError):
    pass


def validate_input(text: str, field_name: str = "input") -> str:
    """Sanitize and validate user input. Raises InputValidationError on violation."""
    if not text or not text.strip():
        raise InputValidationError(f"{field_name} cannot be empty.")
    if len(text) > MAX_INPUT_LENGTH:
        raise InputValidationError(
            f"{field_name} exceeds maximum length of {MAX_INPUT_LENGTH} characters."
        )
    lower = text.lower()
    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, lower):
            raise InputValidationError(
                f"Potentially unsafe content detected in {field_name}. "
                "Please provide a genuine job description or professional profile."
            )
    # Strip null bytes and control chars (keep newlines/tabs)
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    return cleaned.strip()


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
  "seniority": "junior|mid|senior|lead|principal"
}}

Job Description:
{jd}
"""

STEP2_COMPARE = """You are an expert career gap analyst.
Compare the candidate profile against the job requirements.
Return ONLY valid JSON:
{{
  "matching_skills": ["skill1", "skill2"],
  "critical_gaps": [
    {{"skill": "...", "importance": "critical|major|minor", "reason": "..."}}
  ],
  "match_percentage": 0-100,
  "strengths": ["...", "..."],
  "overall_assessment": "strong|good|moderate|weak"
}}

Job Requirements:
{requirements}

Candidate Profile:
{profile}
"""

STEP3_RETRIEVE_PROMPT = """Search the knowledge base and recommend specific learning resources for each skill gap.
For each gap provide the best resources with time estimates.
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

Gap Analysis:
{gap_analysis}

Job Context:
{job_context}
"""

STEP_VERIFY_PROMPT = """You are a strict Verifier agent. Your job is to critically review
the learning resources and gap analysis for quality, accuracy, and groundedness.

Check each resource recommendation:
1. Is the resource real and credible? (not invented)
2. Is the time estimate realistic?
3. Does the gap analysis actually match the job requirements?
4. Are there any hallucinated or unsupported claims?

Return ONLY valid JSON:
{{
  "verified": true|false,
  "groundedness_score": 0-100,
  "issues_found": ["issue1", "issue2"],
  "corrections": ["correction1", "correction2"],
  "verified_resources": [
    {{
      "skill": "...",
      "status": "verified|corrected|removed",
      "reason": "..."
    }}
  ],
  "verifier_notes": "..."
}}

Resources to verify:
{resources}

Job Requirements (ground truth):
{job_requirements}
"""

STEP4_REASON = """You are a strategic career advisor.
Based on all analysis, reason about application strategy.
Return ONLY valid JSON:
{{
  "blocking_gaps": ["skill1", "skill2"],
  "negotiable_gaps": ["skill1", "skill2"],
  "immediate_actions": ["...", "..."],
  "application_strategy": "...",
  "ready_to_apply_in": "immediately|2-4 weeks|1-2 months|3+ months",
  "confidence_score": 0-100,
  "responsible_ai_note": "This analysis is AI-generated and should be used as guidance only."
}}

Gap Analysis: {gap_analysis}
Verified Resources: {resources}
Job Requirements: {job_requirements}
Verification Report: {verification}
"""

STEP5_GENERATE = """You are CareerIQ, an expert AI career advisor.
Generate a comprehensive, actionable career action plan.

IMPORTANT: 
- Be honest about gaps — do not sugar-coat critical missing skills
- Clearly mark AI-generated advice: remind the user this is AI guidance, not professional career counselling
- Only recommend resources that were verified as credible
- Include a 30/60/90 day roadmap

Structure:
## Executive Summary
## Your Match Score
## Strengths for This Role  
## Skill Gaps & Learning Plan
## 30/60/90 Day Roadmap
## Application Tips
## Important Disclaimer

All context:
Job: {job_context}
Candidate: {profile}
Gap Analysis: {gap_analysis}
Verified Resources: {resources}
Strategy: {strategy}
Verification: {verification}
"""


# ── Telemetry ─────────────────────────────────────────────────────────────────

class Telemetry:
    """Simple step-level telemetry tracker."""

    def __init__(self):
        self.steps = []
        self.start_time = time.time()

    def record(self, step: int, label: str, duration_ms: int,
               success: bool, metadata: dict = None):
        self.steps.append({
            "step": step,
            "label": label,
            "duration_ms": duration_ms,
            "success": success,
            "metadata": metadata or {},
            "timestamp": time.time()
        })

    def summary(self) -> dict:
        total = int((time.time() - self.start_time) * 1000)
        return {
            "total_duration_ms": total,
            "steps": self.steps,
            "success_rate": (
                sum(1 for s in self.steps if s["success"]) / len(self.steps)
                if self.steps else 0
            )
        }


# ── Main Agent ────────────────────────────────────────────────────────────────

class CareerIQAgent:
    """
    CareerIQ: 6-step reasoning pipeline with Verifier, Safety, and Telemetry.

    Steps:
      1. Parse JD → extract requirements
      2. Compare skills → gap analysis
      3. Retrieve learning resources via Foundry IQ
      4. VERIFY → critic agent checks groundedness (NEW)
      5. Reason → application strategy
      6. Generate → final action plan
    """

    def __init__(self):
        raw_endpoint = os.getenv("AGENT_ENDPOINT", "")
        if not raw_endpoint:
            raise ValueError("AGENT_ENDPOINT not set in .env")

        # Strip /responses suffix for base_url
        self.agent_endpoint = re.sub(r"/responses$", "", raw_endpoint)
        self.agent_name = os.getenv("AGENT_NAME", "careeriq-agent")
        self.model = os.getenv("MODEL_NAME", "gpt-4.1-mini")

        token_provider = get_bearer_token_provider(
            DefaultAzureCredential(),
            "https://ai.azure.com/.default"
        )
        self.client = OpenAI(
            api_key=token_provider,
            base_url=self.agent_endpoint,
            default_query={"api-version": "2025-11-15-preview"}
        )
        logger.info(f"CareerIQ Agent initialized | model={self.model}")

    def _llm(self, system: str, user: str, as_json: bool = False) -> str:
        """Direct LLM call."""
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user}
        ]
        kwargs = {"model": self.model, "input": messages}
        if as_json:
            kwargs["text"] = {"format": {"type": "json_object"}}
        response = self.client.responses.create(**kwargs)
        return response.output_text

    def _agent(self, user: str) -> str:
        """Call deployed Foundry agent (uses Foundry IQ knowledge base)."""
        try:
            response = self.client.responses.create(
                model=self.agent_name,
                input=[{"role": "user", "content": user}]
            )
            return response.output_text
        except Exception as e:
            logger.warning(f"Agent call failed, falling back to model: {e}")
            return self._llm(
                "You are CareerIQ knowledge retrieval. Find learning resources.",
                user
            )

    def _parse_json(self, raw: str, fallback: dict) -> dict:
        """Safe JSON parse with fallback."""
        try:
            # Strip markdown fences if present
            clean = re.sub(r"```json\s*|\s*```", "", raw).strip()
            return json.loads(clean)
        except json.JSONDecodeError:
            logger.warning(f"JSON parse failed, using fallback. Raw: {raw[:100]}")
            return {**fallback, "raw": raw}

    def analyze(self, job_description: str, candidate_profile: str,
                progress_callback: Optional[Callable] = None) -> dict:
        """
        Run the full 6-step reasoning + verification pipeline.

        Args:
            job_description: Raw job description text (validated internally)
            candidate_profile: Candidate's skills and experience
            progress_callback: fn(step, total_steps, label) called at each step

        Returns:
            Full results dict including telemetry
        """
        telemetry = Telemetry()
        results = {"telemetry": None}

        # ── Input validation (safety) ──────────────────────────────────────
        jd = validate_input(job_description, "job_description")
        profile = validate_input(candidate_profile, "candidate_profile")

        total_steps = 6

        def update(step: int, label: str, t: Telemetry,
                   duration_ms: int = 0, success: bool = True,
                   metadata: dict = None):
            if progress_callback:
                progress_callback(step, total_steps, label)
            t.record(step, label, duration_ms, success, metadata)
            logger.info(f"[Step {step}/{total_steps}] {label} "
                        f"({duration_ms}ms, success={success})")

        # ── STEP 1: Parse JD ──────────────────────────────────────────────
        t0 = time.time()
        raw1 = self._llm(
            "You are a precise job requirements extractor. Return only valid JSON.",
            STEP1_PARSE.format(jd=jd),
            as_json=True
        )
        job_req = self._parse_json(raw1, {"required_skills": [], "preferred_skills": []})
        ms1 = int((time.time() - t0) * 1000)
        update(1, "Job requirements extracted", telemetry, ms1,
               metadata={"skills_found": len(job_req.get("required_skills", []))})
        results["job_requirements"] = job_req

        # ── STEP 2: Compare skills ────────────────────────────────────────
        t0 = time.time()
        raw2 = self._llm(
            "You are an expert career gap analyst. Return only valid JSON.",
            STEP2_COMPARE.format(
                requirements=json.dumps(job_req, indent=2),
                profile=profile
            ),
            as_json=True
        )
        gap_analysis = self._parse_json(raw2, {"match_percentage": 0, "critical_gaps": []})
        ms2 = int((time.time() - t0) * 1000)
        update(2, "Skill gap analysis complete", telemetry, ms2,
               metadata={
                   "match_pct": gap_analysis.get("match_percentage", 0),
                   "gaps_found": len(gap_analysis.get("critical_gaps", []))
               })
        results["gap_analysis"] = gap_analysis

        # ── STEP 3: Retrieve via Foundry IQ ──────────────────────────────
        t0 = time.time()
        raw3 = self._agent(
            STEP3_RETRIEVE_PROMPT.format(
                gap_analysis=json.dumps(gap_analysis, indent=2),
                job_context=json.dumps(job_req, indent=2)
            )
        )
        resources = self._parse_json(raw3, {"resources": []})
        ms3 = int((time.time() - t0) * 1000)
        update(3, "Knowledge base retrieval complete (Foundry IQ)", telemetry, ms3,
               metadata={"resources_found": len(resources.get("resources", []))})
        results["learning_resources"] = resources

        # ── STEP 4: VERIFY (Critic Agent) ─────────────────────────────────
        t0 = time.time()
        raw4 = self._llm(
            "You are a strict Verifier agent. Check for hallucinations and "
            "unsupported claims. Return only valid JSON.",
            STEP_VERIFY_PROMPT.format(
                resources=json.dumps(resources, indent=2),
                job_requirements=json.dumps(job_req, indent=2)
            ),
            as_json=True
        )
        verification = self._parse_json(raw4, {
            "verified": False,
            "groundedness_score": 0,
            "issues_found": [],
            "corrections": []
        })
        ms4 = int((time.time() - t0) * 1000)
        update(4, "Verification complete (Critic Agent)", telemetry, ms4,
               metadata={
                   "groundedness_score": verification.get("groundedness_score", 0),
                   "issues_found": len(verification.get("issues_found", [])),
                   "verified": verification.get("verified", False)
               })
        results["verification"] = verification

        # ── STEP 5: Reason strategy ───────────────────────────────────────
        t0 = time.time()
        raw5 = self._llm(
            "You are a strategic career advisor. Return only valid JSON.",
            STEP4_REASON.format(
                gap_analysis=json.dumps(gap_analysis, indent=2),
                resources=json.dumps(resources, indent=2),
                job_requirements=json.dumps(job_req, indent=2),
                verification=json.dumps(verification, indent=2)
            ),
            as_json=True
        )
        strategy = self._parse_json(raw5, {"ready_to_apply_in": "unknown"})
        ms5 = int((time.time() - t0) * 1000)
        update(5, "Application strategy formulated", telemetry, ms5,
               metadata={"ready_to_apply": strategy.get("ready_to_apply_in", "unknown")})
        results["strategy"] = strategy

        # ── STEP 6: Generate final report ─────────────────────────────────
        t0 = time.time()
        final_report = self._llm(
            "You are CareerIQ, an expert AI career advisor. "
            "Write clearly, honestly, and encouragingly.",
            STEP5_GENERATE.format(
                job_context=json.dumps(job_req, indent=2),
                profile=profile,
                gap_analysis=json.dumps(gap_analysis, indent=2),
                resources=json.dumps(resources, indent=2),
                strategy=json.dumps(strategy, indent=2),
                verification=json.dumps(verification, indent=2)
            )
        )
        ms6 = int((time.time() - t0) * 1000)
        update(6, "Action plan generated", telemetry, ms6)
        results["final_report"] = final_report

        # ── Finalize ──────────────────────────────────────────────────────
        results["match_percentage"] = gap_analysis.get("match_percentage", 0)
        results["overall_assessment"] = gap_analysis.get("overall_assessment", "moderate")
        results["groundedness_score"] = verification.get("groundedness_score", 0)
        results["telemetry"] = telemetry.summary()

        logger.info(
            f"Analysis complete | match={results['match_percentage']}% | "
            f"groundedness={results['groundedness_score']}% | "
            f"total={results['telemetry']['total_duration_ms']}ms"
        )
        return results
