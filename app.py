"""
CareerIQ - Flask Web App
Microsoft Agents League Hackathon 2026 — Reasoning Agents Track
"""

import logging
import json
import time
from flask import Flask, render_template, request, jsonify
from agent_client import CareerIQAgent, InputValidationError

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.secret_key = "careeriq-hackathon-2026"

SAMPLE_JD = """Senior AI Lead Engineer — OP Labs (Remote, US)

We are looking for a Senior AI Lead Engineer to build internal AI tools, copilots, and agents.

Required:
- 4+ years in software engineering
- 1+ year with applied AI, generative AI, or automation
- Strong understanding of LLMs and common patterns (retrieval, agents)
- Hands-on experience with AI tools: Gemini, Claude, LangChain, Python
- Experience building and scaling production systems
- Strong system design, coding, and debugging skills
- Clear communicator with technical and non-technical audiences

Preferred:
- Experience in fintech, crypto, or high-growth environments
- Background in Data Science or Data Engineering
- Experience building AI agents or advanced automation workflows
- Golang experience
- Experience with Cursor, GitHub Copilot, Claude Code
"""

SAMPLE_PROFILE = """
Name: Alex Chen (SYNTHETIC - for demo purposes only)
Current Role: Senior AI/ML Engineer (Freelance)
Experience: 5+ years

Skills:
- Python, FastAPI, Docker
- LangGraph, LangChain, Google ADK, MCP
- GCP Vertex AI, Azure AI Foundry, Gemini, Claude, GPT-4
- RAG pipelines, multi-agent orchestration
- Production deployments serving enterprise clients
- REST APIs, system design

Education:
- M.Sc. Computer Science
- MIT IDSS, HarvardX CS50 Python

Certifications: MIT IDSS, DataCamp AI/ML, Microsoft AI-102 (in progress)

Notable Projects:
- AI SRE Copilot (hackathon winner)
- LLM Evaluation Framework (0.96/1.0 score)
- TravelAI RAG System

NOTE: This profile is entirely synthetic and used for demonstration purposes only.
No real personal data is included.
"""


@app.route("/")
def index():
    return render_template("index.html",
                           sample_jd=SAMPLE_JD,
                           sample_profile=SAMPLE_PROFILE)


@app.route("/analyze", methods=["POST"])
def analyze():
    data = request.get_json()
    jd = data.get("job_description", "").strip()
    profile = data.get("candidate_profile", "").strip()

    if not jd or not profile:
        return jsonify({"error": "Both fields are required."}), 400

    try:
        agent = CareerIQAgent()
        steps_log = []

        def progress(step, total, label):
            steps_log.append({"step": step, "total": total, "label": label})
            logger.info(f"[Step {step}/{total}] {label}")

        result = agent.analyze(jd, profile, progress_callback=progress)
        result["steps_log"] = steps_log
        return jsonify(result)

    except InputValidationError as e:
        logger.warning(f"Input validation failed: {e}")
        return jsonify({"error": f"Input validation failed: {e}"}), 422

    except Exception as e:
        logger.exception("Analysis pipeline failed")
        return jsonify({"error": f"Analysis failed: {str(e)}"}), 500


@app.route("/health")
def health():
    return jsonify({
        "status": "ok",
        "service": "CareerIQ Agent",
        "version": "2.0.0",
        "features": ["5-step-reasoning", "verifier-agent",
                     "foundry-iq", "input-validation", "telemetry"]
    })


if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=5000)
