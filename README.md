# 🧠 CareerIQ — AI Job-Skill Gap Analyzer

> **Microsoft Agents League Hackathon 2026 · Reasoning Agents Track**
> Built with Microsoft Foundry · Foundry IQ · Verifier Agent Pattern · Responsible AI

---

## ⚠️ Synthetic Data Disclaimer

**All data in this project is entirely synthetic and used for demonstration purposes only.**

- No real personal data, PII, or employee records are included
- Candidate profiles use clearly fictional identifiers (e.g., "Alex Chen — SYNTHETIC")
- Knowledge base documents contain general, publicly available information
- No confidential company information or proprietary data is included
- All demo outputs are AI-generated and not professional career advice

---

## 🎯 What It Does

Paste any job description + your (anonymized) profile → CareerIQ reasons through **6 steps** including a **Verifier Agent** to deliver:

- ✅ **Match Score** — How well you fit the role (%)
- 🔍 **Groundedness Score** — How verified the recommendations are
- 🎯 **Gap Analysis** — Critical vs. negotiable skill gaps
- 📚 **Verified Learning Resources** — From Foundry IQ knowledge base
- 🚀 **Application Strategy** — Apply now or upskill first?
- 📋 **30/60/90 Day Roadmap** — Actionable steps

---

## 🔄 6-Step Reasoning Pipeline

```
Step 1: PARSE      → Extract required skills from job description
Step 2: COMPARE    → Match candidate vs requirements → identify gaps
Step 3: RETRIEVE   → Foundry IQ searches knowledge base (hybrid retrieval)
Step 4: VERIFY     → Critic Agent checks groundedness + catches hallucinations ← NEW
Step 5: REASON     → Prioritize gaps, formulate application strategy
Step 6: GENERATE   → Personalized action plan + 30/60/90 day roadmap
```

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────┐
│                CareerIQ Web App (Flask)                  │
│         Input Validation · Injection Detection           │
└──────────────────────┬──────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────┐
│           CareerIQ 6-Step Reasoning Pipeline             │
│                                                          │
│  Step 1 → Step 2 → Step 3 → Step 4 → Step 5 → Step 6   │
│  Parse    Compare  Retrieve  VERIFY   Reason   Generate  │
│                    (FIQ)   (Critic)                      │
└──────┬──────────────┬─────────┬──────────────────────────┘
       │              │         │
       ▼              ▼         ▼
┌──────────┐  ┌─────────────────────────────────┐
│ gpt-4.1- │  │     Microsoft Foundry IQ         │
│   mini   │  │  Hybrid Knowledge Retrieval      │
│  (Azure  │  │                                  │
│  OpenAI) │  │  ├── skill_frameworks.md         │
│          │  │  ├── learning_resources.md        │
└──────────┘  │  └── job_market_trends.md        │
              └──────────────┬────────────────────┘
                             │
                             ▼
                  ┌──────────────────────┐
                  │   Azure AI Search    │
                  │  (Hybrid Retrieval + │
                  │   Semantic Ranking)  │
                  └──────────────────────┘

Telemetry: Step-level timing · Success rates · Groundedness scores
Safety: Input validation · Injection detection · HTTP 422 on violations
```

---

## 💡 Microsoft IQ Integration

Uses **Foundry IQ** — agentic knowledge retrieval layer:

| Feature | Implementation |
|---------|---------------|
| Knowledge Base | 3 synthetic docs (skill frameworks, learning resources, market trends) |
| Retrieval | Hybrid: Azure AI Search keyword + semantic ranking |
| Grounding | Cited answers, source tracking per resource |
| Verifier | Critic agent scores groundedness 0-100% |

---

## 🔐 Security & Responsible AI

| Control | Implementation |
|---------|---------------|
| Input validation | Length limits, empty check |
| Injection detection | Regex patterns for 8 common attack vectors |
| HTTP 422 | Returned on validation failure (not passed to model) |
| Synthetic data only | No real PII anywhere in codebase |
| AI disclaimer | Shown in UI and generated reports |
| Responsible AI note | Embedded in every strategy output |

---

## 📊 Telemetry

Every pipeline run tracks:
- Per-step duration (ms)
- Success/failure per step
- Total pipeline duration
- Groundedness score from Verifier
- Metadata (skills found, gaps detected, resources retrieved)

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| Agent Platform | Microsoft Foundry |
| IQ Layer | Foundry IQ (Azure AI Search) |
| LLM | gpt-4.1-mini |
| Reasoning Pattern | Planner → Executor → Critic/Verifier |
| Backend | Python 3.13 + Flask |
| Auth | Azure DefaultAzureCredential |
| Frontend | HTML/CSS/Vanilla JS |
| Safety | Pydantic-style validation + regex guardrails |

---

## 🚀 Setup & Run

### Prerequisites
- Python 3.13+
- Azure subscription + CLI (`az login`)
- Microsoft Foundry project with `careeriq-agent` deployed

### Steps

```bash
git clone https://github.com/YOUR_USERNAME/careeriq-agent.git
cd careeriq-agent

python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # Mac/Linux

pip install -r requirements.txt

cp .env.example .env
# Edit .env with your Foundry endpoint

az login
python app.py
```

Open [http://localhost:5000](http://localhost:5000)

### Foundry Setup
1. Go to [ai.azure.com](https://ai.azure.com) → create project
2. Deploy `gpt-4.1-mini`
3. Enable Foundry IQ → upload 3 files from `/knowledge_base/`
4. Save as agent: `careeriq-agent`
5. Copy endpoint to `.env`

---

## 📁 Structure

```
careeriq-agent/
├── app.py                      # Flask app + input validation
├── agent_client.py             # 6-step pipeline + Verifier + Telemetry
├── requirements.txt
├── .env.example
├── knowledge_base/             # Foundry IQ knowledge docs (synthetic)
│   ├── skill_frameworks.md
│   ├── learning_resources.md
│   └── job_market_trends.md
├── templates/index.html        # UI with 6-step progress + telemetry tab
├── static/style.css
└── README.md
```

---

## 🏆 Hackathon

- **Event**: Microsoft Agents League Hackathon @ AI Skills Fest 2026
- **Track**: 🧠 Reasoning Agents (Microsoft Foundry)
- **IQ Layer**: Foundry IQ (hybrid retrieval + Azure AI Search)
- **Reasoning Pattern**: Planner → Executor → Critic/Verifier
- **Safety**: Input validation, injection detection, Responsible AI controls

---

*All demo data is entirely synthetic. CareerIQ is AI-generated guidance only, not professional career advice.*
