# 🧠 CareerIQ — AI Job-Skill Gap Analyzer

> **Microsoft Agents League Hackathon 2026 · Reasoning Agents Track**
> Microsoft Foundry · Foundry IQ · Verifier Agent · A-F Scoring · STAR Stories · Responsible AI

---

## ⚠️ Synthetic Data Disclaimer

**All data in this project is entirely synthetic and used for demonstration purposes only.**
No real PII, employee records, or confidential information is included.
All demo outputs are AI-generated and not professional career advice.

---

## 🎯 What It Does

Paste any job description + anonymized profile → CareerIQ reasons through **7 steps** to deliver:

- 🎓 **A-F Letter Grade** across 10 weighted dimensions
- 📊 **Radar Chart** — visual 10-dimension score breakdown
- 🎯 **Gap Analysis** — critical vs. negotiable skill gaps
- 📚 **Verified Learning Resources** — from Foundry IQ knowledge base
- 🎤 **STAR+R Interview Stories** — 3 ready-to-use stories
- ❓ **Likely Interview Questions** — 5 role-specific questions + tips
- 💰 **Salary Negotiation Tips** + negotiation script
- 🚀 **Apply Recommendation** — apply now / upskill first / skip
- 🔍 **Groundedness Score** — Verifier Agent checks every answer

---

## 🔄 7-Step Reasoning Pipeline

```
Step 1: PARSE        → Extract required skills from job description
Step 2: A-F SCORE    → Score candidate across 10 dimensions → letter grade
Step 3: RETRIEVE     → Foundry IQ searches curated knowledge base
Step 4: VERIFY       → Critic Agent checks groundedness (0-100%)
Step 5: STRATEGY     → Application strategy + salary negotiation tips
Step 6: INTERVIEW    → STAR stories + likely questions + negotiation script
Step 7: GENERATE     → Personalized 30/60/90 day action plan
```

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────┐
│         CareerIQ Web App (Flask)                 │
│   Input Validation · Injection Detection (422)   │
└──────────────────┬──────────────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────────────┐
│      7-Step Reasoning Pipeline (Python)          │
│  Parse→Score→Retrieve→Verify→Strategy→          │
│  Interview→Generate                              │
└──────┬──────────────┬────────────────────────────┘
       │              │
       ▼              ▼
┌──────────┐  ┌──────────────────────────────┐
│gpt-4.1-  │  │     Microsoft Foundry IQ     │
│  mini    │  │  skill_frameworks.md          │
│          │  │  learning_resources.md        │
└──────────┘  │  job_market_trends.md        │
              └──────────────┬───────────────┘
                             ▼
                  ┌─────────────────────┐
                  │   Azure AI Search   │
                  │  Hybrid Retrieval   │
                  └─────────────────────┘
```

---

## 💡 Microsoft IQ Integration

**Foundry IQ** powers Step 3 — hybrid knowledge retrieval:
- 3 synthetic knowledge docs uploaded to Azure AI Search
- Hybrid keyword + semantic ranking
- Cited, grounded answers per resource recommendation
- Verifier Agent scores groundedness 0-100%

---

## 🔐 Security & Responsible AI

| Control | Implementation |
|---------|---------------|
| Input validation | Length limits, empty check |
| Injection detection | 8 regex patterns, HTTP 422 on violation |
| Synthetic data only | No PII anywhere in codebase |
| AI disclaimer | In UI header, every report, strategy output |
| Verifier Agent | Groundedness score on every recommendation |

---

## 📊 Telemetry

Per-step timing, success rates, groundedness scores, and metadata — visible in the Telemetry tab.

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| Agent Platform | Microsoft Foundry |
| IQ Layer | Foundry IQ + Azure AI Search |
| LLM | gpt-4.1-mini |
| Reasoning Patterns | Planner → Executor → Critic/Verifier |
| Scoring | A-F across 10 weighted dimensions |
| Backend | Python 3.13 + Flask |
| Auth | Azure DefaultAzureCredential |
| Frontend | HTML/CSS/JS + Canvas radar chart |

---

## 🚀 Setup

```bash
git clone https://github.com/DarshanLingegowda/careeriq-agent.git
cd careeriq-agent
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env   # add your Foundry endpoint
az login
python app.py
```

Open [http://localhost:5000](http://localhost:5000)

### Foundry Setup
1. [ai.azure.com](https://ai.azure.com) → new project → deploy `gpt-4.1-mini`
2. Enable Foundry IQ → upload 3 files from `/knowledge_base/`
3. Save as agent: `careeriq-agent` → copy endpoint to `.env`

---

## 📁 Structure

```
careeriq-agent/
├── app.py                  # Flask + input validation
├── agent_client.py         # 7-step pipeline + Verifier + Telemetry
├── requirements.txt
├── .env.example
├── knowledge_base/         # Foundry IQ docs (synthetic)
│   ├── skill_frameworks.md
│   ├── learning_resources.md
│   └── job_market_trends.md
├── templates/index.html    # UI with radar chart + 7 tabs
└── static/style.css
```

---

## 🏆 Hackathon

- **Event**: Microsoft Agents League Hackathon @ AI Skills Fest 2026
- **Track**: 🧠 Reasoning Agents
- **IQ Layer**: Foundry IQ (hybrid retrieval)
- **Patterns**: Planner → Executor → Critic/Verifier
- **Author**: Darshan Linge Gowda

---

*All demo data is synthetic. CareerIQ is AI guidance only — not professional career advice.*
