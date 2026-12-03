/**
 * Neural Job-Candidate Matching Engine Client Application
 */

const API_BASE = window.location.origin;

// Tab Navigation
function switchTab(tabId) {
  document.querySelectorAll(".tab-pane").forEach(el => el.classList.remove("active"));
  document.querySelectorAll(".nav-tab").forEach(el => el.classList.remove("active"));

  const targetPane = document.getElementById(`tab-${tabId}`);
  const targetBtn = document.getElementById(`tab-${tabId}-btn`);

  if (targetPane) targetPane.classList.add("active");
  if (targetBtn) targetBtn.classList.add("active");

  if (tabId === "feed") {
    fetchPersonalizedFeed();
  }
}

// Preset Loader
const PRESETS = {
  stretch: {
    // Grandmaster Section 31 Benchmark: Candidate Python/SQL/FastAPI/Docker vs Cloud Backend (AWS/K8s gap)
    cand: {
      title: "Backend Developer",
      skills: "Python, SQL, FastAPI, Docker",
      exp: 2.5,
      edu: "B.S. in Computer Science",
      summary: "Backend developer with 2.5 years of experience building scalable REST APIs and data pipelines using Python, FastAPI, SQL, and Docker containerization."
    },
    job: {
      title: "Cloud Backend Engineer",
      reqSkills: "Python, FastAPI, AWS, Docker, Kubernetes",
      prefSkills: "SQL, Microservices",
      exp: 3.0,
      summary: "Join our cloud infrastructure team to build high-concurrency microservices in Python and deploy distributed services on AWS and Kubernetes."
    }
  },
  safe: {
    cand: {
      title: "Backend Developer",
      skills: "Python, SQL, FastAPI, Docker",
      exp: 2.5,
      edu: "B.S. in Computer Science",
      summary: "Backend developer with 2.5 years of experience building scalable REST APIs and data pipelines using Python, FastAPI, SQL, and Docker containerization."
    },
    job: {
      title: "Backend Developer",
      reqSkills: "Python, FastAPI, SQL, Docker",
      prefSkills: "PostgreSQL, REST APIs",
      exp: 2.0,
      summary: "We are seeking a Backend Developer to build scalable REST web services using Python, FastAPI, and Docker containerization."
    }
  },
  hard_neg: {
    cand: {
      title: "Backend Developer",
      skills: "Python, SQL, FastAPI, Docker",
      exp: 2.5,
      edu: "B.S. in Computer Science",
      summary: "Backend developer with 2.5 years of experience building scalable REST APIs and data pipelines using Python, FastAPI, SQL, and Docker containerization."
    },
    job: {
      title: "Data Scientist (Quant)",
      reqSkills: "Python, Machine Learning, SQL, R, Statistics",
      prefSkills: "Tableau, Econometrics",
      exp: 3.0,
      summary: "Develop econometric forecasting and statistical machine learning models using Python, R, and Tableau for financial risk analysis."
    }
  }
};

function loadBenchmarkCase(type) {
  const p = PRESETS[type];
  if (!p) return;

  document.getElementById("cand-title").value = p.cand.title;
  document.getElementById("cand-skills").value = p.cand.skills;
  document.getElementById("cand-exp").value = p.cand.exp;
  document.getElementById("cand-edu").value = p.cand.edu;
  document.getElementById("cand-summary").value = p.cand.summary;

  document.getElementById("job-title").value = p.job.title;
  document.getElementById("job-req-skills").value = p.job.reqSkills;
  document.getElementById("job-pref-skills").value = p.job.prefSkills;
  document.getElementById("job-exp").value = p.job.exp;
  document.getElementById("job-summary").value = p.job.summary;

  executeMatch();
}

// Execute Neural Semantic Match
async function executeMatch() {
  const btn = document.getElementById("run-match-btn");
  btn.disabled = true;
  btn.innerHTML = `<span>Computing Neural Embeddings & Multi-Modal Fusion...</span>`;

  const candSkills = document.getElementById("cand-skills").value
    .split(",")
    .map(s => s.trim())
    .filter(Boolean);

  const jobReqSkills = document.getElementById("job-req-skills").value
    .split(",")
    .map(s => s.trim())
    .filter(Boolean);

  const jobPrefSkills = document.getElementById("job-pref-skills").value
    .split(",")
    .map(s => s.trim())
    .filter(Boolean);

  const candTitle = document.getElementById("cand-title").value.trim();
  const candExp = parseFloat(document.getElementById("cand-exp").value) || 0;
  const candEdu = document.getElementById("cand-edu").value.trim();
  const candSummary = document.getElementById("cand-summary").value.trim();

  const jobTitle = document.getElementById("job-title").value.trim();
  const jobExp = parseFloat(document.getElementById("job-exp").value) || 0;
  const jobSummary = document.getElementById("job-summary").value.trim();

  const payload = {
    candidate: {
      candidate_id: "interactive_cand_01",
      summary: candSummary,
      skills: candSkills,
      experience: [
        { role: candTitle, years: candExp, description: candSummary }
      ],
      education: [{ degree: candEdu, field: "Technology" }],
      projects: [{ name: "Production Project", description: "Applied core skills" }],
      job_titles: [candTitle],
      years_of_experience: candExp,
      target_roles: [candTitle]
    },
    job: {
      job_id: "interactive_job_01",
      title: jobTitle,
      company: "Apex Enterprise",
      summary: jobSummary,
      responsibilities: [jobSummary],
      required_skills: jobReqSkills,
      preferred_skills: jobPrefSkills,
      education: "Bachelor's Degree",
      experience_required: jobExp,
      location: "San Francisco / Remote",
      employment_type: "Full-time",
      industry: "Technology"
    }
  };

  try {
    const res = await fetch(`${API_BASE}/api/match`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });

    if (!res.ok) {
      throw new Error(`API error ${res.status}: ${await res.text()}`);
    }

    const data = await res.json();
    renderMatchResult(data);
  } catch (err) {
    alert(`Matching execution error: ${err.message}`);
  } finally {
    btn.disabled = false;
    btn.innerHTML = `
      <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
        <polygon points="5 3 19 12 5 21 5 3"></polygon>
      </svg>
      <span>Run Neural Semantic Match</span>
    `;
  }
}

// Render Results
function renderMatchResult(data) {
  const container = document.getElementById("match-results-container");
  container.classList.remove("hidden");

  // Animate Dial
  const score = data.match_score;
  document.getElementById("res-score").textContent = score;

  const gauge = document.getElementById("gauge-fill");
  const circumference = 2 * Math.PI * 42; // ~263.89
  const offset = circumference - (score / 100) * circumference;
  gauge.style.strokeDasharray = `${circumference}`;
  gauge.style.strokeDashoffset = `${offset}`;

  // Gauge color by score
  if (score >= 75) gauge.style.stroke = "var(--status-safe)";
  else if (score >= 50) gauge.style.stroke = "var(--status-stretch)";
  else if (score >= 30) gauge.style.stroke = "var(--status-reach)";
  else gauge.style.stroke = "var(--status-poor)";

  // Fit Badge
  const badge = document.getElementById("res-fit-badge");
  badge.textContent = data.fit_class;
  badge.className = "fit-badge " + data.fit_class.toLowerCase().replace(" fit", "");

  document.getElementById("res-confidence").textContent = `${Math.round(data.confidence * 100)}%`;
  document.getElementById("res-disclaimer").textContent = data.disclaimer;

  // Meters
  const rolePercent = Math.min(100, Math.round(data.role_score * 100));
  const expPercent = Math.min(100, Math.round(data.experience_score * 100));

  document.getElementById("meter-role").style.width = `${rolePercent}%`;
  document.getElementById("val-role").textContent = data.role_alignment;

  document.getElementById("meter-exp").style.width = `${expPercent}%`;
  document.getElementById("val-exp").textContent = data.experience_alignment;

  // Skill Chips
  const matchedChips = document.getElementById("res-matched-chips");
  matchedChips.innerHTML = "";
  if (data.matched_skills && data.matched_skills.length > 0) {
    data.matched_skills.forEach(s => {
      const chip = document.createElement("span");
      chip.className = "chip matched";
      chip.textContent = `✓ ${s}`;
      matchedChips.appendChild(chip);
    });
  } else {
    matchedChips.innerHTML = `<span style="color: var(--text-dim); font-size: 0.8rem;">None detected</span>`;
  }

  const missingChips = document.getElementById("res-missing-chips");
  missingChips.innerHTML = "";
  if (data.missing_skills && data.missing_skills.length > 0) {
    data.missing_skills.forEach(s => {
      const chip = document.createElement("span");
      chip.className = "chip missing";
      chip.textContent = `✗ ${s}`;
      missingChips.appendChild(chip);
    });
  } else {
    missingChips.innerHTML = `<span style="color: var(--status-safe); font-size: 0.8rem;">No critical gaps</span>`;
  }

  // Explanation Narrative
  document.getElementById("res-explanation").textContent = data.explanation;

  // Smooth scroll into results
  container.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

// Tab 2: Fetch Personalized Feed
async function fetchPersonalizedFeed() {
  const candId = document.getElementById("feed-candidate-select").value;
  const grid = document.getElementById("feed-grid");
  grid.innerHTML = `<div style="color: var(--text-muted); padding: 40px; text-align: center;">Executing Stage A (FAISS Retrieval) & Stage B (Neural Reranking)...</div>`;

  try {
    const res = await fetch(`${API_BASE}/api/recommendations/${candId}?top_k=9`);
    if (!res.ok) throw new Error(await res.text());

    const data = await res.json();
    grid.innerHTML = "";

    if (!data.recommendations || data.recommendations.length === 0) {
      grid.innerHTML = `<div style="color: var(--text-muted);">No recommendations retrieved.</div>`;
      return;
    }

    data.recommendations.forEach((job, idx) => {
      const card = document.createElement("div");
      card.className = "job-card";

      const fitClassClean = job.fit_class.toLowerCase().replace(" fit", "");
      let colorVar = "var(--status-safe)";
      if (job.match_score < 75) colorVar = "var(--status-stretch)";
      if (job.match_score < 50) colorVar = "var(--status-reach)";
      if (job.match_score < 30) colorVar = "var(--status-poor)";

      card.innerHTML = `
        <div>
          <div class="job-card-top">
            <div>
              <div class="job-title">${idx + 1}. ${job.title}</div>
              <div class="job-company">${job.company} • ${job.location || 'Remote'}</div>
            </div>
            <div class="job-score-badge" style="color: ${colorVar}">${job.match_score}%</div>
          </div>
          <div style="margin-bottom: 10px;">
            <span class="fit-badge ${fitClassClean}" style="font-size: 0.72rem; padding: 3px 10px;">${job.fit_class}</span>
          </div>
          <p class="job-explanation-snippet">${job.explanation}</p>
        </div>
        <div style="border-top: 1px solid var(--border-glass); padding-top: 12px; display: flex; justify-content: space-between; align-items: center;">
          <span style="font-size: 0.78rem; font-family: var(--font-mono); color: var(--text-dim);">FAISS Cosine: ${job.vector_cosine_similarity}</span>
          <button class="preset-btn" onclick="quickApply('${candId}', '${job.job_id}')">Apply & Log</button>
        </div>
      `;
      grid.appendChild(card);
    });
  } catch (err) {
    grid.innerHTML = `<div style="color: var(--status-poor); padding: 20px;">Error loading feed: ${err.message}</div>`;
  }
}

// Quick apply shortcut from feed
async function quickApply(candId, jobId) {
  try {
    await fetch(`${API_BASE}/api/feedback`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        candidate_id: candId,
        job_id: jobId,
        interaction_type: "applied",
        notes: "Applied via personalized recommendation card"
      })
    });
    alert(`Feedback logged: Candidate '${candId}' applied to Job '${jobId}'. Telemetry recorded in data/feedback/interactions.jsonl.`);
  } catch (err) {
    alert(`Feedback failed: ${err.message}`);
  }
}

// Tab 4: Submit Feedback
async function submitFeedback() {
  const candId = document.getElementById("fb-candidate-id").value.trim();
  const jobId = document.getElementById("fb-job-id").value.trim();
  const action = document.getElementById("fb-action").value;
  const notes = document.getElementById("fb-notes").value.trim();
  const statusEl = document.getElementById("fb-status");

  try {
    const res = await fetch(`${API_BASE}/api/feedback`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        candidate_id: candId,
        job_id: jobId,
        interaction_type: action,
        notes: notes
      })
    });

    const data = await res.json();
    statusEl.className = "status-msg success";
    statusEl.textContent = `Success: ${data.message} (${data.logged_at})`;
  } catch (err) {
    statusEl.className = "status-msg";
    statusEl.style.color = "var(--status-poor)";
    statusEl.textContent = `Error submitting telemetry: ${err.message}`;
  }
}

// Auto-run Grandmaster case on initial page load
window.addEventListener("DOMContentLoaded", () => {
  loadBenchmarkCase("stretch");
});
