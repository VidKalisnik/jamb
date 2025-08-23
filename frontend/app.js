const api = (path) => fetch(path).then((r) => r.json());

// keptCounts[v] = how many dice of face value v the user has chosen to keep (index 1..6)
let keptCounts = [0, 0, 0, 0, 0, 0, 0];
let lastState = null;
let lastAllowed = null;
let lastPreview = null;

// show non-modal error messages in a banner at the top of the page
function showError(msg, ttl = 5000) {
  if (!msg) return;
  let banner = document.getElementById("error-banner");
  if (!banner) {
    banner = document.createElement("div");
    banner.id = "error-banner";
    // minimal inline styling so no HTML change required
    banner.style.cssText = "position:fixed;top:0;left:0;right:0;padding:8px;background:#ffdddd;color:#900;text-align:center;z-index:1000;font-weight:600;";
    document.body.appendChild(banner);
  }
  // make banner visible and set message
  banner.style.display = "block";
  banner.textContent = msg;
  // clear any previous timeout
  if (banner._timeout) {
    clearTimeout(banner._timeout);
    banner._timeout = null;
  }
  // auto-hide after ttl ms — fully hide element (display:none)
  banner._timeout = setTimeout(() => {
    banner.textContent = "";
    banner.style.display = "none";
    banner._timeout = null;
  }, ttl);
}

function clearError() {
  const b = document.getElementById("error-banner");
  if (b) {
    if (b._timeout) {
      clearTimeout(b._timeout);
      b._timeout = null;
    }
    b.textContent = "";
    b.style.display = "none";
  }
}

// history now comes from backend action_history

// Compute concrete keep positions (boolean array) from current dice and keptCounts.
function computeKeepPositions(dice, keptCounts) {
  const counts = keptCounts.slice(); // copy so we don't mutate global
  return dice.map((v) => {
    if (!v) return false;
    if (counts[v] > 0) {
      counts[v]--;
      return true;
    }
    return false;
  });
}

async function reset() {
  await fetch("/api/reset", { method: "POST" });
  // clear value-based keeps as well
  keptCounts = [0, 0, 0, 0, 0, 0, 0];
  await refresh();
}

async function roll() {
  const res = await fetch("/api/roll", {
    method: "POST",
    headers: { "content-type": "application/json" },
    // translate kept value counts into concrete positions to send to backend
    body: JSON.stringify({ keep: computeKeepPositions(lastState ? lastState.dice : [], keptCounts) }),
  });
  const data = await res.json();
  // If backend reports an error, show it in the banner but still refresh so action_history (including invalid attempts) appears immediately
  if (data.error) {
    showError(data.error);
    await refresh();
    return;
  }
  // If backend accepted the request but marked it invalid, notify in-banner and refresh so history updates immediately
  if (data.info && data.info.invalid_action) {
    showError(`Invalid action: ${data.info.invalid_action}`);
    await refresh();
    return;
  }
  // keepCounts persist across rerolls (we remember values, not positions)
  await refresh();
}

function toggleKeep(i) {
  if (!lastState) return;
  const val = lastState.dice[i];
  if (!val) return;
  // determine whether this position is currently considered kept
  const positions = computeKeepPositions(lastState.dice, keptCounts);
  if (positions[i]) {
    // unkeep one instance of this value
    keptCounts[val] = Math.max(0, (keptCounts[val] || 0) - 1);
  } else {
    // keep one more instance of this value
    keptCounts[val] = (keptCounts[val] || 0) + 1;
  }
  renderDice(lastState);
}

function onSelectChoose(category) {
  fetch("/api/select", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ category }),
  })
    .then((r) => r.json())
    .then((data) => {
      if (data.error) showError(data.error);
      refresh();
    });
}

async function score(scorecard, category) {
  const res = await fetch("/api/score", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ scorecard, category }),
  });
  const data = await res.json();
  // If backend reports an error, show it in the banner and refresh so action_history (including invalid attempts) appears immediately
  if (data.error) {
    showError(data.error);
    await refresh();
    return;
  }

  // If backend accepted the request but marked it invalid (info.invalid_action), do not clear keeps
  if (data.info && data.info.invalid_action) {
    // show invalid reason non-modally
    showError(`Invalid action: ${data.info.invalid_action}`);
    await refresh();
    return;
  }

  // Clear any remembered value-based keeps when a score is applied successfully
  keptCounts = [0, 0, 0, 0, 0, 0, 0];
  clearError();
  await refresh();
}

async function fetchAllowed() {
  const resp = await api("/api/allowed");
  lastAllowed = resp;
}

async function fetchPreview() {
  const resp = await api("/api/preview");
  lastPreview = resp;
}

async function refresh() {
  const state = await api("/api/state");
  lastState = state;
  await fetchAllowed();
  await fetchPreview();
  // clear remembered value-keeps at the start of a new turn (roll_count 0)
  if (state && state.roll_count === 0) {
    keptCounts = [0, 0, 0, 0, 0, 0, 0];
  }
  render(state);
}

// Hard-coded category order matching game/categories.py
const CATEGORY_ORDER = [
  "ones",
  "twos",
  "threes",
  "fours",
  "fives",
  "sixes",
  "max",
  "min",
  "triple",
  "full_house",
  "ladder",
  "poker",
  "jamb",
];

// Fixed scorecard display order: up, down, free, choose
const SCORECARD_ORDER = ["down", "up", "free", "choose"];

function renderDice(state) {
  const diceDiv = document.getElementById("dice");
  diceDiv.innerHTML = "";
  if (!state) return;
  // compute which positions should be shown as kept based on value counts
  const positionsKept = computeKeepPositions(state.dice, keptCounts);
  state.dice.forEach((v, i) => {
    const d = document.createElement("div");
    d.className = "die" + (positionsKept[i] ? " kept" : "");
    d.textContent = v || "-";
    d.onclick = () => toggleKeep(i);
    diceDiv.appendChild(d);
  });
  document.getElementById("roll-count").textContent = "Roll: " + state.roll_count;
}

function renderScorecards(state) {
  const scDiv = document.getElementById("scorecards");
  scDiv.innerHTML = "";
  const allowed = lastAllowed || {};

  // clear per-scorecard totals container
  const totalsDiv = document.getElementById("scorecard-totals");
  totalsDiv.innerHTML = "";

  // set total score at top if backend provides total (or compute)
  const totalScoreEl = document.getElementById("total-score");
  let totalScore = null;
  if (state.scorecards) {
    // compute total by summing each scorecard's sum1/2/3 when present
    totalScore = 0;
    for (const name of Object.keys(state.scorecards)) {
      const sc = state.scorecards[name];
      const s1 = sc.sum1 || 0;
      const s2 = sc.sum2 || 0;
      const s3 = sc.sum3 || 0;
      totalScore += s1 + s2 + s3;
    }
  }
  totalScoreEl.textContent = `Total: ${totalScore !== null ? totalScore : 0}`;

  // (sums are provided by the backend on each scorecard as sc.sum1 / sc.sum2 / sc.sum3)

  // Render in fixed order
  for (const name of SCORECARD_ORDER) {
    const sc = state.scorecards[name];
    if (!sc) continue;

    const el = document.createElement("div");
    el.className = "scorecard";
    const title = document.createElement("div");
    title.className = "title";
    title.textContent = name.toUpperCase();
    el.appendChild(title);

    // Always show all categories in the fixed order; use allowed to determine clickability
    const categoriesToRender = CATEGORY_ORDER.slice();

    if (categoriesToRender.length === 0) {
      const note = document.createElement("div");
      note.textContent = state.roll_count > 1 ? "No categories available to score now" : "No categories";
      note.style.fontStyle = "italic";
      el.appendChild(note);
    }

    // read sums provided by the backend (may be null/undefined if not present)
    const sum1 = sc.sum1;
    const sum2 = sc.sum2;
    const sum3 = sc.sum3;

    for (const cat of categoriesToRender) {
      const obj = sc[cat];
      const row = document.createElement("div");
      // mark clickable if allowed now
      const allowedFor = lastAllowed && lastAllowed[name] ? lastAllowed[name] : [];
      const allowedNow = allowedFor.includes(cat);
      const classes = ["score"];
      if (allowedNow) classes.push("clickable");
      else classes.push("disabled");
      if (obj !== null) classes.push("scored");
      // highlight chosen category in choose scorecard
      const chosen = lastState && lastState.chosen && lastState.chosen[name];
      if (chosen && chosen === cat) classes.push("chosen");
      row.className = classes.join(" ");
      const n = document.createElement("div");
      n.className = "name";
      n.textContent = cat;
      const v = document.createElement("div");
      v.className = "val";
      // Always show stored score if present. For unscored categories, show preview in parentheses if available.
      const previewVal = lastPreview && lastPreview[name] ? lastPreview[name][cat] : null;
      if (obj === null) {
        // Only show preview if this category is allowed right now; otherwise show '-'
        v.textContent = allowedNow && previewVal !== null ? `(${previewVal})` : "-";
      } else {
        v.textContent = obj;
      }

      row.appendChild(n);
      row.appendChild(v);

      // Always allow attempting to score unscored categories — frontend will send the action regardless
      row.onclick = () => score(name, cat);
      if (!allowedNow) {
        // visually mark as an attempted-but-not-allowed action
        row.className = classes.join(" ") + " attempted";
      }

      // For choose scorecard during first roll show a small choose button next to each category
      if (name === "choose" && lastState && (lastState.roll_count === 1 || devMode) && obj === null) {
        const chooseBtn = document.createElement("button");
        chooseBtn.className = "choose-btn";
        chooseBtn.textContent = "Choose";
        chooseBtn.onclick = (e) => {
          e.stopPropagation();
          onSelectChoose(cat);
        };
        n.appendChild(chooseBtn);
      }

      el.appendChild(row);

      // insert sum1 after sixes
      if (cat === "sixes") {
        const sumRow = document.createElement("div");
        sumRow.className = "score sum-row";
        const n2 = document.createElement("div");
        n2.className = "name";
        n2.textContent = "Σ";
        const v2 = document.createElement("div");
        v2.className = "val";
        v2.textContent = sum1 !== null && sum1 !== undefined ? `${sum1}` : "-";
        sumRow.appendChild(n2);
        sumRow.appendChild(v2);
        el.appendChild(sumRow);
      }

      // insert sum2 after min
      if (cat === "min") {
        const sumRow = document.createElement("div");
        sumRow.className = "score sum-row";
        const n2 = document.createElement("div");
        n2.className = "name";
        n2.textContent = "Σ";
        const v2 = document.createElement("div");
        v2.className = "val";
        v2.textContent = sum2 !== null && sum2 !== undefined ? `${sum2}` : "-";
        sumRow.appendChild(n2);
        sumRow.appendChild(v2);
        el.appendChild(sumRow);
      }
    }

    // append sum3 at bottom of the scorecard
    const totalRow = document.createElement("div");
    totalRow.className = "score total-row";
    const tn = document.createElement("div");
    tn.className = "name";
    tn.textContent = "Σ";
    const tv = document.createElement("div");
    tv.className = "val";
    tv.textContent = sum3 !== null && sum3 !== undefined ? `${sum3}` : "-";
    totalRow.appendChild(tn);
    totalRow.appendChild(tv);
    el.appendChild(totalRow);

    scDiv.appendChild(el);
  }

  // populate per-scorecard totals in same fixed order
  for (const name of SCORECARD_ORDER) {
    const sc = state.scorecards[name];
    if (!sc) continue;
    const box = document.createElement("div");
    box.className = "scorecard-total";
    const s1 = sc.sum1 || 0;
    const s2 = sc.sum2 || 0;
    const s3 = sc.sum3 || 0;
    box.textContent = name.toUpperCase() + ": " + (s1 + s2 + s3);
    totalsDiv.appendChild(box);
  }

  // render action history below (coming from backend)
  const historyDiv = document.getElementById("history-list");
  historyDiv.innerHTML = "";
  const history = state.action_history || [];
  if (history.length === 0) {
    historyDiv.textContent = "No actions yet";
  } else {
    const ul = document.createElement("ul");
    for (const item of history.slice().reverse()) {
      const li = document.createElement("li");
      const date = new Date(item.when || Date.now()).toLocaleTimeString();
      // show both int action and decoded components
      const comp = item.components || {};
      li.textContent = `${date} — action ${item.action}: type=${comp.action_type}, dice=[${(comp.dice_keep || []).join(
        ","
      )}], sc=${comp.scorecard_idx}, cat=${comp.category_idx}`;
      if (item.info && item.info.invalid_action) {
        li.textContent += ` — INVALID: ${item.info.invalid_action}`;
      } else if (item.reward !== undefined) {
        li.textContent += ` — reward=${item.reward}`;
      }
      ul.appendChild(li);
    }
    historyDiv.appendChild(ul);
  }

  // show observation JSON
  const obsEl = document.getElementById("obs-json");
  obsEl.textContent = formatObservation(state.observation);
}

function render(state) {
  renderDice(state);
  renderScorecards(state);
}

document.getElementById("reset").onclick = reset;
document.getElementById("roll").onclick = roll;

let devMode = false;

// wire dev toggle after DOM ready
window.addEventListener("load", () => {
  const devBtn = document.getElementById("dev-toggle");
  if (devBtn) {
    devBtn.onclick = () => {
      devMode = !devMode;
      devBtn.textContent = devMode ? "Dev: ON" : "Dev: OFF";
      // re-render to show clickable states if necessary
      render(lastState);
    };
  }
});

refresh();

function formatObservation(obs) {
  if (!obs) return "-";
  // Handle known keys: dice_count (1D), roll_count (scalar), scorecards (2D), choose_locked
  const parts = [];
  if (obs.choose_locked !== undefined) parts.push(`choose_locked: ${obs.choose_locked}`);
  if (obs.dice_count !== undefined) parts.push(`dice_count: ${JSON.stringify(obs.dice_count)}`);
  if (obs.roll_count !== undefined) parts.push(`roll_count: ${obs.roll_count}`);
  if (obs.scorecards !== undefined) {
    // scorecards may be a 2D array; render each row inline on its own line for readability
    try {
      const rows = obs.scorecards.map((r) => JSON.stringify(r));
      parts.push(`scorecards:`);
      for (const row of rows) {
        parts.push(`  ${row}`);
      }
    } catch (e) {
      parts.push(`scorecards: ${JSON.stringify(obs.scorecards)}`);
    }
  }
  return parts.join("\n");
}
