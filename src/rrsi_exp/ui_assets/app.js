/* ==========================================================================
   RRSI Trajectory & Telemetry Inspector — Frontend Logic (`app.js`)
   Supports:
     1. Dark Mode + Light Mode (persisted in localStorage)
     2. Collapsible Left Sidebar (`Sidebar` button + `[` shortcut)
     3. Turn-Origin Segmented Context Bar (`T1..Tk`) + inline `Growth Story` toggle
     4. Live Real-Time Turn Streaming (`Live: Auto (2s)` + `Follow Latest`)
     5. Contextual `Post-Rollout Verifier & Editable Loci` ONLY on final Verifier step
     6. Working `Collapse All` / `Fold History` / `Expand All` + chevrons & previews
   ========================================================================== */

(function () {
  "use strict";

  const POLL_INTERVAL_MS = 2000;
  const CONTEXT_WINDOW_LIMIT = 128000;

  const state = {
    theme: document.documentElement.getAttribute("data-theme") || "light",
    sidebarCollapsed: false,
    experiments: [],
    selectedExperimentName: "",
    experimentDetail: null,
    trialFilter: "all", // "all" | "running" | "pass" | "fail" | "gate"
    trialSearch: "",
    selectedTrialId: "",
    trajectoryPayload: null,
    selectedStepIndex: 0, // 0..N-1 = Turn 1..N, N = Post-Rollout Verifier
    activeView: "trajectory", // "trajectory" | "rounds" | "calls" | "keys"
    activeDetailTab: "context", // "context" | "action" | "terminal"
    showGrowthStory: false, // toggled via `#growth-story-btn` in the Context Bar
    contextMode: "full", // "full" | "delta"
    contextSearch: "",
    collapsedMsgMap: Object.create(null), // key `${trialId}:${stepIdx}` -> Set<number>
    collapsedCohorts: new Set(), // key `${expName}:${cohort}` -> collapsed in sidebar
    collapsedRounds: new Set(), // key `${expName}:${roundDir}` -> collapsed in Rounds & Diffs
    initializedRoundDefaultsForExp: new Set(),
    auditLedgerCollapsed: false,
    collapsedSlots: new Set(), // key `${expName}:${roundDir}:${slotName}` -> collapsed slot
    collapsedDiffs: new Set(), // key `${expName}:${roundDir}:${slotName}` -> collapsed diff block
    expandedDrawers: new Set(), // key `${expName}:${drawerId}` -> expanded RRSI turn drawer
    expandedMetaCalls: new Set(), // key `${expName}:${callTag}:${idx}` -> expanded in RRSI Calls view
    metaRoleFilter: "all", // "all" | "propose" | "critic" | "analyze" | "summarize"
    lastRoundsSig: "",
    lastCallsSig: "",
    lastKeysSig: "",
    autoPollTimer: null,
    userPausedLive: false,
    followLatestTurn: true,
    isPollingInFlight: false,
  };

  try {
    state.sidebarCollapsed =
      localStorage.getItem("rrsi_ui_sidebar_collapsed") === "1";
    const savedCohorts = JSON.parse(
      localStorage.getItem("rrsi_ui_collapsed_cohorts") || "[]"
    );
    if (Array.isArray(savedCohorts)) {
      savedCohorts.forEach((k) => state.collapsedCohorts.add(String(k)));
    }
    const savedRounds = JSON.parse(
      localStorage.getItem("rrsi_ui_collapsed_rounds") || "[]"
    );
    if (Array.isArray(savedRounds)) {
      savedRounds.forEach((k) => {
        const s = String(k);
        state.collapsedRounds.add(s);
        const expPrefix = s.split(":")[0];
        if (expPrefix) state.initializedRoundDefaultsForExp.add(expPrefix);
      });
    }
  } catch (_) {}

  function cohortCollapseKey(cohort) {
    return `${state.selectedExperimentName || "_"}:${cohort}`;
  }

  function isCohortCollapsed(cohort) {
    return state.collapsedCohorts.has(cohortCollapseKey(cohort));
  }

  function toggleCohortCollapsed(cohort, groupEl, btnEl) {
    const key = cohortCollapseKey(cohort);
    const nowCollapsed = !state.collapsedCohorts.has(key);
    if (nowCollapsed) {
      state.collapsedCohorts.add(key);
    } else {
      state.collapsedCohorts.delete(key);
    }
    try {
      localStorage.setItem(
        "rrsi_ui_collapsed_cohorts",
        JSON.stringify(Array.from(state.collapsedCohorts))
      );
    } catch (_) {}
    if (groupEl) {
      groupEl.classList.toggle("collapsed", nowCollapsed);
    }
    if (btnEl) {
      btnEl.setAttribute("aria-expanded", String(!nowCollapsed));
    }
  }

  const dom = {
    sidebarToggleBtn: document.getElementById("sidebar-toggle-btn"),
    sidebarToggleLabel: document.getElementById("sidebar-toggle-label"),
    themeToggleBtn: document.getElementById("theme-toggle-btn"),
    themeToggleLabel: document.getElementById("theme-toggle-label"),
    expSelect: document.getElementById("experiment-select"),
    refreshBtn: document.getElementById("refresh-btn"),
    autoPollBtn: document.getElementById("auto-poll-btn"),
    livePollDot: document.getElementById("live-poll-dot"),
    autoPollLabel: document.getElementById("auto-poll-label"),
    followLatestBtn: document.getElementById("follow-latest-btn"),
    importBtn: document.getElementById("import-json-btn"),
    importInput: document.getElementById("import-file-input"),
    harnessLabel: document.getElementById("active-harness-label"),
    workspace: document.getElementById("main-workspace"),
    sidebar: document.getElementById("trial-sidebar"),
    trialSearch: document.getElementById("trial-search-input"),
    trialList: document.getElementById("trial-list"),
    trajectoryStage: document.getElementById("trajectory-stage"),
    roundsStage: document.getElementById("rounds-stage"),
    callsStage: document.getElementById("calls-stage"),
    keysStage: document.getElementById("keys-stage"),
    emptyState: document.getElementById("empty-trajectory-state"),
    ribbon: document.getElementById("telemetry-ribbon"),
    headlineLeft: document.getElementById("trial-headline-left"),
    kpiStrip: document.getElementById("trial-kpi-strip"),
    turnDistCard: document.getElementById("turn-dist-card"),
    inspectorBody: document.getElementById("inspector-body"),
    timelineCol: document.getElementById("timeline-column"),
    turnDetailTabs: document.getElementById("turn-detail-tabs"),
    growthStoryHeading: document.getElementById("growth-story-heading"),
    verifierDetailHeading: document.getElementById("verifier-detail-heading"),
    detailScroll: document.getElementById("detail-scroll-area"),
    roundsScroll: document.getElementById("rounds-scroll-area"),
    callsScroll: document.getElementById("calls-scroll-area"),
    keysScroll: document.getElementById("keys-scroll-area"),
    prevStepBtn: document.getElementById("prev-step-btn"),
    nextStepBtn: document.getElementById("next-step-btn"),
  };

  /* ------------------------------------------------------------------------
     Theme & Sidebar Chrome Helpers
     ------------------------------------------------------------------------ */

  function applyTheme(nextTheme) {
    state.theme = nextTheme === "dark" ? "dark" : "light";
    document.documentElement.setAttribute("data-theme", state.theme);
    try {
      localStorage.setItem("rrsi_ui_theme", state.theme);
    } catch (_) {}
    if (dom.themeToggleLabel) {
      dom.themeToggleLabel.textContent =
        state.theme === "dark" ? "Light Mode" : "Dark Mode";
    }
    if (dom.themeToggleBtn) {
      dom.themeToggleBtn.classList.toggle("btn-active", state.theme === "dark");
      dom.themeToggleBtn.title =
        state.theme === "dark"
          ? "Switch to Light Mode"
          : "Switch to Dark Mode";
    }
  }

  function applySidebarState() {
    const isTraj = state.activeView === "trajectory";
    dom.sidebar.classList.toggle("hidden", !isTraj || state.sidebarCollapsed);
    dom.workspace.classList.toggle("full-width-mode", !isTraj);
    dom.workspace.classList.toggle(
      "sidebar-collapsed",
      isTraj && state.sidebarCollapsed
    );
    if (dom.sidebarToggleBtn) {
      dom.sidebarToggleBtn.disabled = !isTraj;
      dom.sidebarToggleBtn.setAttribute(
        "aria-expanded",
        String(isTraj && !state.sidebarCollapsed)
      );
      dom.sidebarToggleBtn.classList.toggle(
        "btn-active",
        isTraj && !state.sidebarCollapsed
      );
      dom.sidebarToggleBtn.title = state.sidebarCollapsed
        ? "Show Sidebar (Shortcut: [)"
        : "Hide Sidebar (Shortcut: [)";
    }
    if (dom.sidebarToggleLabel) {
      dom.sidebarToggleLabel.textContent = state.sidebarCollapsed
        ? "Open Sidebar"
        : "Hide Sidebar";
    }
  }

  function toggleSidebar() {
    if (state.activeView !== "trajectory") return;
    state.sidebarCollapsed = !state.sidebarCollapsed;
    try {
      localStorage.setItem(
        "rrsi_ui_sidebar_collapsed",
        state.sidebarCollapsed ? "1" : "0"
      );
    } catch (_) {}
    applySidebarState();
  }

  /* ------------------------------------------------------------------------
     Live Auto-Polling Controls
     ------------------------------------------------------------------------ */

  function isTrialActiveStatus(st) {
    return st === "running" || st === "verifying";
  }

  function startAutoPoll() {
    if (state.autoPollTimer) return;
    state.autoPollTimer = setInterval(async () => {
      if (state.isPollingInFlight) return;
      state.isPollingInFlight = true;
      try {
        await loadExperimentsList(true, true);
      } finally {
        state.isPollingInFlight = false;
      }
    }, POLL_INTERVAL_MS);
    syncLiveButtons();
  }

  function stopAutoPoll() {
    if (state.autoPollTimer) {
      clearInterval(state.autoPollTimer);
      state.autoPollTimer = null;
    }
    syncLiveButtons();
  }

  function syncLiveButtons() {
    const traj =
      state.trajectoryPayload && state.trajectoryPayload.trajectory
        ? state.trajectoryPayload.trajectory
        : null;
    const activeRun =
      (traj && isTrialActiveStatus(traj.status)) ||
      state.experiments.some((e) => Number(e.running_trials || 0) > 0);

    const pollingOn = Boolean(state.autoPollTimer);
    if (dom.autoPollBtn) {
      dom.autoPollBtn.classList.toggle("btn-active", pollingOn);
    }
    if (dom.livePollDot) {
      dom.livePollDot.classList.toggle("active", pollingOn && !activeRun);
      dom.livePollDot.classList.toggle("running", pollingOn && activeRun);
    }
    if (dom.autoPollLabel) {
      dom.autoPollLabel.textContent = pollingOn
        ? activeRun
          ? "Live: Streaming (2s)"
          : "Live: Auto (2s)"
        : "Live: Off";
    }

    if (dom.followLatestBtn) {
      const showFollow = Boolean(traj && isTrialActiveStatus(traj.status));
      dom.followLatestBtn.classList.toggle("hidden", !showFollow);
      dom.followLatestBtn.classList.toggle("btn-active", state.followLatestTurn);
      dom.followLatestBtn.textContent = state.followLatestTurn
        ? "Follow Latest: On"
        : "Follow Latest: Paused";
    }
  }

  /* ------------------------------------------------------------------------
     Formatting & Escaping Helpers
     ------------------------------------------------------------------------ */

  function escapeHtml(raw) {
    const str = raw == null ? "" : String(raw);
    return str
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function highlightText(raw, needle) {
    const safe = escapeHtml(raw);
    if (!needle || !needle.trim()) return safe;
    const escapedNeedle = needle
      .trim()
      .replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    try {
      const re = new RegExp(`(${escapedNeedle})`, "gi");
      return safe.replace(re, '<mark class="ctx-hit">$1</mark>');
    } catch (_) {
      return safe;
    }
  }

  function fmtInt(n) {
    return Number(n || 0).toLocaleString();
  }

  function fmtSec(s) {
    const val = Number(s || 0);
    if (!val) return "—";
    return val >= 60
      ? `${Math.floor(val / 60)}m ${(val % 60).toFixed(0)}s`
      : `${val.toFixed(1)}s`;
  }

  function oneLineSnippet(text, maxLen = 96) {
    const clean = String(text || "").replace(/\s+/g, " ").trim();
    if (!clean) return "(empty)";
    return clean.length > maxLen ? clean.slice(0, maxLen) + "…" : clean;
  }

  function fmtKeystrokes(rawKeys) {
    const s = String(rawKeys == null ? "" : rawKeys);
    if (!s) return '<span style="opacity:0.55">(no keystrokes — wait/poll)</span>';
    return escapeHtml(s)
      .replace(/\r\n|\n/g, '<span class="keystroke-token">&crarr;</span>\n')
      .replace(/\t/g, '<span class="keystroke-token">TAB</span>')
      .replace(/C-c/g, '<span class="keystroke-token">Ctrl+C</span>')
      .replace(/C-d/g, '<span class="keystroke-token">Ctrl+D</span>');
  }

  function renderUnifiedDiffHtml(patchText) {
    if (!patchText || !patchText.trim()) {
      return '<div class="prose-box">No diff lines recorded.</div>';
    }
    const lines = String(patchText).split("\n");
    const rows = lines.map((ln) => {
      let cls = "diff-line";
      if (ln.startsWith("@@")) cls += " diff-hunk";
      else if (ln.startsWith("+") && !ln.startsWith("+++")) cls += " diff-add";
      else if (ln.startsWith("-") && !ln.startsWith("---")) cls += " diff-del";
      return `<div class="${cls}">${escapeHtml(ln) || " "}</div>`;
    });
    return `<div class="diff-viewer">${rows.join("")}</div>`;
  }

  /* ------------------------------------------------------------------------
     Context Reconstruction & Per-Turn Fold State
     ------------------------------------------------------------------------ */

  function getCollapsedSetForTurn(stepIdx, messages) {
    const key = `${state.selectedTrialId || "local"}:${stepIdx}`;
    if (!state.collapsedMsgMap[key]) {
      const initial = new Set();
      // For long histories (> 8 messages), fold older middle turns initially while keeping #0 and newest 3 open
      if (messages.length > 8) {
        for (let i = 1; i < messages.length - 3; i++) {
          initial.add(messages[i].index != null ? messages[i].index : i);
        }
      }
      state.collapsedMsgMap[key] = initial;
    }
    return state.collapsedMsgMap[key];
  }

  function resolveStepTelemetry(traj, stepIdx) {
    const steps = traj.steps || [];
    const step = steps[stepIdx];
    if (!step) return null;

    const allCalls = traj.llm_calls || [];
    let matchedCall = null;
    if (step.call_tag) {
      matchedCall = allCalls.find((c) => c.call_tag === step.call_tag) || null;
    }
    if (!matchedCall) {
      const suffix = `:t${step.turn_idx}`;
      matchedCall =
        allCalls.find(
          (c) =>
            String(c.call_tag || "").startsWith("rollout:") &&
            String(c.call_tag || "").endsWith(suffix)
        ) || null;
    }

    const subTags = step.subagent_call_tags || [];
    const subCalls = subTags
      .map((tag) => allCalls.find((c) => c.call_tag === tag))
      .filter(Boolean);

    let messages = [];
    let isReconstructed = false;
    if (
      matchedCall &&
      Array.isArray(matchedCall.request_messages) &&
      matchedCall.request_messages.length > 0
    ) {
      messages = matchedCall.request_messages;
    } else {
      isReconstructed = true;
      for (let i = 0; i <= stepIdx; i++) {
        const st = steps[i];
        let userContent = st.prompt_sent || "";
        if (!userContent) {
          userContent =
            i === 0
              ? `[Task Instruction]\n${traj.instruction || "(instruction in initial prompt)"}`
              : steps[i - 1].intercepted_terminal_output ||
                "(terminal observation)";
        }
        messages.push({
          index: messages.length,
          role: "user",
          content: userContent,
          chars: userContent.length,
        });
        if (i < stepIdx) {
          const asstContent =
            st.raw_llm_response ||
            JSON.stringify(
              {
                analysis: st.analysis,
                plan: st.plan,
                commands: st.commands,
                task_complete: st.requested_complete,
              },
              null,
              2
            );
          messages.push({
            index: messages.length,
            role: "assistant",
            content: asstContent,
            chars: asstContent.length,
          });
        }
      }
    }

    const rawResponse =
      (matchedCall && matchedCall.response_text) ||
      step.raw_llm_response ||
      JSON.stringify(
        {
          analysis: step.analysis,
          plan: step.plan,
          commands: step.commands,
          task_complete: step.requested_complete,
        },
        null,
        2
      );

    return {
      step,
      matchedCall,
      subCalls,
      messages,
      isReconstructed,
      rawResponse,
    };
  }

  /* ------------------------------------------------------------------------
     API Fetching & State Loading (Preserves Scroll & Active Turn During Live Poll)
     ------------------------------------------------------------------------ */

  async function fetchJson(url) {
    const resp = await fetch(url, { cache: "no-store" });
    const data = await resp.json();
    if (!resp.ok) {
      throw new Error(data.error || `HTTP ${resp.status}`);
    }
    return data;
  }

  async function loadExperimentsList(preserveSelection = true, isBackgroundPoll = false) {
    try {
      const res = await fetchJson("/api/experiments");
      state.experiments = res.experiments || [];
      renderExperimentDropdown();

      // Auto-enable 2s live polling whenever any experiment has an active running trial!
      const anyRunning = state.experiments.some(
        (e) => Number(e.running_trials || 0) > 0
      );
      if (anyRunning && !state.autoPollTimer && !state.userPausedLive) {
        startAutoPoll();
      }

      if (state.experiments.length === 0) {
        state.selectedExperimentName = "";
        state.experimentDetail = null;
        state.trajectoryPayload = null;
        renderAll(isBackgroundPoll);
        return;
      }

      const stillExists =
        preserveSelection &&
        state.selectedExperimentName &&
        state.experiments.some((e) => e.name === state.selectedExperimentName);

      // If a brand-new experiment started running while user was idle on an old finished experiment, keep current unless none selected
      const targetExp = stillExists
        ? state.selectedExperimentName
        : state.experiments[0].name;

      await selectExperiment(targetExp, preserveSelection, isBackgroundPoll);
    } catch (err) {
      console.error("Failed to load experiments:", err);
    }
  }

  async function selectExperiment(
    expName,
    preserveTrial = false,
    isBackgroundPoll = false
  ) {
    state.selectedExperimentName = expName;
    dom.expSelect.value = expName;
    try {
      const detail = await fetchJson(
        `/api/experiment?name=${encodeURIComponent(expName)}`
      );
      state.experimentDetail = detail;

      const trials = detail.trials || [];
      if (trials.length === 0) {
        state.selectedTrialId = "";
        state.trajectoryPayload = null;
        renderAll(isBackgroundPoll);
        return;
      }

      // Prefer a currently running trial if we weren't already locked onto a trial, or if Follow Latest is on and a new trial in the same experiment started!
      const runningTrial = trials.find((t) => isTrialActiveStatus(t.status));
      const prevTrialObj = trials.find((t) => t.id === state.selectedTrialId);
      let chosen = null;

      if (
        isBackgroundPoll &&
        state.followLatestTurn &&
        runningTrial &&
        (!prevTrialObj || !isTrialActiveStatus(prevTrialObj.status))
      ) {
        chosen = runningTrial;
      } else if (preserveTrial && prevTrialObj) {
        chosen = prevTrialObj;
      } else {
        chosen = runningTrial || trials[trials.length - 1] || trials[0];
      }

      await selectTrial(
        chosen.id,
        chosen.rel_trajectory_path,
        preserveTrial && chosen.id === state.selectedTrialId,
        isBackgroundPoll
      );
    } catch (err) {
      console.error("Failed to load experiment detail:", err);
    }
  }

  async function selectTrial(
    trialId,
    relPath,
    preserveStep = false,
    isBackgroundPoll = false
  ) {
    const prevPayload = state.trajectoryPayload;
    const prevTraj = prevPayload && prevPayload.trajectory;
    const sameTrial = state.selectedTrialId === trialId;
    state.selectedTrialId = trialId;

    try {
      const payload = await fetchJson(
        `/api/trajectory?path=${encodeURIComponent(relPath)}`
      );
      const nextTraj = payload.trajectory || {};
      const nextSteps = nextTraj.steps || [];

      if (isTrialActiveStatus(nextTraj.status) && !state.autoPollTimer && !state.userPausedLive) {
        startAutoPoll();
      }

      // Skip unnecessary DOM rebuild on background poll if nothing changed at all
      if (
        isBackgroundPoll &&
        sameTrial &&
        prevTraj &&
        prevTraj.status === nextTraj.status &&
        (prevTraj.steps || []).length === nextSteps.length &&
        prevTraj.updated_at_utc === nextTraj.updated_at_utc &&
        prevTraj.passed === nextTraj.passed
      ) {
        renderSidebar();
        syncLiveButtons();
        if (state.activeView === "rounds") {
          renderRoundsView(true);
        } else if (state.activeView === "calls") {
          renderRrsiCallsView(true);
        } else if (state.activeView === "keys") {
          renderKeyPoolView(true);
        }
        return;
      }

      state.trajectoryPayload = payload;

      if (!preserveStep) {
        if (isTrialActiveStatus(nextTraj.status)) {
          state.selectedStepIndex =
            nextTraj.status === "verifying"
              ? nextSteps.length
              : Math.max(0, nextSteps.length - 1);
        } else {
          state.selectedStepIndex = 0;
        }
      } else if (isTrialActiveStatus(nextTraj.status) && state.followLatestTurn) {
        state.selectedStepIndex =
          nextTraj.status === "verifying"
            ? nextSteps.length
            : Math.max(0, nextSteps.length - 1);
      } else if (
        sameTrial &&
        prevTraj &&
        isTrialActiveStatus(prevTraj.status) &&
        nextTraj.status === "completed" &&
        state.followLatestTurn
      ) {
        // Trial just finished verifying -> show Post-Rollout Verifier outcome!
        state.selectedStepIndex = nextSteps.length;
      } else if (state.selectedStepIndex > nextSteps.length) {
        state.selectedStepIndex = Math.max(0, nextSteps.length - 1);
      }

      renderAll(isBackgroundPoll);
    } catch (err) {
      console.error("Failed to load trajectory:", err);
    }
  }

  /* ------------------------------------------------------------------------
     Rendering: Top Bar & Left Sidebar
     ------------------------------------------------------------------------ */

  function renderExperimentDropdown() {
    if (state.experiments.length === 0) {
      dom.expSelect.innerHTML = `<option value="">(no runs in experiments/ yet)</option>`;
      return;
    }
    dom.expSelect.innerHTML = state.experiments
      .map((e) => {
        const runTag =
          Number(e.running_trials || 0) > 0
            ? ` · ${e.running_trials} RUNNING`
            : "";
        const rate = e.total_trials
          ? `${e.passed_trials}/${e.total_trials} pass${runTag}`
          : "0 trials";
        const apiTag = e.live_api_used ? "LIVE" : "SIM";
        return `<option value="${escapeHtml(e.name)}">${escapeHtml(
          e.name
        )} — ${escapeHtml(e.mode)} [${rate} · ${apiTag}]</option>`;
      })
      .join("");
    if (state.selectedExperimentName) {
      dom.expSelect.value = state.selectedExperimentName;
    }
  }

  function getFilteredTrials() {
    if (!state.experimentDetail) return [];
    const q = state.trialSearch.trim().toLowerCase();
    return (state.experimentDetail.trials || []).filter((t) => {
      const isRun = isTrialActiveStatus(t.status);
      if (state.trialFilter === "running" && !isRun) return false;
      if (state.trialFilter === "pass" && (isRun || !t.passed)) return false;
      if (state.trialFilter === "fail" && (isRun || t.passed)) return false;
      if (
        state.trialFilter === "gate" &&
        !(t.premature_completion_attempts > 0)
      )
        return false;
      if (!q) return true;
      const hay = `${t.task_id} ${t.harness_version} ${t.cohort} ${
        t.status || ""
      } ${(t.key_slots || []).join(" ")} ${t.passed ? "pass" : "fail"}`.toLowerCase();
      return hay.includes(q);
    });
  }

  function renderTrialStatusBadge(item) {
    if (item.status === "running") {
      return `<span class="badge badge-live"><span class="live-dot running"></span>RUN T${item.total_turns}</span>`;
    }
    if (item.status === "verifying") {
      return `<span class="badge badge-live"><span class="live-dot running"></span>VERIFYING</span>`;
    }
    if (item.infra_error) {
      return `<span class="badge badge-warn">INFRA</span>`;
    }
    return item.passed
      ? `<span class="badge badge-pass">PASS</span>`
      : `<span class="badge badge-fail">FAIL</span>`;
  }

  function renderSidebar() {
    const prevScrollTop = dom.trialList ? dom.trialList.scrollTop : 0;
    const trials = getFilteredTrials();
    if (trials.length === 0) {
      dom.trialList.innerHTML = `<div style="padding:18px 10px;color:var(--ink-3);font-size:12px;text-align:center;">No matching trials in this experiment.</div>`;
      return;
    }

    const groups = new Map();
    for (const t of trials) {
      if (!groups.has(t.cohort)) groups.set(t.cohort, []);
      groups.get(t.cohort).push(t);
    }

    const html = [];
    for (const [cohort, items] of groups.entries()) {
      const collapsed = isCohortCollapsed(cohort);
      const passCount = items.filter(
        (i) => !isTrialActiveStatus(i.status) && i.passed
      ).length;
      const runCount = items.filter((i) => isTrialActiveStatus(i.status)).length;
      const cohortStat =
        runCount > 0
          ? `${passCount}/${items.length} · ${runCount} live`
          : `${passCount}/${items.length}`;
      html.push(
        `<div class="cohort-group ${collapsed ? "collapsed" : ""}">`
      );
      html.push(
        `<button type="button" class="cohort-title" data-cohort="${escapeHtml(
          cohort
        )}" aria-expanded="${String(
          !collapsed
        )}" title="Click to collapse or expand ${escapeHtml(cohort)}">` +
          `<span class="cohort-title-left"><span class="cohort-chevron" aria-hidden="true">&#9662;</span><span>${escapeHtml(
            cohort
          )}</span></span>` +
          `<span>${escapeHtml(cohortStat)}</span>` +
          `</button>`
      );
      html.push(`<div class="cohort-items">`);
      for (const item of items) {
        const isSel = item.id === state.selectedTrialId;
        const statusBadge = renderTrialStatusBadge(item);
        const keyTxt =
          item.key_slots && item.key_slots.length
            ? item.key_slots.join(",")
            : "—";
        html.push(`
          <button
            type="button"
            class="trial-item ${isSel ? "selected" : ""}"
            data-trial-id="${escapeHtml(item.id)}"
            data-rel-path="${escapeHtml(item.rel_trajectory_path)}"
          >
            <div class="trial-row-top">
              <span class="trial-task-name">${escapeHtml(item.task_id)} <span style="font-weight:400;color:var(--ink-3)">s${item.seed}</span></span>
              ${statusBadge}
            </div>
            <div class="trial-row-meta">
              <span>${escapeHtml(item.harness_version)}</span>
              <span>${item.total_turns}t</span>
              <span>${fmtInt(item.total_tokens)} tok</span>
              <span>${escapeHtml(keyTxt)}</span>
            </div>
          </button>
        `);
      }
      html.push(`</div></div>`);
    }
    dom.trialList.innerHTML = html.join("");
    dom.trialList.scrollTop = prevScrollTop;

    dom.trialList.querySelectorAll(".cohort-title").forEach((hdrBtn) => {
      hdrBtn.addEventListener("click", () => {
        const cohort = hdrBtn.getAttribute("data-cohort") || "";
        const groupEl = hdrBtn.closest(".cohort-group");
        toggleCohortCollapsed(cohort, groupEl, hdrBtn);
      });
    });

    dom.trialList.querySelectorAll(".trial-item").forEach((btn) => {
      btn.addEventListener("click", () => {
        selectTrial(
          btn.getAttribute("data-trial-id"),
          btn.getAttribute("data-rel-path"),
          false,
          false
        );
      });
    });
  }

  /* ------------------------------------------------------------------------
     Rendering: Trajectory View (Header, Current-Turn Distribution, Timeline, Tabs)
     ------------------------------------------------------------------------ */

  function renderTrajectoryView(preserveScroll = false) {
    if (!state.trajectoryPayload || !state.trajectoryPayload.trajectory) {
      dom.emptyState.classList.remove("hidden");
      dom.ribbon.classList.add("hidden");
      dom.inspectorBody.classList.add("hidden");
      return;
    }

    const prevDetailScrollTop = preserveScroll ? dom.detailScroll.scrollTop : 0;
    const prevTimelineScrollTop = preserveScroll ? dom.timelineCol.scrollTop : 0;

    dom.emptyState.classList.add("hidden");
    dom.ribbon.classList.remove("hidden");
    dom.inspectorBody.classList.remove("hidden");

    const traj = state.trajectoryPayload.trajectory;
    const steps = traj.steps || [];
    const isActive = isTrialActiveStatus(traj.status);

    dom.harnessLabel.textContent = `${
      traj.harness_name || "terminus-2"
    } · Version ${traj.harness_version}`;

    let verdictBadge = "";
    if (traj.status === "running") {
      verdictBadge = `<span class="badge badge-live"><span class="live-dot running"></span>RUNNING &middot; Turn ${
        steps.length + 1
      } in progress</span>`;
    } else if (traj.status === "verifying") {
      verdictBadge = `<span class="badge badge-live"><span class="live-dot running"></span>RUNNING POST-ROLLOUT VERIFIER</span>`;
    } else if (traj.infra_error) {
      verdictBadge = `<span class="badge badge-warn">INFRA ERROR</span>`;
    } else if (traj.passed) {
      verdictBadge = `<span class="badge badge-pass">PASS (${Number(
        traj.reward
      ).toFixed(1)})</span>`;
    } else {
      verdictBadge = `<span class="badge badge-fail">FAIL (${Number(
        traj.reward
      ).toFixed(1)})</span>`;
    }

    const capBadge = traj.hit_token_cap
      ? `<span class="badge badge-warn" title="Cumulative trial token budget reached">HIT TOKEN CAP</span>`
      : "";

    const diffMeta =
      traj.task_meta && traj.task_meta.difficulty
        ? `<span class="badge badge-neutral">${escapeHtml(
            traj.task_meta.difficulty
          )} · ${escapeHtml(traj.task_meta.category || "")}</span>`
        : "";

    dom.headlineLeft.innerHTML = `
      <h2 class="trial-title">${escapeHtml(traj.task_id)} <span style="font-weight:400;color:var(--ink-3)">(seed ${traj.seed})</span></h2>
      ${verdictBadge}
      ${capBadge}
      <span class="badge badge-neutral">${escapeHtml(traj.harness_version)}</span>
      ${diffMeta}
    `;

    const uniqueKeys = Array.from(
      new Set(
        steps
          .map((s) => s.key_slot_id)
          .concat((traj.llm_calls || []).map((c) => c.key_slot_id))
          .filter(Boolean)
      )
    );

    dom.kpiStrip.innerHTML = `
      <div class="kpi-item">
        <span class="kpi-label">Turns</span>
        <span class="kpi-value">${steps.length}${isActive ? "+" : ""}</span>
      </div>
      <div class="kpi-item">
        <span class="kpi-label">Policy Tokens</span>
        <span class="kpi-value">${fmtInt(traj.policy_tokens)}</span>
      </div>
      <div class="kpi-item">
        <span class="kpi-label">Subagent Tokens</span>
        <span class="kpi-value">${fmtInt(traj.subagent_tokens)}</span>
      </div>
      <div class="kpi-item">
        <span class="kpi-label">Gate Intercepts</span>
        <span class="kpi-value">${traj.premature_completion_attempts || 0}</span>
      </div>
      <div class="kpi-item">
        <span class="kpi-label">Compactions</span>
        <span class="kpi-value">${traj.summarization_count || 0}</span>
      </div>
      <div class="kpi-item">
        <span class="kpi-label">Duration</span>
        <span class="kpi-value">${fmtSec(traj.duration_sec)}</span>
      </div>
      <div class="kpi-item">
        <span class="kpi-label">Key Slot(s)</span>
        <span class="kpi-value">${escapeHtml(uniqueKeys.join(" -> ") || "—")}</span>
      </div>
    `;

    renderSelectedTurnDistributionBar(traj, steps);
    renderTimelineColumn(traj, steps);
    renderStepDetailPane(traj, steps);

    dom.prevStepBtn.disabled = state.selectedStepIndex <= 0;
    dom.nextStepBtn.disabled = state.selectedStepIndex >= steps.length;

    if (preserveScroll) {
      dom.detailScroll.scrollTop = prevDetailScrollTop;
      dom.timelineCol.scrollTop = prevTimelineScrollTop;
    }
  }

  /* ---- Turn-Origin Segmented Context Bar + Inline `Growth Story` Toggle ---- */
  function computeTurnContextSlices(traj, steps, stepIdx, resolved) {
    const step = steps[stepIdx];
    const totalPromptTok = Math.max(1, Number(step.prompt_tokens || 0));
    const messages = (resolved && resolved.messages) || [];

    const hadCompaction = steps.slice(0, stepIdx + 1).some(
      (s, j) =>
        Boolean(s.summarization_triggered) ||
        (j > 0 &&
          Number(s.prompt_tokens || 0) < Number(steps[j - 1].prompt_tokens || 0))
    );

    if (!hadCompaction) {
      const rawSlices = [];
      for (let j = 0; j <= stepIdx; j++) {
        const s = steps[j];
        const turnNum = s.turn_idx != null ? s.turn_idx : j + 1;
        if (j === 0) {
          const t1Tok = Math.max(1, Number(s.prompt_tokens || 0));
          rawSlices.push({
            shortLabel: `T${turnNum}`,
            tokens: t1Tok,
            msgIndices: [0],
            isCompacted: false,
            detail: `[T${turnNum} · ${fmtInt(
              t1Tok
            )} tok] Initial Context: system prompt + task instruction + initial screen (msg #0)`,
          });
        } else {
          const prevStep = steps[j - 1];
          const prevTurnNum =
            prevStep.turn_idx != null ? prevStep.turn_idx : j;
          const deltaTok = Math.max(
            1,
            Number(s.prompt_tokens || 0) - Number(prevStep.prompt_tokens || 0)
          );
          const asstTok = Number(prevStep.completion_tokens || 0);
          const userReplyTok = Math.max(0, deltaTok - asstTok);
          const asstMsgIdx = 2 * j - 1;
          const userMsgIdx = 2 * j;
          rawSlices.push({
            shortLabel: `T${turnNum}`,
            tokens: deltaTok,
            msgIndices: [asstMsgIdx, userMsgIdx],
            isCompacted: false,
            detail: `[T${turnNum} · +${fmtInt(
              deltaTok
            )} tok] Model T${prevTurnNum} response (~${fmtInt(
              asstTok
            )} tok, msg #${asstMsgIdx}) + User/Terminal T${turnNum} reply (~${fmtInt(
              userReplyTok
            )} tok, msg #${userMsgIdx})`,
          });
        }
      }
      const sumRaw = Math.max(
        1,
        rawSlices.reduce((acc, sl) => acc + sl.tokens, 0)
      );
      return rawSlices.map((sl) => {
        const sharePct = (sl.tokens / sumRaw) * 100;
        return {
          ...sl,
          sharePct,
          tooltip: `${sl.detail} (${sharePct.toFixed(1)}% of Turn ${
            step.turn_idx
          } context — click to jump)`,
        };
      });
    }

    // Fallback when 3-step subagent compaction rewrote prior history: group active messages cleanly
    const groups = [];
    if (messages.length > 0) {
      groups.push({
        shortLabel: "T1",
        msgIndices: [0],
        chars: Math.max(1, (messages[0].content || "").length),
        labelDesc: "Original Task Prompt (msg #0)",
      });
    }
    if (messages.length >= 4) {
      const compactChars = [1, 2, 3].reduce(
        (acc, k) => acc + ((messages[k] && (messages[k].content || "").length) || 0),
        0
      );
      groups.push({
        shortLabel: "Compact",
        msgIndices: [1, 2, 3],
        chars: Math.max(1, compactChars),
        labelDesc: "Compacted Summary Handoff (msgs #1–#3)",
      });
      const remPairs = Math.floor((messages.length - 4) / 2);
      const curTurn = step.turn_idx != null ? step.turn_idx : stepIdx + 1;
      for (let p = 0; p < remPairs; p++) {
        const aIdx = 4 + p * 2;
        const uIdx = aIdx + 1;
        const tNum = curTurn - remPairs + p + 1;
        const pairChars =
          ((messages[aIdx] && (messages[aIdx].content || "").length) || 0) +
          ((messages[uIdx] && (messages[uIdx].content || "").length) || 0);
        groups.push({
          shortLabel: `T${tNum}`,
          msgIndices: uIdx < messages.length ? [aIdx, uIdx] : [aIdx],
          chars: Math.max(1, pairChars),
          labelDesc: `Post-compaction Turn ${tNum} (Model T${
            tNum - 1
          } out + User T${tNum} reply, msgs #${aIdx}–#${uIdx})`,
        });
      }
    } else if (messages.length > 1) {
      const restIndices = [];
      let restChars = 0;
      for (let k = 1; k < messages.length; k++) {
        restIndices.push(k);
        restChars += (messages[k].content || "").length;
      }
      groups.push({
        shortLabel: `T${step.turn_idx}`,
        msgIndices: restIndices,
        chars: Math.max(1, restChars),
        labelDesc: `Compacted continuation (msgs #1–#${messages.length - 1})`,
      });
    }

    const totalChars = Math.max(
      1,
      groups.reduce((acc, g) => acc + g.chars, 0)
    );
    return groups.map((g) => {
      const sharePct = (g.chars / totalChars) * 100;
      const estTok = Math.max(1, Math.round((g.chars / totalChars) * totalPromptTok));
      const detail = `[${g.shortLabel} · ~${fmtInt(estTok)} tok · ${sharePct.toFixed(
        1
      )}%] ${g.labelDesc}`;
      return {
        shortLabel: g.shortLabel,
        tokens: estTok,
        msgIndices: g.msgIndices,
        isCompacted: true,
        sharePct,
        detail,
        tooltip: `${detail} (click to jump)`,
      };
    });
  }

  function renderSelectedTurnDistributionBar(traj, steps) {
    if (steps.length === 0) {
      dom.turnDistCard.innerHTML = `
        <div class="turn-dist-top">
          <span class="turn-dist-title">
            <span class="live-dot running"></span>
            Waiting for Turn 1 LLM response from Docker sandbox&hellip;
          </span>
          <span class="turn-dist-meta">Task: <code>${escapeHtml(traj.task_id)}</code></span>
        </div>
        <div class="turn-dist-track">
          <div class="turn-dist-seg bar-seg-prompt" style="width:12%"></div>
        </div>
      `;
      return;
    }

    // Case A: Final Post-Rollout Verifier step selected
    if (state.selectedStepIndex >= steps.length) {
      const rolloutSec = Math.max(
        0,
        Number(traj.duration_sec || 0) - Number(traj.verifier_duration_sec || 0)
      );
      const verSec = Math.max(0, Number(traj.verifier_duration_sec || 0));
      const totSec = Math.max(0.01, rolloutSec + verSec);
      const rollPct = ((rolloutSec / totSec) * 100).toFixed(1);
      const verPct = ((verSec / totSec) * 100).toFixed(1);
      const statusLabel =
        traj.status === "verifying"
          ? "Running verify.sh in container…"
          : traj.status === "running"
          ? "Pending (agent rollout still active)"
          : traj.passed
          ? `PASSED (reward=${Number(traj.reward).toFixed(2)})`
          : `FAILED (reward=${Number(traj.reward).toFixed(2)}, exit=${traj.verifier_return_code || 0})`;

      dom.turnDistCard.innerHTML = `
        <div class="turn-dist-top">
          <span class="turn-dist-title">
            Post-Rollout Verifier Summary &mdash; <span>${escapeHtml(statusLabel)}</span>
          </span>
          <div class="turn-dist-meta">
            <span class="legend-inline"><span class="legend-swatch bar-seg-prompt"></span>Agent Rollout: ${fmtSec(rolloutSec)} (${rollPct}%)</span>
            <span class="legend-inline"><span class="legend-swatch bar-seg-output"></span>Verifier: ${fmtSec(verSec)} (${verPct}%)</span>
            <span>Cumulative Trial Tokens: <strong>${fmtInt(traj.total_tokens)}</strong></span>
            <button
              type="button"
              class="btn btn-xs"
              id="growth-story-from-ver-btn"
              title="Inspect full turn-by-turn Context Growth Story"
            >
              Growth Story
            </button>
          </div>
        </div>
        <div class="turn-dist-track">
          <div class="turn-dist-seg bar-seg-prompt" style="width:${rollPct}%"></div>
          <div class="turn-dist-seg bar-seg-output" style="width:${verPct}%"></div>
        </div>
      `;
      const verGrowthBtn = document.getElementById("growth-story-from-ver-btn");
      if (verGrowthBtn) {
        verGrowthBtn.addEventListener("click", () => {
          state.selectedStepIndex = Math.max(0, steps.length - 1);
          state.showGrowthStory = true;
          renderTrajectoryView(false);
        });
      }
      return;
    }

    // Case B: Turn `k` (`0 .. steps.length - 1`) selected — Turn-Origin Segmented Context Bar (`T1 .. Tk`)
    const step = steps[state.selectedStepIndex];
    const resolved = resolveStepTelemetry(traj, state.selectedStepIndex);
    const slices = computeTurnContextSlices(
      traj,
      steps,
      state.selectedStepIndex,
      resolved
    );

    const pTok = Number(step.prompt_tokens || 0);
    const tTok = Number(step.thoughts_tokens || 0);
    const oTok = Number(step.completion_tokens || 0);
    const ctxWinPct = ((pTok / CONTEXT_WINDOW_LIMIT) * 100).toFixed(1);

    const thoughtBadgeHtml =
      tTok > 0
        ? `<span class="badge badge-neutral" title="Hidden reasoning tokens on Turn ${step.turn_idx}">Thoughts: +${fmtInt(
            tTok
          )} tok</span>`
        : "";

    const segButtonsHtml = slices
      .map((sl, idx) => {
        const isInit = idx === 0;
        const isNewest = idx === slices.length - 1 && slices.length > 1;
        const isSpike =
          slices.length >= 3 &&
          !isInit &&
          (sl.tokens >= 3000 || sl.sharePct >= 28);

        let segCls = "ctx-seg-even";
        if (isInit) {
          segCls = "ctx-seg-init";
        } else if (isSpike) {
          segCls = "ctx-seg-spike";
        } else if (isNewest) {
          segCls = "ctx-seg-newest";
        } else if (idx % 2 === 1) {
          segCls = "ctx-seg-odd";
        }

        const labelText =
          sl.sharePct >= 11
            ? `${sl.shortLabel} · ${Math.round(sl.sharePct)}%`
            : sl.sharePct >= 4.5
            ? sl.shortLabel
            : "";

        return `
          <button
            type="button"
            class="ctx-origin-seg ${segCls}"
            style="width:${Math.max(0.6, sl.sharePct).toFixed(2)}%"
            data-slice-idx="${idx}"
            title="${escapeHtml(sl.tooltip)}"
          >
            ${
              labelText
                ? `<span class="ctx-seg-label">${escapeHtml(labelText)}</span>`
                : ""
            }
          </button>
        `;
      })
      .join("");

    const newestSlice = slices[slices.length - 1];
    const defaultReadout = newestSlice
      ? `${newestSlice.detail} (${newestSlice.sharePct.toFixed(1)}% of Turn ${
          step.turn_idx
        } context)`
      : "";

    dom.turnDistCard.innerHTML = `
      <div class="turn-dist-top">
        <span class="turn-dist-title">
          Turn ${step.turn_idx} Context Composition
          <span class="badge badge-neutral" title="Single-turn input context sent to LLM on Turn ${step.turn_idx}">
            ${fmtInt(pTok)} prompt tok (${ctxWinPct}% of 128k)
          </span>
          <span class="badge badge-neutral" title="Generated by model on Turn ${step.turn_idx} (becomes part of Turn ${step.turn_idx + 1} context)">
            Turn ${step.turn_idx} Out: +${fmtInt(oTok)} tok
          </span>
          ${thoughtBadgeHtml}
        </span>

        <div class="turn-dist-meta">
          <span class="legend-inline"><span class="legend-swatch ctx-seg-init"></span>T1 Init</span>
          ${
            slices.length > 2
              ? `<span class="legend-inline"><span class="legend-swatch ctx-seg-even"></span>T2..T${
                  step.turn_idx - 1
                }</span>`
              : ""
          }
          ${
            slices.length > 1
              ? `<span class="legend-inline"><span class="legend-swatch ctx-seg-newest"></span>Newest (T${step.turn_idx})</span>`
              : ""
          }
          ${
            slices.some(
              (sl, idx) =>
                slices.length >= 3 &&
                idx > 0 &&
                (sl.tokens >= 3000 || sl.sharePct >= 28)
            )
              ? `<span class="legend-inline"><span class="legend-swatch ctx-seg-spike"></span>Spike (&ge;3k tok)</span>`
              : ""
          }
          <button
            type="button"
            class="btn btn-xs ${state.showGrowthStory ? "btn-active" : ""}"
            id="growth-story-btn"
            title="View how context grew across all turns (Shortcut: G)"
          >
            ${state.showGrowthStory ? "Close Growth Story \u2715" : "Growth Story"}
          </button>
        </div>
      </div>

      <div class="ctx-origin-track" role="group" aria-label="Turn ${step.turn_idx} context partitioned by turn origin">
        ${segButtonsHtml}
      </div>

      <div class="ctx-origin-foot">
        <span class="ctx-hover-readout" id="ctx-hover-readout">${escapeHtml(
          defaultReadout
        )}</span>
        <span style="color:var(--ink-3);font-size:10.5px">Hover any turn slice to inspect &middot; Click slice to jump to its messages</span>
      </div>
    `;

    bindTurnDistBarControls(traj, steps, slices, resolved, defaultReadout);
  }

  function bindTurnDistBarControls(
    traj,
    steps,
    slices,
    resolved,
    defaultReadout
  ) {
    const growthBtn = document.getElementById("growth-story-btn");
    if (growthBtn) {
      growthBtn.addEventListener("click", () => {
        state.showGrowthStory = !state.showGrowthStory;
        renderTrajectoryView(false);
      });
    }

    const readoutEl = document.getElementById("ctx-hover-readout");
    dom.turnDistCard.querySelectorAll(".ctx-origin-seg").forEach((segBtn) => {
      const sIdx = Number(segBtn.getAttribute("data-slice-idx"));
      const sl = slices[sIdx];
      if (!sl) return;

      segBtn.addEventListener("mouseenter", () => {
        if (readoutEl) {
          readoutEl.textContent = `${sl.detail} (${sl.sharePct.toFixed(
            1
          )}% of Turn ${steps[state.selectedStepIndex].turn_idx} context)`;
        }
      });

      segBtn.addEventListener("mouseleave", () => {
        if (readoutEl) {
          readoutEl.textContent = defaultReadout;
        }
      });

      segBtn.addEventListener("click", () => {
        state.showGrowthStory = false;
        state.activeDetailTab = "context";
        state.contextMode = "full";
        state.contextSearch = "";

        const msgs = (resolved && resolved.messages) || [];
        const collapsedSet = getCollapsedSetForTurn(
          state.selectedStepIndex,
          msgs
        );
        (sl.msgIndices || []).forEach((mIdx) => collapsedSet.delete(mIdx));

        syncDetailTabButtons();
        renderTrajectoryView(false);

        const firstIdx = sl.msgIndices && sl.msgIndices[0];
        if (firstIdx != null) {
          const targetCard = dom.detailScroll.querySelector(
            `[data-msg-card="${firstIdx}"]`
          );
          if (targetCard) {
            targetCard.scrollIntoView({ behavior: "smooth", block: "start" });
          }
          (sl.msgIndices || []).forEach((mIdx) => {
            const c = dom.detailScroll.querySelector(
              `[data-msg-card="${mIdx}"]`
            );
            if (c) {
              c.classList.remove("flash-focus");
              void c.offsetWidth;
              c.classList.add("flash-focus");
            }
          });
        }
      });
    });
  }

  function renderTimelineColumn(traj, steps) {
    const cards = steps.map((s, idx) => {
      const cmdCount = (s.commands || []).length;
      const firstCmd =
        cmdCount > 0
          ? String(s.commands[0].keystrokes || "").replace(/\s+/g, " ").trim()
          : s.requested_complete
          ? "[task_complete: true]"
          : "(no commands)";
      const cmdPrefix = cmdCount > 1 ? `[${cmdCount} cmds] ` : "";

      const badges = [];
      if (s.completion_gate_triggered) {
        badges.push(
          `<span class="badge badge-warn" title="2-step completion gate intercepted premature exit">GATE</span>`
        );
      } else if (s.requested_complete) {
        badges.push(`<span class="badge badge-teal">DONE</span>`);
      }
      if (s.summarization_triggered) {
        badges.push(
          `<span class="badge badge-teal" title="3-step QA context compaction">COMPACT</span>`
        );
      }
      if (s.parser_feedback) {
        badges.push(
          `<span class="badge badge-fail" title="Parser warning/error">PARSE</span>`
        );
      }

      const lat = s.llm_latency_ms ? `${Math.round(s.llm_latency_ms)}ms` : "";
      return `
        <button
          type="button"
          class="timeline-card ${state.selectedStepIndex === idx ? "active" : ""}"
          data-step-idx="${idx}"
        >
          <div class="tl-card-head">
            <span class="tl-turn-title">Turn ${s.turn_idx}</span>
            <div style="display:flex;gap:4px">${badges.join("")}</div>
          </div>
          <div class="tl-cmd-preview">${escapeHtml(cmdPrefix + (firstCmd || "(wait)"))}</div>
          <div class="tl-card-foot">
            <span>${fmtInt(s.prompt_tokens)}&rarr;${fmtInt(s.completion_tokens)} tok</span>
            <span>${escapeHtml(s.key_slot_id || "")} ${lat}</span>
          </div>
        </button>
      `;
    });

    if (traj.status === "running") {
      cards.push(`
        <div class="timeline-card" style="cursor:default;opacity:0.85;border-style:dashed">
          <div class="tl-card-head">
            <span class="tl-turn-title">Turn ${steps.length + 1}</span>
            <span class="badge badge-live"><span class="live-dot running"></span>WORKING</span>
          </div>
          <div class="tl-cmd-preview">Executing LLM / tmux turn in Docker&hellip;</div>
        </div>
      `);
    }

    // Final Post-Rollout Verifier card at the bottom of timeline
    const verIdx = steps.length;
    let verBadge = "";
    let verSub = "verify.sh / pytest (isolated)";
    if (traj.status === "running") {
      verBadge = `<span class="badge badge-neutral">PENDING</span>`;
      verSub = "Runs after agent completes";
    } else if (traj.status === "verifying") {
      verBadge = `<span class="badge badge-live"><span class="live-dot running"></span>RUNNING</span>`;
      verSub = "Running /tests/verify.sh now…";
    } else if (traj.passed) {
      verBadge = `<span class="badge badge-pass">PASS</span>`;
    } else {
      verBadge = `<span class="badge badge-fail">FAIL</span>`;
    }

    cards.push(`
      <button
        type="button"
        class="timeline-card verifier-card ${state.selectedStepIndex === verIdx ? "active" : ""}"
        data-step-idx="${verIdx}"
      >
        <div class="tl-card-head">
          <span class="tl-turn-title">Post-Rollout Verifier</span>
          ${verBadge}
        </div>
        <div class="tl-cmd-preview">${escapeHtml(verSub)}</div>
        <div class="tl-card-foot">
          <span>${
            isTrialActiveStatus(traj.status)
              ? "editable loci"
              : `reward=${Number(traj.reward).toFixed(1)}`
          }</span>
          <span>${fmtSec(traj.verifier_duration_sec)}</span>
        </div>
      </button>
    `);

    dom.timelineCol.innerHTML = cards.join("");
    dom.timelineCol.querySelectorAll("button.timeline-card").forEach((card) => {
      card.addEventListener("click", () => {
        const idx = Number(card.getAttribute("data-step-idx"));
        if (isTrialActiveStatus(traj.status) && idx < steps.length - 1) {
          // Pause auto-jumping if user manually clicked an earlier turn to read it!
          state.followLatestTurn = false;
          syncLiveButtons();
        }
        state.selectedStepIndex = idx;
        renderTrajectoryView(false);
      });
    });
  }

  /* ---- Contextual Detail Header & Pane (#5: Verifier ONLY on final Verifier step) ---- */
  function renderStepDetailPane(traj, steps) {
    const onVerifierStep =
      steps.length === 0 || state.selectedStepIndex >= steps.length;
    const onGrowthView = !onVerifierStep && Boolean(state.showGrowthStory);

    dom.turnDetailTabs.classList.toggle("hidden", onVerifierStep || onGrowthView);
    if (dom.growthStoryHeading) {
      dom.growthStoryHeading.classList.toggle("hidden", !onGrowthView);
    }
    dom.verifierDetailHeading.classList.toggle("hidden", !onVerifierStep);
    syncDetailTabButtons();

    if (onVerifierStep) {
      dom.detailScroll.innerHTML = renderVerifierAndEditableTab(traj);
      bindEditableFileToggles();
      return;
    }

    if (onGrowthView) {
      dom.detailScroll.innerHTML = renderContextGrowthTab(traj, steps);
      bindGrowthTableControls();
      return;
    }

    const resolved = resolveStepTelemetry(traj, state.selectedStepIndex);
    if (!resolved) {
      dom.detailScroll.innerHTML = "";
      return;
    }

    if (state.activeDetailTab === "action") {
      dom.detailScroll.innerHTML = renderActionTab(traj, resolved);
      bindCopyButtons();
    } else if (state.activeDetailTab === "terminal") {
      dom.detailScroll.innerHTML = renderTerminalTab(traj, resolved);
    } else {
      state.activeDetailTab = "context";
      syncDetailTabButtons();
      dom.detailScroll.innerHTML = renderContextTab(traj, resolved);
      bindContextTabControls(resolved);
    }
  }

  /* ---- Tab 1: Context Window (Fixed Collapse All / Fold History / Expand All — #6) ---- */
  function renderContextTab(traj, resolved) {
    const { step, matchedCall, subCalls, messages, isReconstructed } = resolved;
    const promptTok =
      step.prompt_tokens || (matchedCall && matchedCall.prompt_tokens) || 0;
    const utilPct = Math.min(100, (promptTok / CONTEXT_WINDOW_LIMIT) * 100);
    const totalChars = messages.reduce(
      (acc, m) => acc + (m.content ? m.content.length : 0),
      0
    );

    const banners = [];
    if (step.summarization_triggered) {
      banners.push(`
        <div class="banner banner-warn">
          <div>
            <strong>3-Step Subagent Context Compaction Fired Before Turn ${step.turn_idx}:</strong>
            <code>4_context_mgmt/summarizer_prompts.json</code> compacted prior chat history via
            ${subCalls.length || 3} subagent calls before sending this turn's context.
          </div>
        </div>
      `);
    }
    if (isReconstructed) {
      banners.push(`
        <div class="banner banner-warn">
          <div>
            <strong>Reconstructed Context View:</strong> Showing conversation sequence assembled from recorded rollout turns.
          </div>
        </div>
      `);
    }

    const collapsedSet = getCollapsedSetForTurn(
      state.selectedStepIndex,
      messages
    );
    const isSearching = Boolean(state.contextSearch && state.contextSearch.trim());

    const displayedMessages =
      state.contextMode === "delta"
        ? messages.slice(Math.max(0, messages.length - 1))
        : messages;

    let openCount = 0;
    const msgCardsHtml = displayedMessages
      .map((m, i) => {
        const realIdx = m.index != null ? m.index : i;
        const isNewest = realIdx === messages.length - 1;
        const isCollapsed =
          state.contextMode === "full" &&
          !isSearching &&
          collapsedSet.has(realIdx);
        if (!isCollapsed) openCount += 1;

        const roleCls =
          m.role === "assistant"
            ? "msg-role-assistant"
            : m.role === "system"
            ? "msg-role-system"
            : "msg-role-user";
        const approxTok = Math.max(1, Math.round((m.content || "").length / 4));
        const turnOrigin =
          m.role === "user"
            ? realIdx === 0
              ? "T1 Slice · Initial Context (System + Task)"
              : `T${Math.floor(realIdx / 2) + 1} Slice · User/Terminal Reply`
            : `T${Math.floor(realIdx / 2) + 2} Slice · Model T${
                Math.floor(realIdx / 2) + 1
              } Output`;
        const chevron = isCollapsed ? "▸" : "▾";

        return `
          <article class="msg-card ${isNewest ? "msg-new-turn" : ""} ${
          isCollapsed ? "collapsed" : ""
        }" data-msg-card="${realIdx}">
            <div class="msg-card-header" data-msg-toggle="${realIdx}">
              <div class="msg-role-group">
                <span class="msg-chevron" aria-hidden="true">${chevron}</span>
                <span class="msg-idx">#${realIdx}</span>
                <span class="msg-role ${roleCls}">${escapeHtml(m.role)}</span>
                <span style="font-size:11.5px;color:var(--ink-2);white-space:nowrap">${escapeHtml(turnOrigin)}</span>
                ${
                  isNewest
                    ? `<span class="badge badge-teal">NEW ON TURN ${step.turn_idx}</span>`
                    : ""
                }
                <span class="msg-collapsed-preview">${escapeHtml(
                  oneLineSnippet(m.content || "")
                )}</span>
              </div>
              <div style="font-family:var(--font-mono);font-size:11px;color:var(--ink-3);white-space:nowrap">
                ${fmtInt((m.content || "").length)} chars (~${fmtInt(approxTok)} tok)
              </div>
            </div>
            <pre class="msg-body">${highlightText(
              m.content || "",
              state.contextSearch
            )}</pre>
          </article>
        `;
      })
      .join("");

    const allExpanded = openCount === displayedMessages.length;
    const allCollapsed = openCount === 0;

    const subCallsHtml =
      subCalls.length > 0
        ? `
        <div class="section-block">
          <div class="section-header">
            <h3 class="section-title">Pre-Turn Context Compaction Subagent Calls (${subCalls.length})</h3>
          </div>
          <div class="msg-stack" id="subagent-calls-stack">
            ${subCalls
              .map(
                (sc) => `
              <article class="msg-card collapsed">
                <div class="msg-card-header subcall-toggle">
                  <div class="msg-role-group">
                    <span class="msg-chevron">▸</span>
                    <span class="badge badge-teal">${escapeHtml(sc.call_tag)}</span>
                    <span style="font-size:11.5px;color:var(--ink-2)">${escapeHtml(
                      sc.model_name
                    )} via ${escapeHtml(sc.key_slot_id)}</span>
                  </div>
                  <span style="font-family:var(--font-mono);font-size:11px;color:var(--ink-3)">
                    ${fmtInt(sc.total_tokens)} tok &middot; ${Math.round(sc.latency_ms || 0)}ms
                  </span>
                </div>
                <pre class="msg-body">${escapeHtml(sc.response_text || "")}</pre>
              </article>
            `
              )
              .join("")}
          </div>
        </div>
      `
        : "";

    return `
      ${banners.join("")}

      <div class="ctx-meter-wrap">
        <div class="ctx-meter-top">
          <span><strong>Stateless Context Sent on Turn ${step.turn_idx}</strong> &mdash; ${
      messages.length
    } message(s), ${fmtInt(totalChars)} chars</span>
          <span style="font-family:var(--font-mono)"><strong>${fmtInt(
            promptTok
          )}</strong> / ${fmtInt(CONTEXT_WINDOW_LIMIT)} prompt tokens (${utilPct.toFixed(1)}%)</span>
        </div>
        <div class="ctx-meter-track">
          <div class="ctx-meter-fill" style="width:${Math.max(0.8, utilPct)}%"></div>
        </div>
      </div>

      ${subCallsHtml}

      <div class="section-block">
        <div class="section-header">
          <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap">
            <button
              type="button"
              class="btn ${state.contextMode === "full" ? "btn-active" : ""}"
              id="ctx-mode-full-btn"
            >
              Full Stateless Context (${messages.length})
            </button>
            <button
              type="button"
              class="btn ${state.contextMode === "delta" ? "btn-active" : ""}"
              id="ctx-mode-delta-btn"
            >
              Turn ${step.turn_idx} Delta Only (Newest)
            </button>
            ${
              state.contextMode === "full"
                ? `
                  <button type="button" class="btn" id="ctx-collapse-all-btn" ${
                    allCollapsed || isSearching ? "disabled" : ""
                  } title="Fold all messages into compact 1-line previews">
                    Collapse All
                  </button>
                  ${
                    messages.length > 1
                      ? `<button type="button" class="btn" id="ctx-fold-history-btn" ${
                          isSearching ? "disabled" : ""
                        } title="Fold earlier history and keep only Turn ${step.turn_idx}'s newest input open">
                          Fold History (Keep Turn ${step.turn_idx})
                        </button>`
                      : ""
                  }
                  <button type="button" class="btn" id="ctx-expand-all-btn" ${
                    allExpanded || isSearching ? "disabled" : ""
                  } title="Expand all messages in this turn's context window">
                    Expand All
                  </button>
                `
                : ""
            }
          </div>
          <input
            type="search"
            class="text-input"
            id="ctx-search-input"
            placeholder="Search inside context window..."
            value="${escapeHtml(state.contextSearch)}"
            style="width:235px"
          />
        </div>

        <div class="msg-stack" id="ctx-msg-stack">
          ${msgCardsHtml}
        </div>
      </div>
    `;
  }

  function bindContextTabControls(resolved) {
    const messages = resolved.messages || [];
    const collapsedSet = getCollapsedSetForTurn(
      state.selectedStepIndex,
      messages
    );

    const fullBtn = document.getElementById("ctx-mode-full-btn");
    const deltaBtn = document.getElementById("ctx-mode-delta-btn");
    const collapseBtn = document.getElementById("ctx-collapse-all-btn");
    const foldHistBtn = document.getElementById("ctx-fold-history-btn");
    const expandBtn = document.getElementById("ctx-expand-all-btn");
    const searchInput = document.getElementById("ctx-search-input");

    if (fullBtn) {
      fullBtn.addEventListener("click", () => {
        state.contextMode = "full";
        renderTrajectoryView(true);
      });
    }
    if (deltaBtn) {
      deltaBtn.addEventListener("click", () => {
        state.contextMode = "delta";
        renderTrajectoryView(true);
      });
    }
    if (collapseBtn) {
      collapseBtn.addEventListener("click", () => {
        messages.forEach((m, i) => {
          collapsedSet.add(m.index != null ? m.index : i);
        });
        renderTrajectoryView(true);
      });
    }
    if (foldHistBtn) {
      foldHistBtn.addEventListener("click", () => {
        collapsedSet.clear();
        for (let i = 0; i < messages.length - 1; i++) {
          collapsedSet.add(messages[i].index != null ? messages[i].index : i);
        }
        renderTrajectoryView(true);
      });
    }
    if (expandBtn) {
      expandBtn.addEventListener("click", () => {
        collapsedSet.clear();
        renderTrajectoryView(true);
      });
    }
    if (searchInput) {
      searchInput.addEventListener("input", (e) => {
        state.contextSearch = e.target.value;
        const pos = e.target.selectionStart;
        renderTrajectoryView(true);
        const nextInput = document.getElementById("ctx-search-input");
        if (nextInput) {
          nextInput.focus();
          nextInput.setSelectionRange(pos, pos);
        }
      });
    }

    document.querySelectorAll("[data-msg-toggle]").forEach((hdr) => {
      hdr.addEventListener("click", () => {
        const idx = Number(hdr.getAttribute("data-msg-toggle"));
        if (collapsedSet.has(idx)) {
          collapsedSet.delete(idx);
        } else {
          collapsedSet.add(idx);
        }
        renderTrajectoryView(true);
      });
    });

    document.querySelectorAll(".subcall-toggle").forEach((hdr) => {
      hdr.addEventListener("click", () => {
        const card = hdr.parentElement;
        const willCollapse = !card.classList.contains("collapsed");
        card.classList.toggle("collapsed", willCollapse);
        const chev = hdr.querySelector(".msg-chevron");
        if (chev) chev.textContent = willCollapse ? "▸" : "▾";
      });
    });
  }

  /* ---- Tab 2: LLM Call Telemetry & Requested Commands ---- */
  function renderActionTab(traj, resolved) {
    const { step, matchedCall, rawResponse } = resolved;
    const cmds = step.commands || [];

    const modelName =
      step.model_name || (matchedCall && matchedCall.model_name) || "flash";
    const keySlot =
      step.key_slot_id || (matchedCall && matchedCall.key_slot_id) || "—";
    const callTag =
      step.call_tag || (matchedCall && matchedCall.call_tag) || `turn_${step.turn_idx}`;
    const finishReason =
      step.finish_reason || (matchedCall && matchedCall.finish_reason) || "STOP";
    const latency =
      step.llm_latency_ms || (matchedCall && matchedCall.latency_ms) || 0;
    const temp =
      matchedCall && matchedCall.temperature != null
        ? matchedCall.temperature
        : 0.2;
    const seedUsed =
      matchedCall && matchedCall.seed_used != null
        ? matchedCall.seed_used
        : "—";

    const alerts = [];
    if (step.completion_gate_triggered) {
      alerts.push(`
        <div class="banner banner-warn">
          <div>
            <strong>2-Step Completion Gate Triggered (<code>2_control_flow/completion_gate.txt</code>):</strong>
            The model requested <code>"task_complete": true</code> for the first time, so the harness withheld exit and injected the verification gate prompt into the next turn!
          </div>
        </div>
      `);
    }
    if (step.parser_feedback) {
      alerts.push(`
        <div class="banner banner-fail">
          <div>
            <strong>JSON Parser Feedback:</strong><br/>
            <code>${escapeHtml(step.parser_feedback)}</code>
          </div>
        </div>
      `);
    }

    const cmdsHtml =
      cmds.length === 0
        ? `<div class="prose-box" style="color:var(--ink-3)">0 shell commands requested on this turn (${
            step.requested_complete ? "requested task_complete=true" : "no-op"
          }).</div>`
        : `<div class="command-list">
            ${cmds
              .map(
                (c, idx) => `
              <div class="command-card">
                <div class="command-keys"><span style="color:var(--ink-terminal-dim);margin-right:8px">[#${
                  idx + 1
                }]</span>${fmtKeystrokes(c.keystrokes)}</div>
                <span class="badge badge-neutral" style="background:hsla(210,25%,95%,0.12);color:var(--ink-terminal);border:none">
                  wait ${Number(c.duration || 0).toFixed(1)}s
                </span>
              </div>
            `
              )
              .join("")}
          </div>`;

    return `
      ${alerts.join("")}

      <div class="call-meta-grid">
        <div class="meta-cell">
          <span class="meta-cell-label">Model</span>
          <span class="meta-cell-val" title="${escapeHtml(modelName)}">${escapeHtml(modelName)}</span>
        </div>
        <div class="meta-cell">
          <span class="meta-cell-label">API Key Slot</span>
          <span class="meta-cell-val">${escapeHtml(keySlot)}</span>
        </div>
        <div class="meta-cell">
          <span class="meta-cell-label">Prompt / Thought / Out</span>
          <span class="meta-cell-val" title="${
            Number(step.thoughts_tokens || 0) === 0
              ? "Thinking tokens disabled on rollout worker (flash_thinking_budget=0)"
              : "Prompt / Hidden Thoughts / Output tokens"
          }">${fmtInt(step.prompt_tokens)} / ${
      Number(step.thoughts_tokens || 0) === 0
        ? "0 (off)"
        : fmtInt(step.thoughts_tokens)
    } / ${fmtInt(step.completion_tokens)}</span>
        </div>
        <div class="meta-cell">
          <span class="meta-cell-label">LLM Latency</span>
          <span class="meta-cell-val">${latency ? Math.round(latency) + " ms" : "—"}</span>
        </div>
        <div class="meta-cell">
          <span class="meta-cell-label">Finish Reason</span>
          <span class="meta-cell-val">${escapeHtml(finishReason)}</span>
        </div>
        <div class="meta-cell">
          <span class="meta-cell-label">Temp / Seed</span>
          <span class="meta-cell-val">${escapeHtml(temp)} / ${escapeHtml(seedUsed)}</span>
        </div>
        <div class="meta-cell">
          <span class="meta-cell-label">task_complete</span>
          <span class="meta-cell-val">${step.requested_complete ? "true" : "false"}</span>
        </div>
        <div class="meta-cell">
          <span class="meta-cell-label">Call Tag</span>
          <span class="meta-cell-val" title="${escapeHtml(callTag)}">${escapeHtml(callTag)}</span>
        </div>
      </div>

      <div class="reasoning-grid">
        <div class="section-block" style="margin-bottom:0">
          <div class="section-header"><h3 class="section-title">Agent Analysis</h3></div>
          <div class="prose-box">${escapeHtml(step.analysis || "(empty)")}</div>
        </div>
        <div class="section-block" style="margin-bottom:0">
          <div class="section-header"><h3 class="section-title">Agent Plan</h3></div>
          <div class="prose-box">${escapeHtml(step.plan || "(empty)")}</div>
        </div>
      </div>

      <div class="section-block">
        <div class="section-header">
          <h3 class="section-title">Requested <code>tmux</code> Keystroke Calls (${cmds.length})</h3>
          <span style="font-size:11.5px;color:var(--ink-3);font-family:var(--font-mono)">
            exec_time=${step.command_exec_ms ? Math.round(step.command_exec_ms) + "ms" : "—"}
          </span>
        </div>
        ${cmdsHtml}
      </div>

      <div class="section-block">
        <div class="section-header">
          <h3 class="section-title">Raw Model Response Payload</h3>
          <button type="button" class="btn copy-raw-btn" data-copy-target="raw-resp-pre">Copy Raw Output</button>
        </div>
        <pre class="msg-body" id="raw-resp-pre" style="border:1px solid var(--border-subtle);border-radius:var(--radius-md)">${escapeHtml(
          rawResponse
        )}</pre>
      </div>
    `;
  }

  function bindCopyButtons() {
    document.querySelectorAll(".copy-raw-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const targetId = btn.getAttribute("data-copy-target");
        const el = document.getElementById(targetId);
        if (el && navigator.clipboard) {
          navigator.clipboard.writeText(el.textContent || "");
          const orig = btn.textContent;
          btn.textContent = "Copied!";
          setTimeout(() => {
            btn.textContent = orig;
          }, 1200);
        }
      });
    });
  }

  /* ---- Tab 3: Terminal Output vs Interceptor Observation ---- */
  function renderTerminalTab(traj, resolved) {
    const { step } = resolved;
    const rawLen = (step.raw_terminal_output || "").length;
    const intLen = (step.intercepted_terminal_output || "").length;
    const changed =
      (step.raw_terminal_output || "") !==
      (step.intercepted_terminal_output || "");

    return `
      <div class="section-block">
        <div class="section-header">
          <h3 class="section-title">Sandbox Execution &amp; Output Plumbing (Turn ${step.turn_idx})</h3>
          <span class="badge ${changed ? "badge-teal" : "badge-neutral"}">
            ${
              changed
                ? `Transformed (${fmtInt(rawLen)} -> ${fmtInt(intLen)} chars via interceptor / gate)`
                : `Identical (${fmtInt(rawLen)} chars)`
            }
          </span>
        </div>

        <div class="dual-terminal-grid">
          <div class="terminal-window">
            <div class="terminal-bar">
              <span>1. Fed Into Next Turn Context (<code>intercepted_terminal_output</code>)</span>
              <span>${fmtInt(intLen)} chars</span>
            </div>
            <pre class="terminal-pre">${escapeHtml(
              step.intercepted_terminal_output || "(empty observation)"
            )}</pre>
          </div>

          <div class="terminal-window">
            <div class="terminal-bar">
              <span>2. Unfiltered Docker <code>tmux</code> Pane (<code>raw_terminal_output</code>)</span>
              <span>${fmtInt(rawLen)} chars</span>
            </div>
            <pre class="terminal-pre">${escapeHtml(
              step.raw_terminal_output || "(empty raw tmux output)"
            )}</pre>
          </div>
        </div>
      </div>
    `;
  }

  /* ---- Growth Story View (Opened from `#growth-story-btn` in the Context Bar) ---- */
  function renderContextGrowthTab(traj, steps) {
    let peakPrompt = 0;
    let peakTurn = 1;
    let peakTurnTotal = 1;
    let sumPromptSent = 0;
    let anyThoughts = false;

    steps.forEach((s) => {
      const p = Number(s.prompt_tokens || 0);
      const t = Number(s.thoughts_tokens || 0);
      const tot = Number(s.total_tokens || p + t + Number(s.completion_tokens || 0));
      if (t > 0) anyThoughts = true;
      sumPromptSent += p;
      if (p > peakPrompt) {
        peakPrompt = p;
        peakTurn = s.turn_idx;
      }
      if (tot > peakTurnTotal) {
        peakTurnTotal = tot;
      }
    });

    const firstPrompt = steps.length ? Number(steps[0].prompt_tokens || 0) : 0;
    const lastPrompt = steps.length
      ? Number(steps[steps.length - 1].prompt_tokens || 0)
      : 0;
    const avgGrowthPerTurn =
      steps.length > 1
        ? Math.round((lastPrompt - firstPrompt) / (steps.length - 1))
        : 0;

    const curStep =
      steps[Math.min(Math.max(0, state.selectedStepIndex), steps.length - 1)];

    let runningPolicyTokens = 0;
    const rowsHtml = steps
      .map((s, idx) => {
        const pTok = Number(s.prompt_tokens || 0);
        const tTok = Number(s.thoughts_tokens || 0);
        const oTok = Number(s.completion_tokens || 0);
        const turnTot = pTok + tTok + oTok;
        runningPolicyTokens += turnTot;

        const prevPrompt = idx > 0 ? Number(steps[idx - 1].prompt_tokens || 0) : 0;
        const delta = idx === 0 ? pTok : pTok - prevPrompt;
        const prevOut =
          idx > 0 ? Number(steps[idx - 1].completion_tokens || 0) : 0;
        const userReplyEst = idx > 0 ? Math.max(0, delta - prevOut) : pTok;

        const deltaCls =
          idx > 0 && delta >= 3000
            ? "delta-pos-high"
            : idx > 0 && delta < 0
            ? "delta-neg"
            : "";
        const deltaTxt =
          idx === 0
            ? `${fmtInt(pTok)} (T1 init)`
            : `${delta >= 0 ? "+" : ""}${fmtInt(delta)}`;
        const sliceOriginTxt =
          idx === 0
            ? `msg #0 (System + Task)`
            : s.summarization_triggered || delta < 0
            ? `Compacted summary handoff`
            : `T${steps[idx - 1].turn_idx} out (~${fmtInt(
                prevOut
              )}) + T${s.turn_idx} reply (~${fmtInt(userReplyEst)})`;

        const pW = ((pTok / peakTurnTotal) * 100).toFixed(1);
        const tW = ((tTok / peakTurnTotal) * 100).toFixed(1);
        const oW = ((oTok / peakTurnTotal) * 100).toFixed(1);
        const ctxPct = ((pTok / CONTEXT_WINDOW_LIMIT) * 100).toFixed(1);

        const flags = [];
        if ((s.commands || []).length > 1) {
          flags.push(`<span class="badge badge-neutral">${s.commands.length} cmds</span>`);
        }
        if (s.completion_gate_triggered) {
          flags.push(`<span class="badge badge-warn">GATE</span>`);
        }
        if (s.summarization_triggered) {
          flags.push(`<span class="badge badge-teal">COMPACT</span>`);
        }
        if (s.parser_feedback) {
          flags.push(`<span class="badge badge-fail">PARSE</span>`);
        }

        const isSel = idx === state.selectedStepIndex;
        return `
          <tr class="clickable-row ${isSel ? "growth-row-active" : ""}" data-jump-step="${idx}">
            <td><strong>Turn ${s.turn_idx}</strong></td>
            <td><strong>${fmtInt(pTok)}</strong> <span style="color:var(--ink-3)">(${ctxPct}%)</span></td>
            <td class="${deltaCls}">${deltaTxt}</td>
            <td style="font-size:11px;color:var(--ink-2)">${escapeHtml(sliceOriginTxt)}</td>
            <td>+${fmtInt(oTok)}</td>
            <td>
              <div class="growth-bar-wrap">
                <div class="growth-bar-track" title="Prompt: ${fmtInt(pTok)}${
          anyThoughts ? ` | Thoughts: ${fmtInt(tTok)}` : ""
        } | Output: ${fmtInt(oTok)}">
                  <div class="bar-seg-prompt" style="width:${pW}%"></div>
                  ${
                    anyThoughts
                      ? `<div class="bar-seg-thought" style="width:${tW}%"></div>`
                      : ""
                  }
                  <div class="bar-seg-output" style="width:${oW}%"></div>
                </div>
              </div>
            </td>
            <td>${fmtInt(runningPolicyTokens)}</td>
            <td><div style="display:flex;gap:4px;flex-wrap:wrap">${flags.join("") || "—"}</div></td>
          </tr>
        `;
      })
      .join("");

    return `
      <div class="call-meta-grid">
        <div class="meta-cell">
          <span class="meta-cell-label">Turn 1 Initial Context</span>
          <span class="meta-cell-val">${fmtInt(firstPrompt)} tok</span>
        </div>
        <div class="meta-cell">
          <span class="meta-cell-label">Peak Single-Turn Context</span>
          <span class="meta-cell-val">${fmtInt(peakPrompt)} tok (T${peakTurn}, ${((peakPrompt / CONTEXT_WINDOW_LIMIT) * 100).toFixed(1)}%)</span>
        </div>
        <div class="meta-cell">
          <span class="meta-cell-label">Avg Context Growth / Turn</span>
          <span class="meta-cell-val">${avgGrowthPerTurn >= 0 ? "+" : ""}${fmtInt(avgGrowthPerTurn)} tok/turn</span>
        </div>
        <div class="meta-cell">
          <span class="meta-cell-label">Cumulative Prompt Tokens Re-Sent</span>
          <span class="meta-cell-val">${fmtInt(sumPromptSent)} tok</span>
        </div>
        <div class="meta-cell">
          <span class="meta-cell-label">3-Step Compactions</span>
          <span class="meta-cell-val">${traj.summarization_count || 0}</span>
        </div>
      </div>

      <div class="section-block">
        <div class="section-header">
          <h3 class="section-title">Turn-by-Turn Context Growth Story (Click any row to open that turn's Context Window)</h3>
          <div class="turn-dist-meta">
            <span class="legend-inline"><span class="legend-swatch bar-seg-prompt"></span>Prompt Input</span>
            ${
              anyThoughts
                ? `<span class="legend-inline"><span class="legend-swatch bar-seg-thought"></span>Thoughts</span>`
                : ""
            }
            <span class="legend-inline"><span class="legend-swatch bar-seg-output"></span>Model Output</span>
            ${
              curStep
                ? `<button type="button" class="btn btn-xs" id="back-to-turn-tabs-btn">&larr; Back to Turn ${curStep.turn_idx} Tabs</button>`
                : ""
            }
          </div>
        </div>
        <div class="data-card" style="padding:0;overflow-x:auto">
          <table class="data-table">
            <thead>
              <tr>
                <th>Turn</th>
                <th>Prompt Context (% of 128k)</th>
                <th>Added Slice (&Delta;)</th>
                <th>Slice Breakdown (Model T<sub>k-1</sub> Out + User T<sub>k</sub> Reply)</th>
                <th>Turn Out</th>
                <th style="min-width:185px">Turn Token Profile</th>
                <th>Cumul. Policy</th>
                <th>Events</th>
              </tr>
            </thead>
            <tbody>${rowsHtml}</tbody>
          </table>
        </div>
      </div>
    `;
  }

  function bindGrowthTableControls() {
    const backBtn = document.getElementById("back-to-turn-tabs-btn");
    if (backBtn) {
      backBtn.addEventListener("click", () => {
        state.showGrowthStory = false;
        renderTrajectoryView(false);
      });
    }
    document.querySelectorAll("[data-jump-step]").forEach((row) => {
      row.addEventListener("click", () => {
        state.selectedStepIndex = Number(row.getAttribute("data-jump-step"));
        state.showGrowthStory = false;
        renderTrajectoryView(false);
      });
    });
  }

  /* ---- Post-Rollout Verifier & Active 5-Locus Editable Files (Shown ONLY on Verifier Step) ---- */
  function renderVerifierAndEditableTab(traj) {
    const edFiles =
      (state.trajectoryPayload && state.trajectoryPayload.editable_files) || {};
    const edEntries = Object.entries(edFiles);
    const isRunning = traj.status === "running";
    const isVerifying = traj.status === "verifying";

    let bannerHtml = "";
    if (isRunning) {
      bannerHtml = `
        <div class="banner banner-live">
          <div>
            <strong>Agent Rollout Still Running (Turn ${(traj.steps || []).length + 1}):</strong>
            <code>/tests/verify.sh</code> has NOT been mounted yet (zero test leakage during rollout).
            It will execute automatically as soon as <code>harness.solve()</code> finishes.
          </div>
        </div>
      `;
    } else if (isVerifying) {
      bannerHtml = `
        <div class="banner banner-live">
          <div>
            <strong>Isolated Post-Rollout Verifier Running Now:</strong>
            <code>harness.solve()</code> finished after ${(traj.steps || []).length} turn(s).
            Executing <code>/tests/verify.sh</code> inside Docker&hellip;
          </div>
        </div>
      `;
    } else {
      bannerHtml = `
        <div class="banner ${traj.passed ? "banner-pass" : "banner-fail"}">
          <div>
            <strong>Post-Rollout Isolated Verifier (${
              traj.passed ? "PASSED" : "FAILED"
            } &middot; reward=${Number(traj.reward).toFixed(2)}):</strong>
            <code>/tests</code> was mounted and executed <em>after</em> <code>harness.solve()</code> exited
            (exit_code=${traj.verifier_return_code || 0}, duration=${fmtSec(
        traj.verifier_duration_sec
      )}).
          </div>
        </div>
      `;
    }

    const verLog =
      traj.verifier_full_log ||
      traj.verification_message ||
      "(No verifier log recorded yet)";

    return `
      ${bannerHtml}

      <div class="section-block">
        <div class="section-header">
          <h3 class="section-title">Verifier Output (<code>verify.sh</code> / <code>pytest</code>)</h3>
        </div>
        <div class="terminal-window">
          <div class="terminal-bar">
            <span>/tests/verify.sh</span>
            <span>${
              isRunning || isVerifying
                ? escapeHtml(traj.status.toUpperCase())
                : `reward=${Number(traj.reward).toFixed(2)}`
            }</span>
          </div>
          <pre class="terminal-pre">${escapeHtml(verLog)}</pre>
        </div>
      </div>

      <div class="section-block">
        <div class="section-header">
          <h3 class="section-title">Task Instruction (<code>instruction.md</code>)</h3>
        </div>
        <div class="prose-box" style="font-family:var(--font-mono);font-size:12px">${escapeHtml(
          traj.instruction ||
            "(Task instruction appears inside Turn 1 Context Window)"
        )}</div>
      </div>

      <div class="section-block">
        <div class="section-header">
          <h3 class="section-title">Active Harness Editable Loci Snapshot (<code>${escapeHtml(
            traj.harness_version
          )}</code> &mdash; ${edEntries.length} files)</h3>
          <span style="font-size:11.5px;color:var(--ink-3);font-family:var(--font-mono)">${escapeHtml(
            (state.trajectoryPayload && state.trajectoryPayload.editable_dir) ||
              ""
          )}</span>
        </div>
        <div class="msg-stack" id="editable-files-stack">
          ${edEntries
            .map(
              ([relPath, content], idx) => `
            <article class="msg-card ${idx > 1 ? "collapsed" : ""}">
              <div class="msg-card-header">
                <div class="msg-role-group">
                  <span class="msg-chevron">${idx > 1 ? "▸" : "▾"}</span>
                  <span class="badge badge-neutral">${escapeHtml(relPath)}</span>
                  <span class="msg-collapsed-preview">${escapeHtml(
                    oneLineSnippet(content)
                  )}</span>
                </div>
                <span style="font-family:var(--font-mono);font-size:11px;color:var(--ink-3)">
                  ${fmtInt(content.length)} chars &middot; click to fold
                </span>
              </div>
              <pre class="msg-body">${escapeHtml(content)}</pre>
            </article>
          `
            )
            .join("")}
        </div>
      </div>
    `;
  }

  function bindEditableFileToggles() {
    document
      .querySelectorAll("#editable-files-stack .msg-card-header")
      .forEach((hdr) => {
        hdr.addEventListener("click", () => {
          const card = hdr.parentElement;
          const willCollapse = !card.classList.contains("collapsed");
          card.classList.toggle("collapsed", willCollapse);
          const chev = hdr.querySelector(".msg-chevron");
          if (chev) chev.textContent = willCollapse ? "▸" : "▾";
        });
      });
  }

  /* ------------------------------------------------------------------------
     Rendering: Experiment-Wide Views (Rounds & Diffs / API & Key Pool)
     ------------------------------------------------------------------------ */

  function saveCollapsedRounds() {
    try {
      localStorage.setItem(
        "rrsi_ui_collapsed_rounds",
        JSON.stringify(Array.from(state.collapsedRounds))
      );
    } catch (_) {}
  }

  function classifyMetaRole(callTag) {
    const t = String(callTag || "");
    if (t.startsWith("propose:")) return "propose";
    if (t.startsWith("critic:")) return "critic";
    if (t.startsWith("analyze:")) return "analyze";
    if (t.startsWith("pruner:")) return "pruner";
    if (t.startsWith("summarize:")) return "summarize";
    return "other";
  }

  function metaRoleLabel(role) {
    if (role === "propose") return "PROPOSER";
    if (role === "critic") return "LEAKAGE CRITIC";
    if (role === "analyze") return "TRAJECTORY ANALYST";
    if (role === "pruner") return "PRUNER";
    if (role === "summarize") return "COMPACTION";
    return "META-LLM";
  }

  function metaRoleBadgeClass(role) {
    if (role === "propose") return "badge-pass";
    if (role === "critic") return "badge-teal";
    if (role === "analyze") return "badge-amber";
    return "badge-neutral";
  }

  function renderRrsiTurnDrawerHtml(mc, drawerKey, titleLabel, subtitleHint) {
    if (!mc) return "";
    const isExpanded = state.expandedDrawers.has(drawerKey);
    const role = classifyMetaRole(mc.call_tag);
    const reqMsgs = Array.isArray(mc.request_messages) ? mc.request_messages : [];
    const reqText = reqMsgs
      .map((m, idx) =>
        reqMsgs.length > 1
          ? `[Message ${idx + 1} · ${m.role || "user"}]\n${m.content || ""}`
          : String(m.content || "")
      )
      .join("\n\n---\n\n");
    const isRecon = Boolean(mc.reconstructed);
    const tokSummary = isRecon
      ? `<span class="badge badge-neutral">reconstructed from round artifact</span>`
      : `<span>${fmtInt(mc.prompt_tokens || 0)} in / ${fmtInt(
          mc.thoughts_tokens || 0
        )} thk / ${fmtInt(mc.completion_tokens || 0)} out (${fmtInt(
          mc.total_tokens || 0
        )} tok) &middot; ${(Number(mc.latency_ms || 0) / 1000).toFixed(1)}s</span>`;

    return `
      <div class="rrsi-call-drawer ${isExpanded ? "" : "collapsed"}" data-drawer-key="${escapeHtml(
      drawerKey
    )}">
        <button type="button" class="rrsi-call-drawer-hdr">
          <div class="rrsi-call-left">
            <span class="msg-chevron">${isExpanded ? "▾" : "▸"}</span>
            <span class="badge ${metaRoleBadgeClass(role)}">${escapeHtml(
      titleLabel || metaRoleLabel(role)
    )}</span>
            <code class="rrsi-call-tag">${escapeHtml(mc.call_tag || "")}</code>
            <span class="rrsi-call-model">${escapeHtml(
              mc.model_name || mc.tier || ""
            )}${
      mc.key_slot_id && mc.key_slot_id !== "artifact"
        ? ` via ${escapeHtml(mc.key_slot_id)}`
        : ""
    }</span>
            ${
              subtitleHint
                ? `<span class="rrsi-call-hint">${escapeHtml(subtitleHint)}</span>`
                : ""
            }
          </div>
          <div class="rrsi-call-right">
            ${tokSummary}
          </div>
        </button>
        <div class="rrsi-call-drawer-body">
          <div class="rrsi-call-pane">
            <div class="rrsi-call-pane-title">REQUEST PROMPT SENT TO ${escapeHtml(
              (mc.model_name || role).toUpperCase()
            )}</div>
            <pre class="rrsi-call-pre">${escapeHtml(reqText)}</pre>
          </div>
          <div class="rrsi-call-pane">
            <div class="rrsi-call-pane-title">RAW MODEL OUTPUT (${escapeHtml(
              mc.call_tag || ""
            )})</div>
            <pre class="rrsi-call-pre">${escapeHtml(mc.response_text || "")}</pre>
          </div>
        </div>
      </div>
    `;
  }

  function renderRoundsView(preserveScroll = false) {
    const det = state.experimentDetail;
    if (!det) {
      dom.roundsScroll.innerHTML = `<div class="empty-state"><h2>No Experiment Loaded</h2></div>`;
      return;
    }
    const expName = det.experiment_name || state.selectedExperimentName || "_";
    const audit = det.audit_log || [];
    const patches = det.round_patches || [];
    const blind = det.blind_eval || {};
    const metaCalls = det.meta_llm_calls || [];

    const sig = JSON.stringify({
      exp: expName,
      aLen: audit.length,
      pLen: patches.length,
      sLens: patches.map((p) => (p.slots || []).length),
      mLen: metaCalls.length,
      bLen: (blind.champion_vs_base_patch || "").length,
    });
    if (preserveScroll && sig === state.lastRoundsSig && dom.roundsScroll.children.length > 0) {
      return;
    }
    state.lastRoundsSig = sig;
    const prevScrollTop = preserveScroll ? dom.roundsScroll.scrollTop : 0;

    if (
      audit.length === 0 &&
      patches.length === 0 &&
      !blind.champion_vs_base_patch
    ) {
      dom.roundsScroll.innerHTML = `
        <div class="empty-state">
          <h2>Single-Run Experiment (No Evolution Rounds)</h2>
          <p>Run <code>--mode train</code> or <code>--mode demo</code> to inspect Proposer hypotheses, Leakage Critic verdicts, and unified Git diffs across rounds.</p>
        </div>
      `;
      return;
    }

    // Auto-compact older rounds by default on first open when there are multiple rounds so the latest round is immediately visible!
    if (patches.length > 1 && !state.initializedRoundDefaultsForExp.has(expName)) {
      state.initializedRoundDefaultsForExp.add(expName);
      for (let i = 0; i < patches.length - 1; i++) {
        state.collapsedRounds.add(`${expName}:${patches[i].round_dir}`);
      }
      saveCollapsedRounds();
    }

    const rrsiArchitectCallsCount = metaCalls.filter((mc) => {
      const r = classifyMetaRole(mc.call_tag);
      return r === "propose" || r === "critic" || r === "analyze" || r === "pruner";
    }).length;

    const auditRows = audit
      .map((a) => {
        const badge = a.promoted_to_incumbent
          ? `<span class="badge badge-pass">CHAMPION</span>`
          : a.accepted
          ? `<span class="badge badge-teal">ADMISSIBLE</span>`
          : `<span class="badge badge-fail">REJECTED</span>`;
        const dcPct =
          typeof a.delta_c === "number"
            ? `${a.delta_c >= 0 ? "+" : ""}${(a.delta_c * 100).toFixed(1)}%`
            : "—";
        const rDir = `round_${String(a.iteration || 0).padStart(2, "0")}`;
        return `
          <tr class="clickable-row audit-jump-row" data-jump-round="${escapeHtml(
            rDir
          )}" data-jump-cand="${escapeHtml(a.candidate_version || "")}" title="Click to expand & jump to ${escapeHtml(
          a.candidate_version || ""
        )} diff & RRSI calls">
            <td>R${a.iteration}.${a.candidate_slot}</td>
            <td>${escapeHtml(a.parent_version)} &rarr; <strong>${escapeHtml(
          a.candidate_version
        )}</strong></td>
            <td>${badge}</td>
            <td>${escapeHtml(
              (
                a.actually_changed_loci ||
                a.actually_changed_components ||
                []
              ).join(", ") || "none"
            )}</td>
            <td>${Number(a.incumbent_evolve_reward || 0).toFixed(
              3
            )} &rarr; ${Number(a.evolve_mean_reward || 0).toFixed(3)} (${
          a.delta_s >= 0 ? "+" : ""
        }${Number(a.delta_s || 0).toFixed(3)})</td>
            <td>${dcPct}</td>
            <td>${Number(a.leakage_score || 0).toFixed(2)}</td>
            <td style="font-family:var(--font-sans)">${escapeHtml(
              a.rejection_reason || ""
            )}</td>
          </tr>
        `;
      })
      .join("");

    const patchesHtml = patches
      .map((rp) => {
        const rKey = `${expName}:${rp.round_dir}`;
        const isRoundCollapsed = state.collapsedRounds.has(rKey);
        const slots = rp.slots || [];

        // Summarize round outcome for compact header
        let champCand = null;
        let admCount = 0;
        slots.forEach((sl) => {
          const ae = sl.audit_entry || {};
          if (ae.promoted_to_incumbent) champCand = ae;
          else if (ae.accepted) admCount += 1;
        });

        let roundOutcomeBadge = `<span class="badge badge-neutral">${slots.length} slot${
          slots.length === 1 ? "" : "s"
        }</span>`;
        if (champCand) {
          roundOutcomeBadge = `<span class="badge badge-pass">CHAMPION ${escapeHtml(
            champCand.candidate_version || ""
          )} (${Number(champCand.evolve_mean_reward || 0).toFixed(3)}, ${
            champCand.delta_s >= 0 ? "+" : ""
          }${Number(champCand.delta_s || 0).toFixed(3)})</span>`;
        } else if (admCount > 0) {
          roundOutcomeBadge = `<span class="badge badge-teal">${admCount} ADMISSIBLE</span>`;
        } else if (slots.length > 0) {
          roundOutcomeBadge = `<span class="badge badge-fail">${slots.length} REJECTED</span>`;
        }

        const transitionsLabel = slots
          .map(
            (sl) =>
              `${sl.parent_version || "?"} → ${
                sl.candidate_version || sl.slot_name
              }`
          )
          .join(" · ");

        const diagPatterns = Array.isArray(
          rp.analyst_diagnosis && rp.analyst_diagnosis.cross_task_patterns
        )
          ? rp.analyst_diagnosis.cross_task_patterns
          : [];
        const analystDrawerKey = `${expName}:${rp.round_dir}:analyst`;
        const analystHint =
          diagPatterns.length > 0
            ? `${diagPatterns.length} failure pattern${
                diagPatterns.length === 1 ? "" : "s"
              } diagnosed`
            : "";
        const analystHtml = rp.analyst_call
          ? renderRrsiTurnDrawerHtml(
              rp.analyst_call,
              analystDrawerKey,
              "ANALYST TURN",
              analystHint
            )
          : "";

        const slotBlocks = slots
          .map((sl) => {
            const sKey = `${expName}:${rp.round_dir}:${sl.slot_name}`;
            const isSlotCollapsed = state.collapsedSlots.has(sKey);
            const diffKey = `${expName}:${rp.round_dir}:${sl.slot_name}:diff`;
            const isDiffCollapsed = state.collapsedDiffs.has(diffKey);
            const ae = sl.audit_entry || {};
            const sBadge = ae.promoted_to_incumbent
              ? `<span class="badge badge-pass">CHAMPION</span>`
              : ae.accepted
              ? `<span class="badge badge-teal">ADMISSIBLE</span>`
              : Object.keys(ae).length > 0
              ? `<span class="badge badge-fail">REJECTED</span>`
              : `<span class="badge badge-neutral">IN PROGRESS</span>`;

            const mutSummary =
              ae.mutation_summary ||
              (sl.state_meta && sl.state_meta.mutation_summary) ||
              "";
            const lociList = (
              ae.actually_changed_loci ||
              ae.actually_changed_components ||
              []
            ).join(", ");
            const scoreStr =
              typeof ae.evolve_mean_reward === "number"
                ? `${Number(ae.incumbent_evolve_reward || 0).toFixed(
                    3
                  )} → ${Number(ae.evolve_mean_reward || 0).toFixed(3)} (${
                    ae.delta_s >= 0 ? "+" : ""
                  }${Number(ae.delta_s || 0).toFixed(3)})`
                : "";
            const costStr =
              typeof ae.delta_c === "number"
                ? `ΔC ${ae.delta_c >= 0 ? "+" : ""}${(ae.delta_c * 100).toFixed(
                    1
                  )}%`
                : "";

            const propDrawer = renderRrsiTurnDrawerHtml(
              sl.proposer_call,
              `${sKey}:proposer`,
              "PROPOSER TURN",
              lociList ? `edited: ${lociList}` : ""
            );
            const critHint =
              typeof ae.leakage_score === "number"
                ? `leakage=${Number(ae.leakage_score).toFixed(2)}`
                : "";
            const critDrawer = renderRrsiTurnDrawerHtml(
              sl.critic_call,
              `${sKey}:critic`,
              "CRITIC TURN",
              critHint
            );
            const prunerDrawers = (sl.pruner_calls || [])
              .map((pc, pIdx) =>
                renderRrsiTurnDrawerHtml(
                  pc,
                  `${sKey}:pruner:${pIdx}`,
                  "PRUNER TURN",
                  ""
                )
              )
              .join("");

            const diffLinesCount = sl.diff_patch
              ? sl.diff_patch.split("\n").length
              : 0;

            return `
              <div class="slot-card ${isSlotCollapsed ? "collapsed" : ""}" id="slot-card-${escapeHtml(
              rp.round_dir
            )}-${escapeHtml(
              sl.candidate_version || sl.slot_name
            )}" data-slot-key="${escapeHtml(sKey)}">
                <button type="button" class="slot-card-header">
                  <div class="slot-hdr-left">
                    <span class="msg-chevron">${isSlotCollapsed ? "▸" : "▾"}</span>
                    <strong>${escapeHtml(sl.slot_name)}</strong>
                    ${
                      sl.candidate_version
                        ? `<span class="slot-transition">${escapeHtml(
                            sl.parent_version || "H0"
                          )} &rarr; <strong>${escapeHtml(
                            sl.candidate_version
                          )}</strong></span>`
                        : ""
                    }
                    ${sBadge}
                    ${
                      lociList
                        ? `<span class="badge badge-neutral">${escapeHtml(
                            lociList
                          )}</span>`
                        : ""
                    }
                  </div>
                  <div class="slot-hdr-right">
                    ${scoreStr ? `<span>${escapeHtml(scoreStr)}</span>` : ""}
                    ${costStr ? `<span>&middot; ${escapeHtml(costStr)}</span>` : ""}
                  </div>
                </button>
                <div class="slot-card-body">
                  ${
                    mutSummary
                      ? `<div class="slot-mutation-summary">${escapeHtml(
                          mutSummary
                        )}</div>`
                      : ""
                  }
                  <div class="rrsi-calls-group">
                    ${propDrawer}
                    ${critDrawer}
                    ${prunerDrawers}
                  </div>
                  <div class="slot-diff-section ${
                    isDiffCollapsed ? "collapsed" : ""
                  }" data-diff-key="${escapeHtml(diffKey)}">
                    <button type="button" class="slot-diff-hdr">
                      <span><span class="msg-chevron">${
                        isDiffCollapsed ? "▸" : "▾"
                      }</span> Unified Git Diff vs ${escapeHtml(
              sl.parent_version || "Parent"
            )}</span>
                      <span class="slot-diff-meta">${diffLinesCount} lines &middot; click to ${
              isDiffCollapsed ? "expand" : "compact"
            }</span>
                    </button>
                    <div class="slot-diff-body">
                      ${renderUnifiedDiffHtml(sl.diff_patch)}
                    </div>
                  </div>
                </div>
              </div>
            `;
          })
          .join("");

        return `
          <section class="data-card round-card ${
            isRoundCollapsed ? "collapsed" : ""
          }" id="round-card-${escapeHtml(
          rp.round_dir
        )}" data-round-key="${escapeHtml(rKey)}">
            <button type="button" class="round-card-header">
              <div class="round-hdr-left">
                <span class="msg-chevron">${isRoundCollapsed ? "▸" : "▾"}</span>
                <span class="round-title">${escapeHtml(rp.round_dir)}</span>
                ${
                  transitionsLabel
                    ? `<span class="round-transitions">${escapeHtml(
                        transitionsLabel
                      )}</span>`
                    : ""
                }
                ${roundOutcomeBadge}
              </div>
              <div class="round-hdr-right">
                <span>${
                  (rp.analyst_call ? 1 : 0) +
                  slots.reduce(
                    (acc, s) =>
                      acc +
                      (s.proposer_call ? 1 : 0) +
                      (s.critic_call ? 1 : 0) +
                      ((s.pruner_calls || []).length || 0),
                    0
                  )
                } RRSI calls &middot; click to ${
          isRoundCollapsed ? "expand" : "compact"
        }</span>
              </div>
            </button>
            <div class="round-card-body">
              ${analystHtml}
              ${slotBlocks}
            </div>
          </section>
        `;
      })
      .join("");

    const blindHtml = blind.champion_vs_base_patch
      ? `
        <div class="data-card">
          <h3 class="section-title" style="margin-bottom:10px">Blind Test Evaluation: Champion vs Base H0 Patch</h3>
          ${renderUnifiedDiffHtml(blind.champion_vs_base_patch)}
        </div>
      `
      : "";

    dom.roundsScroll.innerHTML = `
      <div class="rounds-toolbar">
        <div class="rounds-toolbar-left">
          <strong>${patches.length} Evolution Round${
      patches.length === 1 ? "" : "s"
    }</strong>
          <span class="rounds-toolbar-sub">&middot; ${
            audit.length
          } candidate evaluations &middot; ${rrsiArchitectCallsCount} RRSI Analyst / Proposer / Critic turns</span>
        </div>
        <div class="rounds-toolbar-actions">
          <button type="button" class="btn btn-sm" id="rounds-compact-older-btn" title="Compact earlier rounds and expand only the latest round">Latest Round Only</button>
          <button type="button" class="btn btn-sm" id="rounds-compact-all-btn" title="Collapse every round card so you can jump straight to any round">Compact All Rounds</button>
          <button type="button" class="btn btn-sm" id="rounds-expand-all-btn" title="Expand every round and candidate diff">Expand All Rounds</button>
          <button type="button" class="btn btn-sm" id="rounds-compact-diffs-btn" title="Fold or unfold all unified diff blocks while keeping RRSI Proposer/Critic headers visible">Compact Diffs</button>
        </div>
      </div>

      <div class="data-card round-card ${
        state.auditLedgerCollapsed ? "collapsed" : ""
      }" id="audit-ledger-card">
        <button type="button" class="round-card-header" id="audit-ledger-hdr">
          <div class="round-hdr-left">
            <span class="msg-chevron">${
              state.auditLedgerCollapsed ? "▸" : "▾"
            }</span>
            <span class="round-title">RRSI Algorithm 2 Candidate Audit Ledger (${
              audit.length
            })</span>
            <span class="round-transitions">Click any candidate row to jump straight to its RRSI calls &amp; diff</span>
          </div>
          <div class="round-hdr-right">
            <span>click to ${
              state.auditLedgerCollapsed ? "expand" : "compact"
            }</span>
          </div>
        </button>
        <div class="round-card-body">
          <div style="overflow-x:auto">
            <table class="data-table">
              <thead>
                <tr>
                  <th>Slot</th>
                  <th>Transition</th>
                  <th>Decision</th>
                  <th>Edited Loci</th>
                  <th>Train Score (&Delta;S)</th>
                  <th>&Delta;Tokens</th>
                  <th>Leakage</th>
                  <th>Gate Reason</th>
                </tr>
              </thead>
              <tbody>${auditRows}</tbody>
            </table>
          </div>
        </div>
      </div>
      ${blindHtml}
      ${patchesHtml}
    `;

    // Bind toolbar actions
    const compactAllBtn = document.getElementById("rounds-compact-all-btn");
    if (compactAllBtn) {
      compactAllBtn.addEventListener("click", () => {
        patches.forEach((rp) =>
          state.collapsedRounds.add(`${expName}:${rp.round_dir}`)
        );
        saveCollapsedRounds();
        state.lastRoundsSig = "";
        renderRoundsView(true);
      });
    }

    const expandAllBtn = document.getElementById("rounds-expand-all-btn");
    if (expandAllBtn) {
      expandAllBtn.addEventListener("click", () => {
        patches.forEach((rp) => {
          state.collapsedRounds.delete(`${expName}:${rp.round_dir}`);
          (rp.slots || []).forEach((sl) => {
            state.collapsedSlots.delete(
              `${expName}:${rp.round_dir}:${sl.slot_name}`
            );
            state.collapsedDiffs.delete(
              `${expName}:${rp.round_dir}:${sl.slot_name}:diff`
            );
          });
        });
        saveCollapsedRounds();
        state.lastRoundsSig = "";
        renderRoundsView(true);
      });
    }

    const compactOlderBtn = document.getElementById("rounds-compact-older-btn");
    if (compactOlderBtn) {
      compactOlderBtn.addEventListener("click", () => {
        patches.forEach((rp, idx) => {
          const k = `${expName}:${rp.round_dir}`;
          if (idx < patches.length - 1) state.collapsedRounds.add(k);
          else state.collapsedRounds.delete(k);
        });
        saveCollapsedRounds();
        state.lastRoundsSig = "";
        renderRoundsView(false);
        const latestEl =
          patches.length > 0
            ? document.getElementById(
                `round-card-${patches[patches.length - 1].round_dir}`
              )
            : null;
        if (latestEl) latestEl.scrollIntoView({ behavior: "smooth", block: "start" });
      });
    }

    const compactDiffsBtn = document.getElementById("rounds-compact-diffs-btn");
    if (compactDiffsBtn) {
      compactDiffsBtn.addEventListener("click", () => {
        const allDiffKeys = [];
        patches.forEach((rp) => {
          (rp.slots || []).forEach((sl) => {
            allDiffKeys.push(
              `${expName}:${rp.round_dir}:${sl.slot_name}:diff`
            );
          });
        });
        const anyExpanded = allDiffKeys.some(
          (k) => !state.collapsedDiffs.has(k)
        );
        allDiffKeys.forEach((k) => {
          if (anyExpanded) state.collapsedDiffs.add(k);
          else state.collapsedDiffs.delete(k);
        });
        state.lastRoundsSig = "";
        renderRoundsView(true);
      });
    }

    const auditHdr = document.getElementById("audit-ledger-hdr");
    if (auditHdr) {
      auditHdr.addEventListener("click", () => {
        state.auditLedgerCollapsed = !state.auditLedgerCollapsed;
        const card = document.getElementById("audit-ledger-card");
        if (card) card.classList.toggle("collapsed", state.auditLedgerCollapsed);
        const chev = auditHdr.querySelector(".msg-chevron");
        if (chev) chev.textContent = state.auditLedgerCollapsed ? "▸" : "▾";
      });
    }

    // Click any row in Audit Ledger -> uncollapse round & slot and jump right to it!
    dom.roundsScroll.querySelectorAll(".audit-jump-row").forEach((row) => {
      row.addEventListener("click", () => {
        const rDir = row.getAttribute("data-jump-round");
        const cand = row.getAttribute("data-jump-cand");
        if (!rDir) return;
        state.collapsedRounds.delete(`${expName}:${rDir}`);
        saveCollapsedRounds();
        const rp = patches.find((p) => p.round_dir === rDir);
        if (rp) {
          (rp.slots || []).forEach((sl) => {
            if (!cand || sl.candidate_version === cand) {
              state.collapsedSlots.delete(
                `${expName}:${rDir}:${sl.slot_name}`
              );
            }
          });
        }
        state.lastRoundsSig = "";
        renderRoundsView(true);
        const targetEl =
          document.getElementById(`slot-card-${rDir}-${cand}`) ||
          document.getElementById(`round-card-${rDir}`);
        if (targetEl) {
          targetEl.scrollIntoView({ behavior: "smooth", block: "start" });
        }
      });
    });

    // Bind Round headers
    dom.roundsScroll
      .querySelectorAll(".round-card[data-round-key] > .round-card-header")
      .forEach((hdr) => {
        hdr.addEventListener("click", () => {
          const card = hdr.parentElement;
          const rKey = card.getAttribute("data-round-key");
          const nowCollapsed = !card.classList.contains("collapsed");
          card.classList.toggle("collapsed", nowCollapsed);
          if (nowCollapsed) state.collapsedRounds.add(rKey);
          else state.collapsedRounds.delete(rKey);
          saveCollapsedRounds();
          const chev = hdr.querySelector(".msg-chevron");
          if (chev) chev.textContent = nowCollapsed ? "▸" : "▾";
        });
      });

    // Bind Slot headers
    dom.roundsScroll.querySelectorAll(".slot-card-header").forEach((hdr) => {
      hdr.addEventListener("click", () => {
        const card = hdr.parentElement;
        const sKey = card.getAttribute("data-slot-key");
        const nowCollapsed = !card.classList.contains("collapsed");
        card.classList.toggle("collapsed", nowCollapsed);
        if (nowCollapsed) state.collapsedSlots.add(sKey);
        else state.collapsedSlots.delete(sKey);
        const chev = hdr.querySelector(".msg-chevron");
        if (chev) chev.textContent = nowCollapsed ? "▸" : "▾";
      });
    });

    // Bind Diff fold headers
    dom.roundsScroll.querySelectorAll(".slot-diff-hdr").forEach((hdr) => {
      hdr.addEventListener("click", () => {
        const sec = hdr.parentElement;
        const dKey = sec.getAttribute("data-diff-key");
        const nowCollapsed = !sec.classList.contains("collapsed");
        sec.classList.toggle("collapsed", nowCollapsed);
        if (nowCollapsed) state.collapsedDiffs.add(dKey);
        else state.collapsedDiffs.delete(dKey);
        const chev = hdr.querySelector(".msg-chevron");
        if (chev) chev.textContent = nowCollapsed ? "▸" : "▾";
      });
    });

    // Bind RRSI Turn Drawers (Analyst / Proposer / Critic / Pruner)
    dom.roundsScroll.querySelectorAll(".rrsi-call-drawer-hdr").forEach((hdr) => {
      hdr.addEventListener("click", () => {
        const drawer = hdr.parentElement;
        const dKey = drawer.getAttribute("data-drawer-key");
        const willCollapse = !drawer.classList.contains("collapsed");
        drawer.classList.toggle("collapsed", willCollapse);
        if (willCollapse) state.expandedDrawers.delete(dKey);
        else state.expandedDrawers.add(dKey);
        const chev = hdr.querySelector(".msg-chevron");
        if (chev) chev.textContent = willCollapse ? "▸" : "▾";
      });
    });

    if (preserveScroll) {
      dom.roundsScroll.scrollTop = prevScrollTop;
    }
  }

  function renderRrsiCallsView(preserveScroll = false) {
    const det = state.experimentDetail;
    if (!det) {
      dom.callsScroll.innerHTML = `<div class="empty-state"><h2>No Experiment Loaded</h2></div>`;
      return;
    }

    const expName = det.experiment_name || state.selectedExperimentName || "_";
    const metaCalls = det.meta_llm_calls || [];

    const sig = JSON.stringify({
      exp: expName,
      mLen: metaCalls.length,
      filter: state.metaRoleFilter,
    });
    if (
      preserveScroll &&
      sig === state.lastCallsSig &&
      dom.callsScroll.children.length > 0
    ) {
      return;
    }
    state.lastCallsSig = sig;
    const prevScrollTop = preserveScroll ? dom.callsScroll.scrollTop : 0;

    const counts = {
      all: metaCalls.length,
      propose: 0,
      critic: 0,
      analyze: 0,
      summarize: 0,
    };
    metaCalls.forEach((mc) => {
      const r = classifyMetaRole(mc.call_tag);
      if (counts[r] !== undefined) counts[r] += 1;
    });

    const filteredMeta = metaCalls.filter((mc) => {
      if (state.metaRoleFilter === "all") return true;
      return classifyMetaRole(mc.call_tag) === state.metaRoleFilter;
    });

    const metaCards =
      filteredMeta.length === 0
        ? `<div style="color:var(--ink-3);font-size:12.5px;padding:8px 2px">No matching RRSI calls for filter <code>${escapeHtml(
            state.metaRoleFilter
          )}</code> in this run.</div>`
        : filteredMeta
            .map((mc, idx) => {
              const role = classifyMetaRole(mc.call_tag);
              const mKey = `${expName}:${mc.call_tag || idx}:${
                mc.timestamp_utc || idx
              }`;
              const isExp = state.expandedMetaCalls.has(mKey);
              const reqMsgs = Array.isArray(mc.request_messages)
                ? mc.request_messages
                : [];
              const reqText = reqMsgs
                .map((m, mIdx) =>
                  reqMsgs.length > 1
                    ? `[Message ${mIdx + 1} · ${m.role || "user"}]\n${
                        m.content || ""
                      }`
                    : String(m.content || "")
                )
                .join("\n\n---\n\n");
              return `
            <article class="msg-card ${
              isExp ? "" : "collapsed"
            }" data-meta-key="${escapeHtml(mKey)}">
              <div class="msg-card-header meta-call-hdr">
                <div class="msg-role-group">
                  <span class="msg-chevron">${isExp ? "▾" : "▸"}</span>
                  <span class="badge ${metaRoleBadgeClass(role)}">${escapeHtml(
                metaRoleLabel(role)
              )}</span>
                  <strong>${escapeHtml(mc.call_tag || "")}</strong>
                  <span style="color:var(--ink-3);font-size:11.5px">${escapeHtml(
                    mc.model_name || ""
                  )}${
                mc.key_slot_id && mc.key_slot_id !== "artifact"
                  ? ` via ${escapeHtml(mc.key_slot_id)}`
                  : ""
              }</span>
                </div>
                <span style="font-family:var(--font-mono);font-size:11px;color:var(--ink-3)">
                  ${
                    mc.reconstructed
                      ? "saved round artifact &middot; click to inspect"
                      : `${fmtInt(mc.prompt_tokens || 0)} in / ${fmtInt(
                          mc.thoughts_tokens || 0
                        )} thk / ${fmtInt(
                          mc.completion_tokens || 0
                        )} out (${fmtInt(mc.total_tokens || 0)} tok) &middot; ${(
                          Number(mc.latency_ms || 0) / 1000
                        ).toFixed(1)}s`
                  }
                </span>
              </div>
              <div class="msg-body"><strong>=== REQUEST PROMPT ===</strong>
${escapeHtml(reqText)}

<strong>=== MODEL RESPONSE ===</strong>
${escapeHtml(mc.response_text || "")}</div>
            </article>
          `;
            })
            .join("");

    const filterBtn = (id, label, count) =>
      `<button type="button" class="filter-pill meta-role-pill ${
        state.metaRoleFilter === id ? "active" : ""
      }" data-meta-role="${id}">${label} (${count})</button>`;

    dom.callsScroll.innerHTML = `
      <div class="rounds-toolbar">
        <div class="rounds-toolbar-left">
          <strong>RRSI Meta-Architect &amp; Compaction Turns (${
            filteredMeta.length
          } / ${counts.all})</strong>
          <span class="rounds-toolbar-sub">&middot; Proposer, Leakage Critic, Trajectory Analyst &amp; Summarizer prompts/responses</span>
        </div>
        <div class="rounds-toolbar-actions">
          ${filterBtn("all", "All", counts.all)}
          ${filterBtn("propose", "Proposer", counts.propose)}
          ${filterBtn("critic", "Leakage Critic", counts.critic)}
          ${filterBtn("analyze", "Analyst", counts.analyze)}
          ${filterBtn("summarize", "Compaction", counts.summarize)}
          <button type="button" class="btn btn-sm" id="meta-expand-all-btn">Expand All</button>
          <button type="button" class="btn btn-sm" id="meta-compact-all-btn">Compact All</button>
        </div>
      </div>

      <div class="data-card">
        <div class="msg-stack" id="meta-calls-stack">${metaCards}</div>
      </div>
    `;

    dom.callsScroll.querySelectorAll(".meta-role-pill").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.metaRoleFilter = btn.getAttribute("data-meta-role") || "all";
        state.lastCallsSig = "";
        renderRrsiCallsView(false);
      });
    });

    const expBtn = document.getElementById("meta-expand-all-btn");
    if (expBtn) {
      expBtn.addEventListener("click", () => {
        dom.callsScroll.querySelectorAll("[data-meta-key]").forEach((el) => {
          state.expandedMetaCalls.add(el.getAttribute("data-meta-key"));
        });
        state.lastCallsSig = "";
        renderRrsiCallsView(true);
      });
    }

    const cmpBtn = document.getElementById("meta-compact-all-btn");
    if (cmpBtn) {
      cmpBtn.addEventListener("click", () => {
        state.expandedMetaCalls.clear();
        state.lastCallsSig = "";
        renderRrsiCallsView(true);
      });
    }

    dom.callsScroll.querySelectorAll(".meta-call-hdr").forEach((hdr) => {
      hdr.addEventListener("click", () => {
        const card = hdr.parentElement;
        const mKey = card.getAttribute("data-meta-key");
        const willCollapse = !card.classList.contains("collapsed");
        card.classList.toggle("collapsed", willCollapse);
        if (willCollapse) state.expandedMetaCalls.delete(mKey);
        else state.expandedMetaCalls.add(mKey);
        const chev = hdr.querySelector(".msg-chevron");
        if (chev) chev.textContent = willCollapse ? "▸" : "▾";
      });
    });

    if (preserveScroll) {
      dom.callsScroll.scrollTop = prevScrollTop;
    }
  }

  function renderKeyPoolView(preserveScroll = false) {
    const det = state.experimentDetail;
    if (!det) {
      dom.keysScroll.innerHTML = `<div class="empty-state"><h2>No Experiment Loaded</h2></div>`;
      return;
    }

    const expName = det.experiment_name || state.selectedExperimentName || "_";
    const usage = det.model_tier_usage || {};
    const byTier = usage.by_tier || {};
    const pool = usage.api_key_pool || [];
    const shards = usage.worker_shards || [];
    const rotations = usage.task_rotation_events || [];
    const failovers = usage.failover_events || [];

    const sig = JSON.stringify({
      exp: expName,
      tiers: Object.keys(byTier).map((k) => byTier[k] && byTier[k].calls),
      poolCalls: pool.map((p) => [
        p.total_calls,
        p.rate_limit_hits,
        p.transient_errors,
        p.enabled,
      ]),
      rLen: rotations.length,
      fLen: failovers.length,
    });
    if (
      preserveScroll &&
      sig === state.lastKeysSig &&
      dom.keysScroll &&
      dom.keysScroll.children.length > 0
    ) {
      return;
    }
    state.lastKeysSig = sig;
    const prevScrollTop =
      preserveScroll && dom.keysScroll ? dom.keysScroll.scrollTop : 0;

    const enabledCount = pool.filter((s) => s.enabled).length;
    const totalKeyCalls = pool.reduce(
      (acc, s) => acc + Number(s.total_calls || 0),
      0
    );
    const total429 = pool.reduce(
      (acc, s) => acc + Number(s.rate_limit_hits || 0),
      0
    );
    const total5xx = pool.reduce(
      (acc, s) => acc + Number(s.transient_errors || 0),
      0
    );

    const poolRows = pool
      .map(
        (s) => `
        <tr>
          <td><strong>${escapeHtml(s.slot_id)}</strong> (${escapeHtml(
          s.masked_key
        )})</td>
          <td>${escapeHtml(s.worker || "—")}</td>
          <td>${
            s.role
              ? `<span class="badge ${
                  String(s.role).includes("primary")
                    ? "badge-teal"
                    : "badge-neutral"
                }">${escapeHtml(s.role)}</span>`
              : "—"
          }</td>
          <td>${
            s.enabled
              ? `<span class="badge badge-pass">ENABLED</span>`
              : `<span class="badge badge-fail">DISABLED</span>`
          }</td>
          <td><strong>${fmtInt(s.total_calls)}</strong></td>
          <td>${fmtInt(s.rate_limit_hits)}</td>
          <td>${fmtInt(s.transient_errors)}</td>
          <td>${s.cooling_down_sec || 0}s</td>
        </tr>
      `
      )
      .join("");

    const tierBadgeMap = {
      rollout: "badge-neutral",
      critic: "badge-teal",
      proposer: "badge-pass",
      flash: "badge-neutral",
      pro: "badge-teal",
      argon: "badge-pass",
    };
    const tierLabelMap = {
      flash: "rollout",
      pro: "critic",
      argon: "proposer",
    };
    const tierRows = Object.entries(byTier)
      .map(([tier, info]) => {
        const cleanTier = tierLabelMap[tier] || tier;
        const bCls = tierBadgeMap[cleanTier] || "badge-neutral";
        return `
        <tr>
          <td><span class="badge ${bCls}">${escapeHtml(cleanTier)}</span></td>
          <td>${escapeHtml(info.model_name)}</td>
          <td>${fmtInt(info.calls)}</td>
          <td>${fmtInt(info.prompt_tokens)}</td>
          <td>${fmtInt(info.thoughts_tokens)}</td>
          <td>${fmtInt(info.completion_tokens)}</td>
          <td><strong>${fmtInt(info.total_tokens)}</strong></td>
        </tr>
      `;
      })
      .join("");

    const shardBadges = shards.length
      ? `<div style="display:flex;gap:8px;flex-wrap:wrap;margin-bottom:12px">${shards
          .map(
            (sh) =>
              `<span class="badge badge-neutral" style="padding:4px 8px;font-size:11.5px"><strong>${escapeHtml(
                sh.worker || ""
              )}</strong>: ${(sh.slot_ids || []).join(" + ")}</span>`
          )
          .join("")}</div>`
      : "";

    const failoverHtml =
      failovers.length > 0
        ? `
      <div class="data-card">
        <h3 class="section-title" style="margin-bottom:10px">Recent Backup Failover Events (${
          failovers.length
        })</h3>
        <table class="data-table">
          <thead>
            <tr>
              <th>Time (UTC)</th>
              <th>From &rarr; To</th>
              <th>Tier / Tag</th>
              <th>Reason</th>
            </tr>
          </thead>
          <tbody>
            ${failovers
              .slice(-25)
              .reverse()
              .map(
                (ev) => `
              <tr>
                <td>${escapeHtml(ev.timestamp_utc || "")}</td>
                <td>${escapeHtml(ev.from_slot || "")} &rarr; <strong>${escapeHtml(
                  ev.to_slot || ""
                )}</strong></td>
                <td>${escapeHtml(ev.tier || "")} &middot; ${escapeHtml(
                  ev.call_tag || ""
                )}</td>
                <td style="font-family:var(--font-sans)">${escapeHtml(
                  ev.reason || ""
                )}</td>
              </tr>`
              )
              .join("")}
          </tbody>
        </table>
      </div>`
        : "";

    dom.keysScroll.innerHTML = `
      <div class="rounds-toolbar">
        <div class="rounds-toolbar-left">
          <strong>API Key Pool &amp; Worker Shard Telemetry</strong>
          <span class="rounds-toolbar-sub">&middot; ${enabledCount}/${
      pool.length
    } keys healthy &middot; ${fmtInt(
      totalKeyCalls
    )} routed calls &middot; ${fmtInt(
      rotations.length
    )} round-robin rotations &middot; ${fmtInt(
      failovers.length
    )} backup failovers &middot; ${fmtInt(total429)} 429s &middot; ${fmtInt(
      total5xx
    )} 5xx/net retries</span>
        </div>
      </div>

      <div class="data-card">
        <h3 class="section-title" style="margin-bottom:10px">
          Worker-Sharded API Key Pool (${pool.length} Keys)
        </h3>
        ${shardBadges}
        <table class="data-table">
          <thead>
            <tr>
              <th>Key Slot</th>
              <th>Worker Shard</th>
              <th>Pair Role</th>
              <th>Status</th>
              <th>Total Calls</th>
              <th>429 Hits</th>
              <th>5xx/Net Errors</th>
              <th>Cooldown</th>
            </tr>
          </thead>
          <tbody>${
            poolRows ||
            `<tr><td colspan="8">Key pool summary finalizes when the round completes (active key slot per turn is visible live on every Turn card).</td></tr>`
          }</tbody>
        </table>
      </div>

      <div class="data-card">
        <h3 class="section-title" style="margin-bottom:10px">Model Tier Token Accounting</h3>
        <table class="data-table">
          <thead>
            <tr>
              <th>Tier</th>
              <th>Model</th>
              <th>Calls</th>
              <th>Prompt Tokens</th>
              <th>Thought Tokens</th>
              <th>Output Tokens</th>
              <th>Total Tokens</th>
            </tr>
          </thead>
          <tbody>${
            tierRows ||
            `<tr><td colspan="7">No tier summary persisted yet (written at round completion; per-turn rollout calls stream live in Trajectory Steps).</td></tr>`
          }</tbody>
        </table>
      </div>

      ${failoverHtml}
    `;

    if (preserveScroll) {
      dom.keysScroll.scrollTop = prevScrollTop;
    }
  }

  /* ------------------------------------------------------------------------
     Top-Level View Coordination & Event Listeners
     ------------------------------------------------------------------------ */

  function syncDetailTabButtons() {
    document.querySelectorAll(".detail-tab").forEach((btn) => {
      btn.classList.toggle(
        "active",
        btn.getAttribute("data-tab") === state.activeDetailTab
      );
    });
  }

  function renderAll(preserveScroll = false) {
    applySidebarState();
    syncLiveButtons();

    dom.trajectoryStage.classList.toggle(
      "hidden",
      state.activeView !== "trajectory"
    );
    dom.roundsStage.classList.toggle("hidden", state.activeView !== "rounds");
    dom.callsStage.classList.toggle("hidden", state.activeView !== "calls");
    if (dom.keysStage) {
      dom.keysStage.classList.toggle("hidden", state.activeView !== "keys");
    }

    renderSidebar();
    if (state.activeView === "trajectory") {
      renderTrajectoryView(preserveScroll);
    } else if (state.activeView === "rounds") {
      renderRoundsView(preserveScroll);
    } else if (state.activeView === "calls") {
      renderRrsiCallsView(preserveScroll);
    } else {
      renderKeyPoolView(preserveScroll);
    }
  }

  function bindGlobalEvents() {
    if (dom.sidebarToggleBtn) {
      dom.sidebarToggleBtn.addEventListener("click", toggleSidebar);
    }

    if (dom.themeToggleBtn) {
      dom.themeToggleBtn.addEventListener("click", () => {
        applyTheme(state.theme === "dark" ? "light" : "dark");
      });
    }

    dom.expSelect.addEventListener("change", (e) => {
      if (e.target.value) {
        selectExperiment(e.target.value, false, false);
      }
    });

    dom.refreshBtn.addEventListener("click", () => {
      loadExperimentsList(true, false);
    });

    dom.autoPollBtn.addEventListener("click", () => {
      if (state.autoPollTimer) {
        state.userPausedLive = true;
        stopAutoPoll();
      } else {
        state.userPausedLive = false;
        startAutoPoll();
        loadExperimentsList(true, true);
      }
    });

    if (dom.followLatestBtn) {
      dom.followLatestBtn.addEventListener("click", () => {
        state.followLatestTurn = !state.followLatestTurn;
        if (
          state.followLatestTurn &&
          state.trajectoryPayload &&
          state.trajectoryPayload.trajectory
        ) {
          const tr = state.trajectoryPayload.trajectory;
          const stLen = (tr.steps || []).length;
          state.selectedStepIndex =
            tr.status === "verifying" ? stLen : Math.max(0, stLen - 1);
          renderTrajectoryView(false);
        }
        syncLiveButtons();
      });
    }

    dom.importBtn.addEventListener("click", () => dom.importInput.click());
    dom.importInput.addEventListener("change", (e) => {
      const file = e.target.files && e.target.files[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = () => {
        try {
          const parsed = JSON.parse(String(reader.result || "{}"));
          const trajObj = parsed.trajectory ? parsed.trajectory : parsed;
          if (!trajObj || !Array.isArray(trajObj.steps)) {
            alert("Selected JSON does not contain a `steps` array.");
            return;
          }
          state.activeView = "trajectory";
          state.selectedTrialId = `imported:${file.name}`;
          state.trajectoryPayload = {
            rel_path: file.name,
            editable_dir: "(imported JSON file)",
            editable_files: parsed.editable_files || {},
            trajectory: trajObj,
          };
          state.selectedStepIndex = 0;
          renderAll(false);
        } catch (err) {
          alert(`Failed to parse JSON: ${err.message}`);
        }
      };
      reader.readAsText(file);
    });

    document.querySelectorAll(".view-tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.activeView = btn.getAttribute("data-view");
        document
          .querySelectorAll(".view-tab")
          .forEach((b) => b.classList.toggle("active", b === btn));
        renderAll(false);
      });
    });

    document.querySelectorAll("#trial-sidebar .filter-pill").forEach((pill) => {
      pill.addEventListener("click", () => {
        state.trialFilter = pill.getAttribute("data-filter");
        document
          .querySelectorAll("#trial-sidebar .filter-pill")
          .forEach((p) => p.classList.toggle("active", p === pill));
        renderSidebar();
      });
    });

    dom.trialSearch.addEventListener("input", (e) => {
      state.trialSearch = e.target.value;
      renderSidebar();
    });

    document.querySelectorAll(".detail-tab").forEach((tab) => {
      tab.addEventListener("click", () => {
        state.showGrowthStory = false;
        state.activeDetailTab = tab.getAttribute("data-tab");
        syncDetailTabButtons();
        renderTrajectoryView(false);
      });
    });

    dom.prevStepBtn.addEventListener("click", () => {
      if (state.selectedStepIndex > 0) {
        if (
          state.trajectoryPayload &&
          isTrialActiveStatus(state.trajectoryPayload.trajectory.status)
        ) {
          state.followLatestTurn = false;
          syncLiveButtons();
        }
        state.selectedStepIndex -= 1;
        renderTrajectoryView(false);
      }
    });

    dom.nextStepBtn.addEventListener("click", () => {
      const maxIdx = state.trajectoryPayload
        ? (state.trajectoryPayload.trajectory.steps || []).length
        : 0;
      if (state.selectedStepIndex < maxIdx) {
        state.selectedStepIndex += 1;
        renderTrajectoryView(false);
      }
    });

    // Keyboard shortcuts: `[` toggles sidebar, Left/Right or k/j navigate steps, 1-3 switch turn tabs, g toggles Growth Story
    window.addEventListener("keydown", (e) => {
      const tag = (e.target && e.target.tagName) || "";
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (e.metaKey || e.ctrlKey || e.altKey) return;

      if (e.key === "[") {
        toggleSidebar();
        return;
      }

      if (state.activeView !== "trajectory" || !state.trajectoryPayload) return;
      const steps = state.trajectoryPayload.trajectory.steps || [];
      const maxIdx = steps.length;

      if (e.key === "ArrowLeft" || e.key === "k") {
        if (state.selectedStepIndex > 0) {
          state.selectedStepIndex -= 1;
          renderTrajectoryView(false);
        }
      } else if (e.key === "ArrowRight" || e.key === "j") {
        if (state.selectedStepIndex < maxIdx) {
          state.selectedStepIndex += 1;
          renderTrajectoryView(false);
        }
      } else if (
        ["1", "2", "3"].includes(e.key) &&
        state.selectedStepIndex < steps.length
      ) {
        const tabs = ["context", "action", "terminal"];
        state.showGrowthStory = false;
        state.activeDetailTab = tabs[Number(e.key) - 1];
        syncDetailTabButtons();
        renderTrajectoryView(false);
      } else if (
        (e.key === "g" || e.key === "G") &&
        steps.length > 0
      ) {
        if (state.selectedStepIndex >= steps.length) {
          state.selectedStepIndex = steps.length - 1;
          state.showGrowthStory = true;
        } else {
          state.showGrowthStory = !state.showGrowthStory;
        }
        renderTrajectoryView(false);
      }
    });
  }

  applyTheme(state.theme);
  applySidebarState();
  bindGlobalEvents();
  startAutoPoll(); // Keep 2s live streaming active out-of-the-box so launching any run in CLI immediately streams in!
  loadExperimentsList(false, false);
})();
