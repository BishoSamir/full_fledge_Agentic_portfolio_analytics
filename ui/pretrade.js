window.createPreTradeWorkspace = function createPreTradeWorkspace({
  content,
  createElement,
  makeTable,
  formatNumber,
  formatPercent,
  readResponsePayload,
}) {
  const state = {
    walletId: "MASR41",
    legs: [{ security: "", side: "BUY", quantity: "", estimated_execution_price: "" }],
    result: null,
    error: "",
    busy: false,
    showAllHoldings: false,
    securityOptions: [],
    optionsWalletId: "",
  };

  function newLeg() {
    return { security: "", side: "BUY", quantity: "", estimated_execution_price: "" };
  }

  function formatValue(value, unit = "number") {
    if (value === null || value === undefined || !Number.isFinite(Number(value))) return "Not available";
    if (unit === "percent") return formatPercent(Number(value));
    if (unit === "currency") return formatNumber(Number(value));
    if (unit === "ratio") return formatNumber(Number(value), 3);
    if (unit === "days") return `${formatNumber(Number(value), 0)} days`;
    if (unit === "quantity") return formatNumber(Number(value), 0);
    return formatNumber(Number(value));
  }

  function statusCell(status) {
    const normalized = status || "INFORMATION";
    return { text: normalized.replace(/_/g, " "), className: `pretrade-status ${normalized.toLowerCase()}` };
  }

  function deltaCell(value, direction = "neutral", unit = "number") {
    if (value === null || value === undefined || !Number.isFinite(Number(value))) {
      return { text: "Not available", className: "pretrade-delta neutral" };
    }
    const numeric = Number(value);
    let tone = "neutral";
    if (numeric !== 0 && direction !== "neutral") {
      const improved = direction === "higher" ? numeric > 0 : numeric < 0;
      tone = improved ? "improved" : "deteriorated";
    }
    const prefix = numeric > 0 ? "+" : "";
    return { text: `${prefix}${formatValue(numeric, unit)}`, className: `pretrade-delta ${tone}` };
  }

  function heading(title, description) {
    const section = document.createElement("section");
    section.className = "pretrade-section";
    const header = document.createElement("div");
    header.className = "section-heading";
    header.append(createElement("h4", "", title), createElement("p", "", description));
    section.appendChild(header);
    return section;
  }

  function inputForLeg(index, field, type, placeholder, options = {}) {
    const input = document.createElement(type === "select" ? "select" : "input");
    input.className = "pretrade-input";
    input.dataset.legIndex = String(index);
    input.dataset.field = field;
    if (type === "select") {
      ["BUY", "SELL"].forEach((side) => {
        const option = document.createElement("option");
        option.value = side;
        option.textContent = side;
        option.selected = state.legs[index][field] === side;
        input.appendChild(option);
      });
    } else {
      input.type = type;
      input.value = state.legs[index][field];
      input.placeholder = placeholder;
      if (options.min !== undefined) input.min = String(options.min);
      if (options.step !== undefined) input.step = String(options.step);
      if (options.list) input.setAttribute("list", options.list);
    }
    input.addEventListener("input", (event) => {
      state.legs[index][field] = event.target.value;
    });
    input.addEventListener("change", (event) => {
      state.legs[index][field] = event.target.value;
    });
    return input;
  }

  function renderBasketEditor() {
    const section = heading(
      "Build the proposed basket",
      "Enter long-only buy or sell orders. The simulator values each leg against the approved reference price unless you enter an execution estimate.",
    );
    section.classList.add("pretrade-builder");
    const form = document.createElement("form");
    form.className = "pretrade-form";
    const dataList = document.createElement("datalist");
    dataList.id = "pretradeSecurityOptions";
    state.securityOptions.forEach((option) => {
      const item = document.createElement("option");
      item.value = option;
      dataList.appendChild(item);
    });
    form.appendChild(dataList);
    const grid = document.createElement("div");
    grid.className = "pretrade-leg-grid";
    const columnLabels = document.createElement("div");
    columnLabels.className = "pretrade-field-labels";
    ["Security", "Side", "Quantity", "Execution price", ""].forEach((label) => {
      columnLabels.appendChild(createElement("span", "", label));
    });
    grid.appendChild(columnLabels);
    state.legs.forEach((leg, index) => {
      const row = document.createElement("div");
      row.className = "pretrade-leg";
      const security = inputForLeg(index, "security", "text", "ISIN, Reuters code, or exact name", { list: "pretradeSecurityOptions" });
      security.setAttribute("aria-label", "Security");
      const side = inputForLeg(index, "side", "select", "");
      side.setAttribute("aria-label", "Side");
      const quantity = inputForLeg(index, "quantity", "number", "Quantity", { min: 0, step: 1 });
      quantity.setAttribute("aria-label", "Quantity");
      const price = inputForLeg(index, "estimated_execution_price", "number", "Estimated price (optional)", { min: 0, step: "any" });
      price.setAttribute("aria-label", "Estimated execution price");
      row.append(security, side, quantity, price);
      const remove = createElement("button", "pretrade-remove", "Remove");
      remove.type = "button";
      remove.disabled = state.legs.length === 1;
      remove.addEventListener("click", () => {
        state.legs.splice(index, 1);
        render();
      });
      row.appendChild(remove);
      grid.appendChild(row);
    });
    form.appendChild(grid);
    const actions = document.createElement("div");
    actions.className = "pretrade-actions";
    const add = createElement("button", "secondary-button pretrade-add", "Add trade leg");
    add.type = "button";
    add.disabled = state.busy;
    add.addEventListener("click", () => {
      state.legs.push(newLeg());
      render();
    });
    const submit = createElement("button", "pretrade-submit", state.busy ? "Simulating..." : "Run simulation");
    submit.type = "submit";
    submit.disabled = state.busy;
    actions.append(add, submit);
    form.appendChild(actions);
    form.addEventListener("submit", runSimulation);
    section.appendChild(form);
    return section;
  }

  function renderDecision(result) {
    const banner = document.createElement("section");
    banner.className = `pretrade-decision ${result.overall_status.toLowerCase()}`;
    const main = document.createElement("div");
    main.append(
      createElement("span", "pretrade-eyebrow", "Simulation decision"),
      createElement("h3", "", result.overall_status.replace(/_/g, " ")),
      createElement("p", "", `Calculated from ${result.risk_observations} aligned daily market observations using mandate ${result.mandate?.version || "default"}.`),
    );
    const counts = document.createElement("div");
    counts.className = "pretrade-counts";
    counts.append(
      createElement("span", "", `${result.status_counts?.blocked || 0} blocked`),
      createElement("span", "", `${result.status_counts?.warnings || 0} warnings`),
      createElement("span", "", `${result.status_counts?.passed || 0} passed`),
    );
    banner.append(main, counts);
    return banner;
  }

  function renderHoldings(result) {
    const section = heading("Holdings impact", "Changed holdings are shown first. Toggle all holdings to review the complete post-trade portfolio.");
    const toggleLabel = document.createElement("label");
    toggleLabel.className = "pretrade-toggle";
    const toggle = document.createElement("input");
    toggle.type = "checkbox";
    toggle.checked = state.showAllHoldings;
    toggle.addEventListener("change", () => {
      state.showAllHoldings = toggle.checked;
      render();
    });
    toggleLabel.append(toggle, document.createTextNode(" Show all holdings"));
    section.appendChild(toggleLabel);
    const rows = (result.holdings || []).filter((row) => state.showAllHoldings || row.status !== "UNCHANGED");
    section.appendChild(makeTable(
      ["Security", "Qty before", "Trade", "Qty after", "Weight before", "Weight after", "Change", "Status"],
      rows.map((row) => [
        `${row.reuters_code || row.isin}\n${row.security_name || row.isin}`,
        formatValue(row.quantity_before, "quantity"),
        deltaCell(row.trade_quantity, "neutral", "quantity"),
        formatValue(row.quantity_after, "quantity"),
        formatValue(row.weight_before_pct, "percent"),
        formatValue(row.weight_after_pct, "percent"),
        deltaCell(row.weight_change_pct, "neutral", "percent"),
        { text: row.status, className: `pretrade-holding-status ${row.status.toLowerCase()}` },
      ]),
    ));
    return section;
  }

  function renderExposure(result) {
    const section = heading("Exposure and allocation", "All allocation measures use post-trade weights and the selected portfolio snapshot.");
    section.appendChild(makeTable(
      ["Measure", "Before", "After", "Change"],
      (result.exposure_comparison || []).map((row) => [
        row.label,
        formatValue(row.before, row.unit),
        formatValue(row.after, row.unit),
        deltaCell(row.change, "neutral", row.unit),
      ]),
    ));
    const grid = document.createElement("div");
    grid.className = "pretrade-allocation-grid";
    [
      ["Sector allocation", result.sector_allocations || [], "sector"],
      ["Issuer allocation", result.issuer_allocations || [], "issuer"],
    ].forEach(([title, rows, key]) => {
      const card = document.createElement("div");
      card.className = "pretrade-mini-table";
      card.appendChild(createElement("h5", "", title));
      card.appendChild(makeTable(
        [title.replace(" allocation", ""), "Before", "After", "Change"],
        rows.map((row) => [
          row[key],
          formatValue(row.weight_before_pct, "percent"),
          formatValue(row.weight_after_pct, "percent"),
          deltaCell(row.weight_change_pct, "neutral", "percent"),
        ]),
      ));
      grid.appendChild(card);
    });
    section.appendChild(grid);
    return section;
  }

  function worstStatus(checks, metric) {
    const candidates = checks.filter((check) => check.metric === metric).map((check) => check.status);
    if (candidates.includes("BLOCKED")) return "BLOCKED";
    if (candidates.includes("REQUIRES_REVIEW")) return "REQUIRES_REVIEW";
    if (candidates.includes("PASS")) return "PASS";
    return "INFORMATION";
  }

  function renderRisk(result) {
    const section = heading("Risk comparison", "Every risk measure is recalculated before and after using the same return history and post-trade allocation methodology.");
    const checks = result.mandate_checks || [];
    section.appendChild(makeTable(
      ["Category", "Metric", "Before", "After", "Change", "Limit", "Result"],
      (result.risk_comparison || []).map((row) => {
        const matchingCheck = checks.find((check) => check.metric === row.key);
        const status = worstStatus(checks, row.key);
        const limit = matchingCheck?.comparison && matchingCheck?.hard_limit !== null && matchingCheck?.hard_limit !== undefined
          ? `${matchingCheck.comparison} ${formatValue(matchingCheck.hard_limit, row.unit)}`
          : "Informational";
        return [
          row.category,
          row.label,
          formatValue(row.before, row.unit),
          formatValue(row.after, row.unit),
          deltaCell(row.change, row.direction, row.unit),
          limit,
          statusCell(status),
        ];
      }),
    ));
    return section;
  }

  function renderMandates(result) {
    const section = heading("Mandate checks", "Hard limits block the basket. Warning thresholds require human review before a PM submission.");
    const checks = result.mandate_checks || [];
    if (!checks.length) {
      section.appendChild(createElement("p", "pretrade-empty", "No numeric mandate limits are configured for this wallet yet."));
      return section;
    }
    section.appendChild(makeTable(
      ["Group", "Rule", "Before", "After", "Change", "Limit", "Result"],
      checks.map((check) => {
        let limit = "Not configured";
        if (check.comparison === "between") {
          limit = `${check.hard_limit} to ${check.hard_upper_limit}`;
        } else if (check.comparison && check.hard_limit !== null && check.hard_limit !== undefined) {
          limit = `${check.comparison} ${formatValue(check.hard_limit, check.unit)}`;
        } else if (check.comparison === "not_allowed") {
          limit = "Not allowed";
        } else if (String(check.comparison || "").startsWith("missing ")) {
          limit = check.comparison;
        }
        return [
          check.group,
          check.label,
          formatValue(check.before, check.unit),
          formatValue(check.after, check.unit),
          deltaCell(check.change, "neutral", check.unit),
          limit,
          statusCell(check.status),
        ];
      }),
    ));
    return section;
  }

  function renderResult() {
    if (state.error) {
      const error = document.createElement("div");
      error.className = "pretrade-error";
      error.textContent = state.error;
      content.appendChild(error);
      return;
    }
    if (!state.result) {
      const start = document.createElement("section");
      start.className = "pretrade-start-card";
      const copy = document.createElement("div");
      copy.append(
        createElement("span", "pretrade-eyebrow", "Decision workflow"),
        createElement("h3", "", "Turn an order idea into a portfolio decision."),
        createElement("p", "", "The simulation never routes an order. It shows what changes in allocation, mandate posture, and risk before the PM acts."),
      );
      const steps = document.createElement("div");
      steps.className = "pretrade-workflow";
      [
        ["01", "Build", "Add one order or a complete basket."],
        ["02", "Model", "Recalculate before/after risk."],
        ["03", "Decide", "Review limits before submitting."],
      ].forEach(([number, title, description]) => {
        const step = document.createElement("div");
        step.className = "pretrade-workflow-step";
        step.append(
          createElement("span", "pretrade-step-number", number),
          createElement("strong", "", title),
          createElement("span", "", description),
        );
        steps.appendChild(step);
      });
      start.append(copy, steps);
      content.appendChild(start);
      return;
    }
    content.append(
      renderDecision(state.result),
      renderHoldings(state.result),
      renderExposure(state.result),
      renderRisk(state.result),
      renderMandates(state.result),
    );
  }

  function render() {
    content.innerHTML = "";
    const hero = document.createElement("section");
    hero.className = "pretrade-hero";
    const heroCopy = document.createElement("div");
    heroCopy.className = "pretrade-hero-copy";
    heroCopy.append(
      createElement("p", "pretrade-eyebrow", "Portfolio decision studio"),
      createElement("h1", "", `${state.walletId} Pre-Trade`),
      createElement("p", "", "Model the complete portfolio impact before capital moves."),
    );
    const heroMeta = document.createElement("div");
    heroMeta.className = "pretrade-hero-meta";
    heroMeta.append(
      createElement("span", "pretrade-meta-label", "READ-ONLY SIMULATION"),
      createElement("strong", "", "Before / After"),
      createElement("span", "", "Allocation · mandate · risk"),
    );
    hero.append(heroCopy, heroMeta);
    content.append(hero, renderBasketEditor());
    renderResult();
  }

  async function loadSecurityOptions() {
    if (state.optionsWalletId === state.walletId) return;
    try {
      const response = await fetch(`/wallets/${encodeURIComponent(state.walletId)}/analytics`);
      const payload = await readResponsePayload(response);
      if (!response.ok) return;
      const holdings = payload.analytics?.top_20_holding || {};
      state.securityOptions = Object.keys(holdings);
      state.optionsWalletId = state.walletId;
      render();
    } catch {
      // The backend remains the source of truth for security resolution.
    }
  }

  async function runSimulation(event) {
    event.preventDefault();
    const trades = state.legs.map((leg) => ({
      security: leg.security.trim(),
      side: leg.side,
      quantity: Number(leg.quantity),
      ...(leg.estimated_execution_price ? { estimated_execution_price: Number(leg.estimated_execution_price) } : {}),
    }));
    if (trades.some((trade) => !trade.security || !Number.isFinite(trade.quantity) || trade.quantity <= 0)) {
      state.error = "Each trade leg requires a security and a positive quantity.";
      render();
      return;
    }
    state.busy = true;
    state.error = "";
    render();
    try {
      const response = await fetch(`/wallets/${encodeURIComponent(state.walletId)}/pre-trade/simulations`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ trades }),
      });
      const payload = await readResponsePayload(response);
      if (!response.ok) throw new Error(payload.detail || "The simulation could not be completed.");
      state.result = payload;
    } catch (error) {
      state.result = null;
      state.error = error.message;
    } finally {
      state.busy = false;
      render();
    }
  }

  return {
    activate(walletId) {
      if (state.walletId !== walletId) {
        state.walletId = walletId;
        state.result = null;
        state.error = "";
        state.optionsWalletId = "";
        state.showAllHoldings = false;
      }
      render();
      loadSecurityOptions();
    },
    setWallet(walletId) {
      if (state.walletId === walletId) return;
      state.walletId = walletId;
      state.result = null;
      state.error = "";
      state.optionsWalletId = "";
      state.showAllHoldings = false;
      if (content.isConnected) {
        render();
        loadSecurityOptions();
      }
    },
  };
};
