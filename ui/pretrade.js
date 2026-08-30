window.createPreTradeWorkspace = function createPreTradeWorkspace({
  content,
  createElement,
  makeTable,
  formatNumber,
  formatPercent,
  readResponsePayload,
}) {
  const state = initialState("MASR41");

  function box(tag, className, ...children) {
    const element = document.createElement(tag);
    element.className = className;
    element.append(...children);
    return element;
  }

  function newLeg() {
    return { security: "", side: "BUY", quantity: "", estimated_execution_price: "" };
  }

  function initialState(walletId) {
    return {
      walletId, legs: [newLeg()], result: null, error: "", busy: false,
      showAllHoldings: false, securityOptions: [], optionsWalletId: "",
      optionsLoading: true, optionsError: "", currentPortfolio: null, currentAsOfDate: "",
    };
  }

  function securityCode(security) {
    const known = state.securityOptions.find((option) => option.isin === security?.isin);
    const identifier = security?.code || known?.code || security?.reuters_code || security?.isin || security;
    return String(identifier || "").toUpperCase().replace(/\.CA$/, "");
  }

  function invalidateSimulation() {
    state.result = null;
    state.error = "";
  }

  function formatValue(value, unit = "number") {
    if (value === null || value === undefined || !Number.isFinite(Number(value))) return "Not available";
    if (unit === "percent") return formatPercent(Number(value));
    if (unit === "currency") return formatNumber(Number(value));
    if (unit === "ratio") return formatNumber(Number(value), 3);
    if (unit === "days") return `${formatNumber(Number(value), 0)} days`;
    if (unit === "quantity") {
      const numeric = Number(value);
      return formatNumber(numeric, Number.isInteger(numeric) ? 0 : 4);
    }
    return formatNumber(Number(value));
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
    return box("section", "pretrade-section", box(
      "div",
      "section-heading",
      createElement("h4", "", title),
      createElement("p", "", description),
    ));
  }

  function inputForLeg(index, field, type, placeholder, options = {}) {
    const input = document.createElement(type === "select" ? "select" : "input");
    input.className = "pretrade-input";
    input.dataset.legIndex = String(index);
    input.dataset.field = field;
    if (type === "select") {
      ["BUY", "SELL"].forEach((side) => {
        input.add(new Option(side, side, false, state.legs[index][field] === side));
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
      invalidateSimulation();
    });
    return input;
  }

  function securitySelectForLeg(index) {
    const select = document.createElement("select");
    select.className = "pretrade-input pretrade-security-select";
    select.dataset.legIndex = String(index);
    select.dataset.field = "security";
    select.setAttribute("aria-label", "Security");

    const placeholderText = state.optionsLoading
      ? "Loading available securities..."
      : state.optionsError
        ? "Security list unavailable"
        : "Choose a held or new security";
    select.add(new Option(placeholderText, "", false, !state.legs[index].security));

    [
      ["Current holdings", state.securityOptions.filter((option) => option.currentlyHeld)],
      ["Available securities to add", state.securityOptions.filter((option) => !option.currentlyHeld)],
    ].forEach(([label, options]) => {
      if (!options.length) return;
      const group = document.createElement("optgroup");
      group.label = label;
      options.forEach((security) => {
        group.appendChild(new Option(
          security.code,
          security.code,
          false,
          state.legs[index].security === security.code,
        ));
      });
      select.appendChild(group);
    });

    select.disabled = state.optionsLoading || Boolean(state.optionsError);
    select.addEventListener("change", (event) => {
      state.legs[index].security = event.target.value;
      invalidateSimulation();
      render();
    });
    return select;
  }

  function renderBasketEditor() {
    const section = heading(
      "Build the proposed basket",
      "Choose from current holdings to buy more or sell shares, or choose an unheld security to add. Each order uses the approved reference price unless you enter an execution estimate.",
    );
    section.classList.add("pretrade-builder");
    const heldCount = state.securityOptions.filter((option) => option.currentlyHeld).length;
    const availableCount = state.securityOptions.length - heldCount;
    section.appendChild(createElement(
      "div",
      `pretrade-universe-status${state.optionsError ? " error" : ""}`,
      state.optionsLoading
        ? "Loading the current portfolio and security universe..."
        : state.optionsError
          ? state.optionsError
          : `${state.securityOptions.length} EGX codes from historical data / ${heldCount} currently held / ${availableCount} available to add`,
    ));
    const columnLabels = ["Security", "Side", "Quantity", "Execution price", ""]
      .map((label) => createElement("span", "", label));
    const grid = box("div", "pretrade-leg-grid", box("div", "pretrade-field-labels", ...columnLabels));
    state.legs.forEach((leg, index) => {
      const security = securitySelectForLeg(index);
      const side = inputForLeg(index, "side", "select", "");
      const quantity = inputForLeg(index, "quantity", "number", "Quantity", { min: 0, step: 1 });
      const price = inputForLeg(index, "estimated_execution_price", "number", "Estimated price (optional)", { min: 0, step: "any" });
      side.ariaLabel = "Side";
      quantity.ariaLabel = "Quantity";
      price.ariaLabel = "Estimated execution price";
      const remove = createElement("button", "pretrade-remove", "Remove");
      remove.type = "button";
      remove.disabled = state.legs.length === 1;
      remove.addEventListener("click", () => {
        state.legs.splice(index, 1);
        invalidateSimulation();
        render();
      });
      grid.appendChild(box("div", "pretrade-leg", security, side, quantity, price, remove));
    });
    const add = createElement("button", "secondary-button pretrade-add", "Add trade leg");
    add.type = "button";
    add.disabled = state.busy;
    add.addEventListener("click", () => {
      state.legs.push(newLeg());
      invalidateSimulation();
      render();
    });
    const submit = createElement("button", "pretrade-submit", state.busy ? "Simulating..." : "Run simulation");
    submit.type = "submit";
    submit.disabled = state.busy;
    const form = box("form", "pretrade-form", grid, box("div", "pretrade-actions", add, submit));
    form.addEventListener("submit", runSimulation);
    section.appendChild(form);
    return section;
  }

  function impactMetric(label, value, unit, options = {}) {
    const formatted = options.signed
      ? deltaCell(value, options.direction || "neutral", unit)
      : { text: formatValue(value, unit), className: "" };
    return box("div", "pretrade-impact-metric",
      createElement("span", "pretrade-impact-label", label),
      createElement("strong", formatted.className, formatted.text),
    );
  }

  function impactCard(title, subtitle, metrics, className = "") {
    return box("div", `pretrade-impact-card ${className}`.trim(),
      createElement("span", "pretrade-impact-kicker", subtitle),
      createElement("h5", "", title),
      ...metrics.map((metric) => impactMetric(...metric)),
    );
  }

  function orderText(row) {
    if (row.side === "MIXED") {
      return `BUY ${formatValue(row.buy_quantity, "quantity")} / SELL ${formatValue(row.sell_quantity, "quantity")}`;
    }
    const quantity = row.side === "BUY" ? row.buy_quantity : row.sell_quantity;
    return `${row.side} ${formatValue(quantity, "quantity")}`;
  }

  function renderPortfolioImpact(result) {
    const section = heading(
      "What changes if this basket is executed?",
      "A direct bridge from the current portfolio to the simulated portfolio. Positive cash change means the proposed orders add to cash; negative means they consume cash. Fees and taxes are not modeled.",
    );
    const impact = result.portfolio_impact || {};
    const current = impact.current || {};
    const simulated = impact.simulated || {};
    const change = impact.change || {};
    const cash = result.cash_impact || {};
    const grid = box("div", "pretrade-impact-grid");
    grid.append(
      impactCard("Current portfolio", "BEFORE ORDERS", [
        ["NAV", current.nav_amount, "currency"],
        ["Invested value", current.invested_value_amount, "currency"],
        ["Cash", current.cash_amount, "currency"],
        ["Cash weight", current.cash_weight_pct, "percent"],
        ["Positions", current.positions_count, "number"],
      ], "current"),
      impactCard("Cash bridge", "ORDER CASH FLOWS", [
        ["Starting cash", cash.cash_before, "currency"],
        ["Less: buy cost", cash.purchase_cost_amount ? -cash.purchase_cost_amount : 0, "currency", { signed: true, direction: "higher" }],
        ["Add: sale proceeds", cash.sale_proceeds_amount, "currency", { signed: true, direction: "higher" }],
        ["Net cash change", cash.net_cash_change_amount, "currency", { signed: true, direction: "higher" }],
        ["Ending cash", cash.cash_after, "currency"],
      ], "bridge"),
      impactCard("Simulated portfolio", "AFTER ORDERS", [
        ["NAV", simulated.nav_amount, "currency"],
        ["Invested value", simulated.invested_value_amount, "currency"],
        ["Cash", simulated.cash_amount, "currency"],
        ["Cash weight", simulated.cash_weight_pct, "percent"],
        ["Positions", simulated.positions_count, "number"],
      ], "simulated"),
    );
    section.appendChild(grid);

    const changeStrip = box("div", "pretrade-change-strip");
    changeStrip.append(
      createElement("span", "pretrade-impact-kicker", "NET PORTFOLIO MOVEMENT"),
      impactMetric("Invested value change", change.invested_value_amount, "currency", { signed: true }),
      impactMetric("Cash change", change.cash_amount, "currency", { signed: true, direction: "higher" }),
      impactMetric("Cash-weight change", change.cash_weight_pct, "percent", { signed: true }),
      impactMetric("Position-count change", change.positions_count, "number", { signed: true }),
    );
    section.appendChild(changeStrip);

    section.appendChild(createElement("h5", "pretrade-impact-table-title", "Security-level order impact"));
    section.appendChild(makeTable(
      ["Security", "Action", "Current qty", "Proposed order", "Simulated qty", "Est. price", "Cash impact", "Value before", "Value after", "Weight before", "Weight after"],
      (result.trade_impacts || []).map((row) => [
        securityCode(row),
        { text: row.action, className: `pretrade-holding-status ${row.action.toLowerCase()}` },
        formatValue(row.quantity_before, "quantity"),
        orderText(row),
        formatValue(row.quantity_after, "quantity"),
        formatValue(row.average_execution_price, "currency"),
        deltaCell(row.cash_change_amount, "higher", "currency"),
        formatValue(row.market_value_before, "currency"),
        formatValue(row.market_value_after, "currency"),
        formatValue(row.weight_before_pct, "percent"),
        formatValue(row.weight_after_pct, "percent"),
      ]),
    ));
    return section;
  }

  function renderHoldings(result) {
    const section = heading("Position-level before / after", "Changed positions are shown by default. Toggle the full portfolio to see how every holding is diluted or increased by the proposed cash movement.");
    const toggleLabel = document.createElement("label");
    toggleLabel.className = "pretrade-toggle";
    const toggle = document.createElement("input");
    toggle.type = "checkbox";
    toggle.checked = state.showAllHoldings;
    toggle.addEventListener("change", () => {
      state.showAllHoldings = toggle.checked;
      render();
    });
    toggleLabel.append(toggle, document.createTextNode(" Show full simulated portfolio"));
    section.appendChild(toggleLabel);
    const rows = [...(result.holdings || [])]
      .sort((left, right) => Number(left.status === "UNCHANGED") - Number(right.status === "UNCHANGED"))
      .filter((row) => state.showAllHoldings || row.status !== "UNCHANGED");
    section.appendChild(makeTable(
      ["Security", "Current qty", "Order qty", "Simulated qty", "Current value", "Simulated value", "Current weight", "Simulated weight", "Weight change", "Action"],
      rows.map((row) => [
        securityCode(row),
        formatValue(row.quantity_before, "quantity"),
        deltaCell(row.trade_quantity, "neutral", "quantity"),
        formatValue(row.quantity_after, "quantity"),
        formatValue(row.market_value_before, "currency"),
        formatValue(row.market_value_after, "currency"),
        formatValue(row.weight_before_pct, "percent"),
        formatValue(row.weight_after_pct, "percent"),
        deltaCell(row.weight_change_pct, "neutral", "percent"),
        { text: row.status, className: `pretrade-holding-status ${row.status.toLowerCase()}` },
      ]),
    ));
    return section;
  }

  function renderInitialComparison() {
    const section = heading(
      "Current position / simulated position",
      "The current wallet is loaded below. Build the order basket above and run the simulation to populate the proposed position, cash bridge, and allocation changes.",
    );
    section.classList.add("pretrade-initial-comparison");
    const current = state.currentPortfolio || {};
    const selectedSecurities = state.legs.filter((leg) => leg.security).length;
    const grid = box("div", "pretrade-impact-grid");
    grid.append(
      impactCard("Current portfolio", state.currentAsOfDate ? `AS OF ${state.currentAsOfDate}` : "CURRENT WALLET", [
        ["NAV", current.nav_amount, "currency"],
        ["Invested value", current.invested_value_amount, "currency"],
        ["Cash", current.cash_amount, "currency"],
        ["Cash weight", current.cash_weight_pct, "percent"],
        ["Positions", current.positions_count, "number"],
      ], "current"),
      impactCard("Proposed orders", "BUILD THE BASKET ABOVE", [
        ["Securities selected", selectedSecurities, "number"],
        ["Buy cost", null, "currency"],
        ["Sale proceeds", null, "currency"],
        ["Net cash change", null, "currency"],
        ["NAV change", null, "currency"],
      ], "pending"),
      impactCard("Simulated portfolio", "AVAILABLE AFTER SIMULATION", [
        ["NAV", null, "currency"],
        ["Invested value", null, "currency"],
        ["Cash", null, "currency"],
        ["Cash weight", null, "percent"],
        ["Positions", null, "number"],
      ], "pending"),
    );
    section.appendChild(grid);
    section.appendChild(createElement(
      "p",
      "pretrade-preview-note",
      "Nothing has been changed or submitted. These values appear only after you select at least one order and press Run simulation.",
    ));
    return section;
  }

  function renderExposure(result) {
    const section = heading("Exposure and allocation", "Allocation rows are ranked by the largest absolute before/after weight change.");
    section.appendChild(makeTable(
      ["Measure", "Before", "After", "Change"],
      (result.exposure_comparison || []).map((row) => [
        row.label,
        formatValue(row.before, row.unit),
        formatValue(row.after, row.unit),
        deltaCell(row.change, "neutral", row.unit),
      ]),
    ));
    const sortByAbsoluteWeightChange = (rows) => [...rows].sort((left, right) => {
      const difference = Math.abs(Number(right.weight_change_pct)) - Math.abs(Number(left.weight_change_pct));
      if (difference !== 0) return difference;
      const afterDifference = Number(right.weight_after_pct) - Number(left.weight_after_pct);
      if (afterDifference !== 0) return afterDifference;
      return String(left.sector || left.reuters_code || left.isin || "").localeCompare(
        String(right.sector || right.reuters_code || right.isin || ""),
      );
    });
    const sectors = sortByAbsoluteWeightChange(result.sector_allocations || []);
    const stocks = sortByAbsoluteWeightChange(result.stock_allocations || []);
    section.appendChild(box(
      "div",
      "pretrade-allocation-grid",
      box(
        "div",
        "pretrade-mini-table",
        createElement("h5", "", "Sector allocation"),
        makeTable(
          ["Sector", "Before", "After", "Change ↓ (abs.)"],
          sectors.map((row) => [
            row.sector || "Unclassified",
            formatValue(row.weight_before_pct, "percent"),
            formatValue(row.weight_after_pct, "percent"),
            deltaCell(row.weight_change_pct, "neutral", "percent"),
          ]),
        ),
      ),
      box(
        "div",
        "pretrade-mini-table",
        createElement("h5", "", "Stock allocation"),
        makeTable(
          ["Security", "Before", "After", "Change ↓ (abs.)"],
          stocks.map((row) => [
            securityCode(row),
            formatValue(row.weight_before_pct, "percent"),
            formatValue(row.weight_after_pct, "percent"),
            deltaCell(row.weight_change_pct, "neutral", "percent"),
          ]),
        ),
      ),
    ));
    return section;
  }

  function renderResult() {
    if (state.error) {
      content.appendChild(createElement("div", "pretrade-error", state.error));
      return;
    }
    if (!state.result) {
      content.appendChild(renderInitialComparison());
      const copy = box("div", "",
        createElement("span", "pretrade-eyebrow", "Before / after workflow"),
        createElement("h3", "", "See how proposed trades change the portfolio."),
        createElement("p", "", "The simulation never routes an order. It only compares the current portfolio with the proposed portfolio."),
      );
      const steps = box("div", "pretrade-workflow", ...[
        ["01", "Build", "Add one order or a complete basket."],
        ["02", "Simulate", "Recalculate the portfolio after the basket."],
        ["03", "Compare", "Review before and after values side by side."],
      ].map(([number, title, description]) => box("div", "pretrade-workflow-step",
        createElement("span", "pretrade-step-number", number),
        createElement("strong", "", title),
        createElement("span", "", description),
      )));
      content.appendChild(box("section", "pretrade-start-card", copy, steps));
      return;
    }
    content.append(
      renderPortfolioImpact(state.result),
      renderHoldings(state.result),
      renderExposure(state.result),
    );
  }

  function render() {
    content.innerHTML = "";
    const heroCopy = box("div", "pretrade-hero-copy",
      createElement("p", "pretrade-eyebrow", "Portfolio comparison studio"),
      createElement("h1", "", `${state.walletId} Pre-Trade`),
      createElement("p", "", "Model the complete portfolio impact before capital moves."),
    );
    const heroMeta = box("div", "pretrade-hero-meta",
      createElement("span", "pretrade-meta-label", "READ-ONLY SIMULATION"),
      createElement("strong", "", "Before / After"),
      createElement("span", "", "Portfolio / cash / allocation"),
    );
    content.append(box("section", "pretrade-hero", heroCopy, heroMeta), renderBasketEditor());
    renderResult();
  }

  async function api(path, errorMessage, options) {
    const response = await fetch(path, options);
    const payload = await readResponsePayload(response);
    if (!response.ok) throw new Error(payload.detail || errorMessage);
    return payload;
  }

  async function loadSecurityOptions() {
    if (state.optionsWalletId === state.walletId) return;
    state.optionsLoading = true;
    state.optionsError = "";
    render();
    try {
      const payload = await api(
        `/wallets/${encodeURIComponent(state.walletId)}/pre-trade/securities`,
        "The security universe could not be loaded.",
      );
      state.securityOptions = (payload.securities || []).map((security) => ({
        code: security.code,
        isin: security.isin,
        currentlyHeld: Boolean(security.currently_held),
      }));
      state.currentPortfolio = payload.portfolio_snapshot || null;
      state.currentAsOfDate = payload.as_of_date || "";
      state.optionsWalletId = state.walletId;
    } catch (error) {
      state.securityOptions = [];
      state.currentPortfolio = null;
      state.currentAsOfDate = "";
      state.optionsError = error.message;
    } finally {
      state.optionsLoading = false;
      render();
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
      const payload = await api(
        `/wallets/${encodeURIComponent(state.walletId)}/pre-trade/simulations`,
        "The simulation could not be completed.",
        { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ trades }) },
      );
      state.result = payload;
    } catch (error) {
      state.result = null;
      state.error = error.message;
    } finally {
      state.busy = false;
      render();
    }
  }

  function resetWallet(walletId) {
    Object.assign(state, initialState(walletId));
  }

  return {
    activate(walletId) {
      if (state.walletId !== walletId) resetWallet(walletId);
      render();
      loadSecurityOptions();
    },
    setWallet(walletId) {
      if (state.walletId === walletId) return;
      resetWallet(walletId);
      if (content.isConnected) {
        render();
        loadSecurityOptions();
      }
    },
  };
};
