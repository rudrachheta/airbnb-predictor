document.addEventListener("DOMContentLoaded", () => {
  const form = document.getElementById("prediction-form");
  const submitBtn = document.getElementById("submit-btn");
  const resetDefaultsBtn = document.getElementById("reset-defaults-btn");
  const predictAgainBtn = document.getElementById("predict-again-btn");
  const globalError = document.getElementById("form-global-error");

  const resultCard = document.getElementById("result-card");
  const resultPriceEur = document.getElementById("result-price-eur");
  const resultLogNote = document.getElementById("result-log-note");
  const resultOccupancyBadge = document.getElementById("result-occupancy-badge");
  const resultOccupancyProb = document.getElementById("result-occupancy-prob");
  const resultSummaryText = document.getElementById("result-summary-text");

  const inputs = Array.from(form.querySelectorAll("input[type='number']"));

  function clearErrors() {
    globalError.hidden = true;
    globalError.textContent = "";
    inputs.forEach((input) => {
      input.classList.remove("input-invalid");
      const errEl = document.getElementById(`error-${input.name}`);
      if (errEl) errEl.textContent = "";
    });
  }

  function validateClientInputs() {
    clearErrors();
    let valid = true;
    const payload = {};

    inputs.forEach((input) => {
      const label = form.querySelector(`label[for="${input.id}"]`)?.textContent || input.name;
      const errEl = document.getElementById(`error-${input.name}`);
      const raw = input.value.trim();
      const min = parseFloat(input.min);
      const max = parseFloat(input.max);
      const expectedType = input.dataset.type;

      if (raw === "") {
        input.classList.add("input-invalid");
        if (errEl) errEl.textContent = `${label} is required.`;
        valid = false;
        return;
      }

      const num = Number(raw);
      if (!Number.isFinite(num)) {
        input.classList.add("input-invalid");
        if (errEl) errEl.textContent = `${label} must be a valid number.`;
        valid = false;
        return;
      }

      if (expectedType === "int" && !Number.isInteger(num)) {
        input.classList.add("input-invalid");
        if (errEl) errEl.textContent = `${label} must be a whole number.`;
        valid = false;
        return;
      }

      if (num < min || num > max) {
        input.classList.add("input-invalid");
        if (errEl) errEl.textContent = `Enter a value between ${min} and ${max}.`;
        valid = false;
        return;
      }

      payload[input.name] = num;
    });

    return { valid, payload };
  }

  function renderResult(data) {
    const u = data.inputs_used;
    const priceFormatted = Number(data.predicted_price_eur).toLocaleString("en-US", {
      minimumFractionDigits: 2,
      maximumFractionDigits: 2,
    });

    resultPriceEur.textContent = `€${priceFormatted} / night`;
    resultLogNote.textContent = `Predicted log(price + 1): ${data.predicted_log_price} (converted to Euros)`;

    resultOccupancyBadge.textContent = data.high_occupancy_label;
    resultOccupancyBadge.classList.remove("is-high", "is-standard");
    resultOccupancyBadge.classList.add(data.high_occupancy ? "is-high" : "is-standard");

    resultOccupancyProb.textContent = `Model probability of ≥ 70% annual occupancy: ${data.high_occupancy_probability_pct}%`;

    resultSummaryText.textContent =
      `${u.accommodates} guest${u.accommodates === 1 ? "" : "s"} · ` +
      `${u.bedrooms} bedroom${u.bedrooms === 1 ? "" : "s"} · ` +
      `${u.bathrooms_num} bathroom${u.bathrooms_num === 1 ? "" : "s"} · ` +
      `${u.amenities_count} amenities · ` +
      `${u.review_scores_rating}/5.0 rating (${u.rev_total_count} reviews) · ` +
      `${u.cal_avg_min_nights} min nights · ` +
      `${u.cal_occupancy_rate_pct}% occupancy input for price regression.`;

    resultCard.hidden = false;
    resultCard.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const { valid, payload } = validateClientInputs();
    if (!valid) return;

    submitBtn.disabled = true;
    submitBtn.textContent = "Predicting...";

    try {
      const response = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await response.json();

      if (!response.ok) {
        if (data.field_errors) {
          Object.entries(data.field_errors).forEach(([field, msg]) => {
            const input = document.getElementById(`field-${field}`);
            const errEl = document.getElementById(`error-${field}`);
            if (input) input.classList.add("input-invalid");
            if (errEl) errEl.textContent = msg;
          });
        }
        globalError.textContent = data.error || "Unable to generate prediction.";
        globalError.hidden = false;
        return;
      }

      renderResult(data);
    } catch (err) {
      globalError.textContent = "Network error while contacting the prediction server.";
      globalError.hidden = false;
    } finally {
      submitBtn.disabled = false;
      submitBtn.textContent = "Predict Price";
    }
  });

  resetDefaultsBtn.addEventListener("click", () => {
    form.reset();
    clearErrors();
  });

  predictAgainBtn.addEventListener("click", () => {
    resultCard.hidden = true;
    clearErrors();
    document.getElementById("predict").scrollIntoView({ behavior: "smooth", block: "start" });
    document.getElementById("field-accommodates").focus({ preventScroll: true });
  });
});
