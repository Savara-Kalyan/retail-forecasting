'use strict';

// ── Set today's date as default ───────────────────────────────────
document.getElementById('date').valueAsDate = new Date();

// ── Helpers ───────────────────────────────────────────────────────
function fmt(n) {
  return '$ ' + Number(n).toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
}

function showResult(pred, meta) {
  const box = document.getElementById('result-box');
  document.getElementById('prediction-value').textContent = fmt(pred.predicted_sales);
  document.getElementById('result-meta').textContent =
    `Store ${pred.store_id}  ·  ${pred.date}  ·  Model: ${pred.model_used}`;

  const latency = pred.inputs?._latency_ms;
  const details = document.getElementById('result-details');
  details.innerHTML = [
    `<span>Store Type: <strong>${meta.store_type}</strong></span>`,
    `<span>Location: <strong>${meta.location_type}</strong>  Region: <strong>${meta.region_code}</strong></span>`,
    `<span>Holiday: <strong>${meta.holiday ? 'Yes' : 'No'}</strong>  Discount: <strong>${meta.discount ? 'Yes' : 'No'}</strong></span>`,
    latency ? `<span style="margin-top:.4rem;opacity:.7;">Response time: ${latency} ms</span>` : '',
  ].join('');

  box.classList.remove('hidden');
  box.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

function showError(msg) {
  const box = document.getElementById('error-box');
  box.textContent = '⚠  ' + msg;
  box.classList.remove('hidden');
}

function clearFeedback() {
  document.getElementById('result-box').classList.add('hidden');
  document.getElementById('error-box').classList.add('hidden');
}

// ── Single prediction ─────────────────────────────────────────────
document.getElementById('predict-form').addEventListener('submit', async (e) => {
  e.preventDefault();
  clearFeedback();

  const btn = document.getElementById('predict-btn');
  btn.disabled = true;
  btn.innerHTML = '<span class="btn-icon">&#8987;</span> Predicting…';

  const payload = {
    store_id:      parseInt(document.getElementById('store_id').value),
    store_type:    document.getElementById('store_type').value,
    location_type: document.getElementById('location_type').value,
    region_code:   document.getElementById('region_code').value,
    date:          document.getElementById('date').value,
    holiday:       document.getElementById('holiday').checked ? 1 : 0,
    discount:      document.getElementById('discount').checked ? 1 : 0,
    recent_sales:  parseFloat(document.getElementById('recent_sales').value) || 42784,
  };

  try {
    const res  = await fetch('/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const data = await res.json();

    if (!res.ok) throw new Error(data.detail || 'Prediction failed');
    showResult(data, payload);

  } catch (err) {
    showError(err.message);
  } finally {
    btn.disabled = false;
    btn.innerHTML = '<span class="btn-icon">&#9889;</span> Predict Sales';
  }
});

// ── Batch prediction ──────────────────────────────────────────────
window.batchPredict = async function () {
  const input  = document.getElementById('batch-input').value.trim();
  const result = document.getElementById('batch-result');
  result.classList.add('hidden');

  const btn = document.getElementById('batch-btn');
  btn.disabled = true;
  btn.innerHTML = '<span class="btn-icon">&#8987;</span> Running…';

  let records;
  try {
    records = JSON.parse(input);
    if (!Array.isArray(records)) throw new Error('Input must be a JSON array');
  } catch (err) {
    result.textContent = 'JSON parse error: ' + err.message;
    result.classList.remove('hidden');
    btn.disabled = false;
    btn.innerHTML = '<span class="btn-icon">&#128640;</span> Run Batch Prediction';
    return;
  }

  try {
    const res  = await fetch('/predict/batch', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ records }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Batch prediction failed');
    result.textContent = JSON.stringify(data, null, 2);
  } catch (err) {
    result.textContent = '⚠  Error: ' + err.message;
  } finally {
    result.classList.remove('hidden');
    btn.disabled = false;
    btn.innerHTML = '<span class="btn-icon">&#128640;</span> Run Batch Prediction';
  }
};

// ── Copy code blocks ──────────────────────────────────────────────
window.copyCode = function (btn) {
  const pre  = btn.closest('.curl-block').querySelector('pre');
  navigator.clipboard.writeText(pre.textContent).then(() => {
    btn.textContent = 'Copied!';
    setTimeout(() => (btn.textContent = 'Copy'), 1800);
  });
};
