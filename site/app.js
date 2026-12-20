/* Manager directory UI. All names/tenures/metrics come from the generated data snapshot. */
(function () {
  'use strict';

  const $ = (selector) => document.querySelector(selector);
  const state = { data: null, view: 'directory', selected: null, query: '' };
  const search = $('#managerSearch');
  const suggestions = $('#suggestions');

  function esc(value) {
    return String(value == null ? '' : value).replace(/[&<>"']/g, (char) => ({
      '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
    })[char]);
  }
  function number(value, digits) {
    return value == null || !Number.isFinite(Number(value)) ? '—' : Number(value).toFixed(digits == null ? 2 : digits);
  }
  function pct(value, digits) {
    return value == null || !Number.isFinite(Number(value)) ? '—' : number(value, digits) + '%';
  }
  function fullDate(value) {
    if (!value || value === 'present') return value === 'present' ? 'Present' : '—';
    const parsed = new Date(value + 'T00:00:00Z');
    return Number.isNaN(parsed.getTime()) ? value : new Intl.DateTimeFormat(undefined, { day: 'numeric', month: 'short', year: 'numeric', timeZone: 'UTC' }).format(parsed);
  }
  function matchesManager(manager, query) {
    const q = String(query || '').toLocaleLowerCase();
    return !q || manager.name.toLocaleLowerCase().includes(q) ||
      (manager.aliases || []).some((alias) => alias.toLocaleLowerCase().includes(q));
  }
  function categoryOptions() {
    const categories = Array.from(new Set(state.data.managers.flatMap((manager) => manager.tenures.map((tenure) => tenure.category).filter(Boolean)))).sort();
    $('#categoryFilter').insertAdjacentHTML('beforeend', categories.map((category) => '<option value="' + esc(category) + '">' + esc(category) + '</option>').join(''));
  }
  function getFilters() {
    return {
      query: state.query.trim().toLocaleLowerCase(),
      minYears: Number($('#minYears').value || 0),
      confidence: $('#confidence').value,
      category: $('#categoryFilter').value.toLocaleLowerCase()
    };
  }
  function selectedTenures(manager, filters) {
    return manager.tenures.filter((tenure) => {
      const query = filters.query;
      const matchesQuery = !query || matchesManager(manager, query) || tenure.scheme_name.toLocaleLowerCase().includes(query) || String(tenure.scheme_code).includes(query);
      const matchesYears = Number(tenure.years || 0) >= filters.minYears;
      const matchesConfidence = filters.confidence !== 'high' || tenure.confidence === 'high';
      const matchesCategory = !filters.category || String(tenure.category || '').toLocaleLowerCase().includes(filters.category);
      return matchesQuery && matchesYears && matchesConfidence && matchesCategory;
    });
  }
  function aggregate(manager, filters) {
    const selected = selectedTenures(manager, filters);
    const included = selected.filter((tenure) => tenure.cagr != null && Number.isFinite(Number(tenure.cagr)));
    if (!included.length) return null;
    const years = included.map((tenure) => Number(tenure.years || 0));
    const totalYears = years.reduce((sum, value) => sum + value, 0);
    const weightedCagr = totalYears ? included.reduce((sum, tenure) => sum + Number(tenure.cagr) * Number(tenure.years || 0), 0) / totalYears : null;
    const alphas = included.map((tenure) => tenure.alpha).filter((value) => value != null && Number.isFinite(Number(value))).map(Number);
    const hits = included.map((tenure) => tenure.hit_rate).filter((value) => value != null && Number.isFinite(Number(value))).map(Number);
    return {
      weighted_cagr_pct: weightedCagr == null ? null : Number(weightedCagr.toFixed(2)),
      avg_alpha_pct: alphas.length ? Number((alphas.reduce((sum, value) => sum + value, 0) / alphas.length).toFixed(2)) : null,
      consistency_pct: alphas.length ? Number((100 * alphas.filter((value) => value > 0).length / alphas.length).toFixed(1)) : null,
      avg_hit_rate_pct: hits.length ? Number((hits.reduce((sum, value) => sum + value, 0) / hits.length).toFixed(1)) : null,
      total_years: Number(totalYears.toFixed(1)),
      n_tenures: selected.length
    };
  }
  function metric(value, digits) {
    const positive = value != null && Number.isFinite(Number(value)) && Number(value) > 0;
    return '<span class="metric ' + (value == null ? 'na' : positive ? 'good' : '') + '">' + esc(pct(value, digits)) + '</span>';
  }
  function managersFiltered() {
    const filters = getFilters();
    const records = state.data.managers.map((manager) => ({ manager, aggregate: aggregate(manager, filters) }))
      .filter((item) => !filters.query || matchesManager(item.manager, filters.query) || item.manager.tenures.some((tenure) => tenure.scheme_name.toLocaleLowerCase().includes(filters.query) || String(tenure.scheme_code).includes(filters.query)))
      .filter((item) => selectedTenures(item.manager, filters).length > 0);
    return records;
  }
  function sortRecords(records, key) {
    return records.sort((left, right) => {
      if (key === 'name') return left.manager.name.localeCompare(right.manager.name);
      const a = left.aggregate && left.aggregate[key];
      const b = right.aggregate && right.aggregate[key];
      if (a == null && b == null) return left.manager.name.localeCompare(right.manager.name);
      if (a == null) return 1;
      if (b == null) return -1;
      return Number(b) - Number(a);
    });
  }
  function renderDirectory() {
    const records = sortRecords(managersFiltered(), $('#sortBy').value);
    $('#directoryCount').textContent = records.length;
    $('#directoryDescription').textContent = records.length + ' matching manager record' + (records.length === 1 ? '' : 's') + ' · tenure and performance fields are calculated from the published snapshot.';
    $('#managerTable').innerHTML = records.map(({ manager, aggregate: stats }) => {
      const selected = selectedTenures(manager, getFilters());
      const highs = selected.filter((tenure) => tenure.confidence === 'high').length;
      const coverage = selected.length + ' tenure' + (selected.length === 1 ? '' : 's') + ' · ' + highs + ' high-confidence';
      return '<tr><td><span class="manager-name">' + esc(manager.name) + '</span><span class="manager-meta">' + esc(coverage) + '</span></td>' +
        '<td>' + metric(stats && stats.weighted_cagr_pct) + '</td><td>' + metric(stats && stats.avg_alpha_pct) + '</td><td>' + metric(stats && stats.consistency_pct, 1) + '</td>' +
        '<td class="metric">' + (stats ? esc(stats.n_tenures) : '0') + '</td><td><button class="open-manager" type="button" data-manager="' + esc(manager.name) + '">Inspect →</button></td></tr>';
    }).join('');
    $('#emptyDirectory').hidden = records.length !== 0;
  }
  function renderRankings() {
    const records = sortRecords(managersFiltered().filter((item) => item.aggregate), $('#sortByRank').value);
    $('#rankingTable').innerHTML = records.map(({ manager, aggregate: stats }, index) => '<tr><td class="metric">' + (index + 1) + '</td>' +
      '<td><span class="manager-name">' + esc(manager.name) + '</span><span class="manager-meta">' + esc(manager.tenure_count) + ' mapped total · ' + esc(number(stats.total_years, 1)) + ' years included</span></td>' +
      '<td>' + metric(stats.weighted_cagr_pct) + '</td><td>' + metric(stats.avg_alpha_pct) + '</td><td>' + metric(stats.consistency_pct, 1) + '</td><td class="metric">' + esc(stats.n_tenures) + '</td></tr>').join('');
    $('#emptyRankings').hidden = records.length !== 0;
  }
  function renderSuggestions() {
    const query = search.value.trim().toLocaleLowerCase();
    $('#clearSearch').hidden = !search.value;
    if (!query) { suggestions.hidden = true; suggestions.innerHTML = ''; return; }
    const matches = state.data.managers.filter((manager) => matchesManager(manager, query));
    suggestions.innerHTML = matches.slice(0, 8).map((manager) => '<button class="suggestion" type="button" role="option" data-manager="' + esc(manager.name) + '"><span>' + esc(manager.name) + '</span><small>' + manager.tenure_count + ' mapped tenure' + (manager.tenure_count === 1 ? '' : 's') + '</small></button>').join('');
    if (!matches.length) suggestions.innerHTML = '<div class="suggestion"><span>No manager name match in this dataset.</span><small>' + state.data.manager_count + ' total</small></div>';
    suggestions.hidden = false;
  }
  function renderDetail(name) {
    const manager = state.data.managers.find((item) => item.name.toLocaleLowerCase() === name.toLocaleLowerCase());
    if (!manager) return;
    state.selected = manager.name;
    const filters = getFilters();
    const stats = aggregate(manager, { ...filters, query: '' });
    const full = manager.aggregate || {};
    const rows = selectedTenures(manager, { ...filters, query: '' }).slice().sort((a, b) => a.start.localeCompare(b.start));
    const aggregateSource = stats || full;
    const errorBanner = manager.error ? '<div class="empty">Could not compute the entire scorecard during this build: ' + esc(manager.error) + '</div>' : '';
    const tenureHtml = rows.map((tenure) => {
      const bm = state.data.benchmarks[tenure.bench_alias] || {};
      const confidence = tenure.confidence === 'high' ? 'high' : 'medium';
      const endText = tenure.end === 'present' ? 'Present' : fullDate(tenure.end);
      const navSpan = tenure.nav_start && tenure.nav_end ? fullDate(tenure.nav_start) + ' — ' + fullDate(tenure.nav_end) + ' (' + number(tenure.years, 2) + ' measured years) · ' + number(tenure.nav_observations, 0) + ' NAV points' : 'NAV coverage unavailable in this build';
      const source = tenure.source ? esc(tenure.source) : 'No source specified';
      const precision = [tenure.start_precision === 'month' ? 'start month only' : '', tenure.end_precision === 'month' ? 'end month only' : ''].filter(Boolean).join(' · ');
      const attribution = tenure.attribution_scope === 'shared' ? '<div class="attribution-note"><b>Team attribution:</b> ' + esc(tenure.attribution_note || 'This was a co-managed period; scheme returns are not separable by individual manager.') + '</div>' : '';
      const sourceLinks = (tenure.source_url ? '<a href="' + esc(tenure.source_url) + '" target="_blank" rel="noreferrer">Primary source ↗</a>' : '') + (tenure.corroborating_url ? ' · <a href="' + esc(tenure.corroborating_url) + '" target="_blank" rel="noreferrer">Corroborating source ↗</a>' : '');
      const benchmarkCodes = (bm.scheme_codes || []).join(', ');
      const benchmark = esc(bm.name || tenure.bench_alias || 'Not available') + (benchmarkCodes ? ' · AMFI scheme code' + (bm.scheme_codes.length > 1 ? 's ' : ' ') + esc(benchmarkCodes) : '');
      return '<article class="tenure-card"><div class="tenure-title"><div><h4>' + esc(tenure.scheme_name) + '</h4><p>' + esc(tenure.category) + ' · ' + esc(tenure.role || 'Role not specified') + ' · ' + fullDate(tenure.start) + ' — ' + endText + ' · ' + esc(number(tenure.tenure_years, 2)) + ' assigned years' + (precision ? ' · ' + esc(precision) : '') + '</p></div><span class="confidence ' + confidence + '">' + esc(confidence) + ' confidence</span></div>' +
        '<div class="tenure-metrics"><div><span>Fund CAGR</span><strong>' + esc(pct(tenure.cagr)) + '</strong></div><div><span>Volatility</span><strong>' + esc(pct(tenure.vol)) + '</strong></div><div><span>Max drawdown</span><strong>' + esc(pct(tenure.max_dd)) + '</strong></div><div><span>Benchmark CAGR</span><strong>' + esc(pct(tenure.bench_cagr)) + '</strong></div><div><span>Annualized alpha</span><strong>' + esc(pct(tenure.alpha)) + '</strong></div><div><span>Beta</span><strong>' + esc(number(tenure.beta, 3)) + '</strong></div><div><span>Information ratio</span><strong>' + esc(number(tenure.ir, 3)) + '</strong></div><div><span>Up capture</span><strong>' + esc(pct(tenure.up_cap, 1)) + '</strong></div><div><span>Down capture</span><strong>' + esc(pct(tenure.dn_cap, 1)) + '</strong></div><div><span>Daily hit rate</span><strong>' + esc(pct(tenure.hit_rate, 1)) + '</strong></div><div><span>Calmar ratio</span><strong>' + esc(number(tenure.calmar, 3)) + '</strong></div><div><span>Benchmark</span><strong title="' + esc(benchmark) + '">' + esc(bm.name || tenure.bench_alias || '—') + '</strong></div></div>' +
        '<div class="provenance-row"><div><b>AMFI NAV coverage:</b> ' + esc(navSpan) + ' · <a href="https://api.mfapi.in/mf/' + encodeURIComponent(tenure.scheme_code) + '" target="_blank" rel="noreferrer">scheme history ↗</a>' + attribution + '</div><div><b>Tenure source:</b> ' + source + '<br>' + sourceLinks + '<br><b>Benchmark proxy:</b> ' + benchmark + '</div></div></article>';
    }).join('');
    $('#detailView').innerHTML = '<div class="detail-top"><div><div class="eyebrow">Manager scorecard · ' + esc(rows.length) + ' tenure' + (rows.length === 1 ? '' : 's') + ' shown</div><h2>' + esc(manager.name) + '</h2><p>' + esc(manager.tenure_count) + ' curated tenure records in the source dataset · metrics based on the current filters shown in the aggregate.</p></div><button class="close-detail" id="closeDetail" type="button">Close ×</button></div>' + errorBanner +
      '<div class="stats"><div class="stat"><span>Weighted CAGR</span><strong class="positive">' + esc(pct(aggregateSource.weighted_cagr_pct)) + '</strong></div><div class="stat"><span>Average alpha</span><strong>' + esc(pct(aggregateSource.avg_alpha_pct)) + '</strong></div><div class="stat"><span>Alpha consistency</span><strong>' + esc(pct(aggregateSource.consistency_pct, 1)) + '</strong></div><div class="stat"><span>Mean daily hit rate</span><strong>' + esc(pct(aggregateSource.avg_hit_rate_pct, 1)) + '</strong></div><div class="stat"><span>Years represented</span><strong>' + esc(number(aggregateSource.total_years, 1)) + '</strong></div></div>' +
      '<div class="tenure-head"><h3>Mapped scheme tenures</h3><small>Blank metrics mean data or benchmark coverage was insufficient—not zero performance.</small></div><div class="tenure-grid">' + (tenureHtml || '<div class="empty">No tenures match the current filters. Adjust them to see the full record.</div>') + '</div>';
    $('#detailView').hidden = false;
    $('#detailView').scrollIntoView({ behavior: 'smooth', block: 'start' });
  }
  function setView(view) {
    state.view = view;
    document.querySelectorAll('.tab').forEach((tab) => tab.classList.toggle('active', tab.dataset.view === view));
    $('#directoryView').hidden = view !== 'directory';
    $('#rankingsView').hidden = view !== 'rankings';
    if (view === 'directory') renderDirectory(); else renderRankings();
  }
  function renderAll() {
    renderDirectory();
    renderRankings();
    if (state.selected) renderDetail(state.selected);
  }
  async function load() {
    $('#loading').hidden = false;
    $('#errorState').hidden = true;
    $('#directoryView').hidden = true;
    $('#rankingsView').hidden = true;
    try {
      const response = await fetch('./data.json', { cache: 'no-store' });
      if (!response.ok) throw new Error('Data snapshot returned HTTP ' + response.status);
      const data = await response.json();
      if (data.schema_version !== 1 || !Array.isArray(data.managers)) throw new Error('The published data snapshot has an unsupported format.');
      state.data = data;
      $('#snapshotStatus').textContent = 'Snapshot ' + fullDate(data.generated_at.slice(0, 10)) + ' · ' + data.manager_count + ' managers';
      $('#provenance').textContent = 'Snapshot built ' + data.generated_at + ' · ' + data.scorecard_count + '/' + data.manager_count + ' scorecards computed · risk-free series through ' + data.risk_free_latest_date + ' · ' + data.risk_free_source + '. Snapshot is updated by the scheduled/project data build; it is not a real-time quote.';
      categoryOptions();
      $('#loading').hidden = true;
      $('#directoryView').hidden = false;
      setView('directory');
      renderSuggestions();
    } catch (error) {
      $('#loading').hidden = true;
      $('#errorState').hidden = false;
      $('#errorMessage').textContent = error.message + ' Check that the site data build completed and that data.json is published beside this page.';
    }
  }

  search.addEventListener('input', () => {
    state.query = search.value;
    renderSuggestions();
    renderAll();
  });
  $('#searchButton').addEventListener('click', () => {
    const exact = state.data && state.data.managers.find((item) => item.name.toLocaleLowerCase() === search.value.trim().toLocaleLowerCase() || (item.aliases || []).some((alias) => alias.toLocaleLowerCase() === search.value.trim().toLocaleLowerCase()));
    if (exact) renderDetail(exact.name);
    else { state.query = search.value; renderAll(); }
    suggestions.hidden = true;
  });
  $('#clearSearch').addEventListener('click', () => { search.value = ''; state.query = ''; suggestions.hidden = true; renderAll(); search.focus(); });
  suggestions.addEventListener('click', (event) => {
    const button = event.target.closest('[data-manager]');
    if (!button) return;
    search.value = button.dataset.manager;
    state.query = button.dataset.manager;
    suggestions.hidden = true;
    renderAll();
    renderDetail(button.dataset.manager);
  });
  $('#managerTable').addEventListener('click', (event) => {
    const button = event.target.closest('[data-manager]');
    if (button) renderDetail(button.dataset.manager);
  });
  document.querySelectorAll('.tab').forEach((tab) => tab.addEventListener('click', () => setView(tab.dataset.view)));
  ['minYears', 'confidence', 'categoryFilter', 'sortBy', 'sortByRank'].forEach((id) => $('#' + id).addEventListener('change', renderAll));
  $('#resetFilters').addEventListener('click', () => {
    search.value = ''; state.query = ''; $('#minYears').value = '0'; $('#confidence').value = 'any'; $('#categoryFilter').value = ''; $('#sortBy').value = 'weighted_cagr_pct'; $('#sortByRank').value = 'weighted_cagr_pct'; suggestions.hidden = true; renderAll();
  });
  $('#retryButton').addEventListener('click', load);
  $('#detailView').addEventListener('click', (event) => {
    if (event.target.closest('#closeDetail')) { $('#detailView').hidden = true; state.selected = null; }
  });
  load();
}());
