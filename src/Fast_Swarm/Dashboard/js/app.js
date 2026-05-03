/**
 * CoinSwarm Command Center v2.0 - All Phases Dashboard
 * Covers: Overview, Pipeline, Evolution, Paper Trading, Regimes,
 *         Market, Patterns, Agents, Trades, System
 */

const API_URL = window.location.origin;
const REFRESH_INTERVAL = 60000;
const CACHE_TTL = 30000;

let currentPage = 'overview';
let agentsData = [];
let patternsData = [];
let tradesData = [];
let currentSort = { agents: 'fitness_score', agents_dir: 'desc', patterns: 'fitness_score', patterns_dir: 'desc' };
let currentFilters = {
    agents: { live_status: 'backtest', min_generation: null, min_level: null, min_fitness: null, min_backtests: null },
    patterns: { origin: null, timeframe: null, min_trades: null }
};
let pagination = { agents: { page: 0, total: 0, perPage: 50 }, patterns: { page: 0, total: 0, perPage: 50 } };
let throughputHistory = [];
let eventSource = null;

const cache = new Map();

async function fetchWithCache(url, maxAgeMs) {
    maxAgeMs = maxAgeMs || CACHE_TTL;
    var cached = cache.get(url);
    if (cached && (Date.now() - cached.timestamp < maxAgeMs)) return cached.data;
    try {
        var response = await fetch(API_URL + url);
        if (!response.ok) throw new Error('HTTP ' + response.status);
        var data = await response.json();
        cache.set(url, { data: data, timestamp: Date.now() });
        return data;
    } catch (error) {
        if (cached) return cached.data;
        throw error;
    }
}

function invalidateCache(pattern) {
    for (var key of cache.keys()) {
        if (!pattern || key.includes(pattern)) cache.delete(key);
    }
}

// ============================================
// SSE
// ============================================

function initSSE() {
    if (eventSource) eventSource.close();
    eventSource = new EventSource(API_URL + '/system/events');
    eventSource.onmessage = function(event) {
        try {
            var msg = JSON.parse(event.data);
            if (msg.type === 'orchestrator') {
                updatePipelineFromSSE(msg.data);
                updateOverviewPipeline(msg.data);
            } else if (msg.type === 'streams') {
                updateStreamStatus(msg.data);
            }
        } catch (e) { /* ignore parse errors */ }
    };
    eventSource.onerror = function() {};
}

function updatePipelineFromSSE(data) {
    var phases = ['loading_windows','testing_patterns','testing_agents','evolution','pattern_discovery','cooldown'];
    var rings = ['load','pat','agt','evo','disc','cool'];
    var current = (data.phase || '').toLowerCase();

    phases.forEach(function(phase, i) {
        var ring = document.getElementById('phase-' + rings[i] + '-ring');
        var status = document.getElementById('phase-' + rings[i] + '-status');
        var card = ring ? ring.closest('.phase-card') : null;
        if (!ring || !status) return;
        var isActive = current === phase;
        var isDone = phases.indexOf(current) > i;
        ring.style.strokeDashoffset = isDone ? 283 : (isActive ? 141 : 283);
        status.textContent = isDone ? 'DONE' : (isActive ? 'RUNNING' : 'IDLE');
        status.className = 'phase-status' + (isActive ? ' running' : '');
        if (card) card.className = 'phase-card' + (isActive ? ' active' : '');
    });

    var el = document.getElementById('pipe-windows');
    if (el) el.textContent = data.windows_loaded || 0;
    el = document.getElementById('pipe-patterns');
    if (el) el.textContent = (data.patterns_tested || 0) + '/' + (data.patterns_total || 0);
    el = document.getElementById('pipe-agents');
    if (el) el.textContent = (data.agents_tested || 0) + '/' + (data.agents_total || 0);
    el = document.getElementById('pipe-cycles');
    if (el) el.textContent = data.cycles_completed || 0;

    if (data.patterns_total > 0) updateBar('pipe-patterns-bar', (data.patterns_tested / data.patterns_total) * 100);
    if (data.agents_total > 0) updateBar('pipe-agents-bar', (data.agents_tested / data.agents_total) * 100);

    var pv = document.getElementById('header-pipeline-value');
    if (pv) pv.textContent = current ? current.replace(/_/g, ' ').toUpperCase() : 'IDLE';
}

function updateOverviewPipeline(data) {
    var phases = ['loading_windows','testing_patterns','testing_agents','evolution','pattern_discovery','cooldown'];
    var current = (data.phase || '').toLowerCase();
    var container = document.getElementById('ov-pipeline-phases');
    if (!container) return;
    var steps = container.querySelectorAll('.pipeline-step');
    steps.forEach(function(step) {
        var phase = step.getAttribute('data-phase');
        var isActive = current === phase;
        var isDone = phases.indexOf(current) > phases.indexOf(phase);
        step.className = 'pipeline-step' + (isActive ? ' active' : (isDone ? ' done' : ''));
    });
}

function updateStreamStatus(streams) {
    var allConnected = true;
    var count = 0;
    var connected = 0;
    Object.values(streams).forEach(function(s) {
        count++;
        if (s.state === 'connected') connected++;
        else allConnected = false;
    });
    var si = document.getElementById('system-status');
    if (si) {
        si.className = 'status-indicator' + (allConnected ? '' : ' offline');
        si.querySelector('.status-text').textContent = allConnected ? 'ONLINE' : connected + '/' + count;
    }
}

// ============================================
// INIT
// ============================================

document.addEventListener('DOMContentLoaded', function() {
    initNavigation();
    initControls();
    initClock();
    initSSE();
    startDataRefresh();
    addLogEntry('SYSTEM', 'All-Phases Dashboard initialized');
});

function initNavigation() {
    document.querySelectorAll('.nav-btn').forEach(function(btn) {
        btn.addEventListener('click', function() { navigateTo(btn.dataset.page); });
    });
}

function navigateTo(page) {
    document.querySelectorAll('.nav-btn').forEach(function(btn) {
        btn.classList.toggle('active', btn.dataset.page === page);
    });
    document.querySelectorAll('.page').forEach(function(p) {
        p.classList.toggle('active', p.id === 'page-' + page);
    });
    currentPage = page;
    switch(page) {
        case 'overview': fetchOverviewData(); break;
        case 'pipeline': fetchPipelineData(); break;
        case 'evolution': fetchEvolutionData(); break;
        case 'paper': fetchPaperData(); break;
        case 'regimes': fetchRegimesData(); break;
        case 'market': fetchMarketData(); break;
        case 'patterns': fetchPatternsData(); break;
        case 'agents': fetchAgentsData(); break;
        case 'trades': fetchTradesData(); break;
        case 'system': fetchSystemData(); break;
    }
}

function initControls() {
    bindBtn('btn-pipe-start', function() { triggerAction('/system/orchestrator/start', 'POST', 'Pipeline started'); });
    bindBtn('btn-pipe-stop', function() { triggerAction('/system/orchestrator/stop', 'POST', 'Pipeline stopped'); });
    bindBtn('btn-spawn', spawnAgentsWithPrompt);
    bindBtn('btn-backtest', triggerBacktestWithProgress);
    bindBtn('btn-cull', cullWithPreview);
    bindBtn('btn-chaos', function() { triggerAction('/system/robustness/trigger_chaos', 'POST', 'Chaos triggered'); });
    bindBtn('btn-paper-refresh', function() { invalidateCache('/trading/'); fetchPaperData(); });

    document.querySelectorAll('#page-patterns .sort-btn').forEach(function(btn) {
        btn.addEventListener('click', function() {
            var key = btn.dataset.sort;
            if (currentSort.patterns === key) {
                currentSort.patterns_dir = currentSort.patterns_dir === 'desc' ? 'asc' : 'desc';
            } else {
                currentSort.patterns = key;
                currentSort.patterns_dir = 'desc';
            }
            document.querySelectorAll('#page-patterns .sort-btn').forEach(function(b) { b.classList.remove('active'); });
            btn.classList.add('active');
            pagination.patterns.page = 0;
            invalidateCache('/patterns');
            fetchPatternsData();
        });
    });
    document.querySelectorAll('#page-agents .sort-btn').forEach(function(btn) {
        btn.addEventListener('click', function() {
            document.querySelectorAll('#page-agents .sort-btn').forEach(function(b) { b.classList.remove('active'); });
            btn.classList.add('active');
            currentSort.agents = btn.dataset.sort;
            currentSort.agents_dir = 'desc';
            pagination.agents.page = 0;
            invalidateCache('/agents');
            fetchAgentsData();
        });
    });

    // Agent filter controls
    var agentStatusFilter = document.getElementById('filter-agent-status');
    if (agentStatusFilter) agentStatusFilter.addEventListener('change', function() {
        currentFilters.agents.live_status = this.value || null;
        pagination.agents.page = 0;
        invalidateCache('/agents');
        fetchAgentsData();
    });
    var agentGenFilter = document.getElementById('filter-agent-gen');
    if (agentGenFilter) agentGenFilter.addEventListener('change', function() {
        currentFilters.agents.min_generation = this.value ? parseInt(this.value) : null;
        pagination.agents.page = 0;
        invalidateCache('/agents');
        fetchAgentsData();
    });
    var agentLevelFilter = document.getElementById('filter-agent-level');
    if (agentLevelFilter) agentLevelFilter.addEventListener('change', function() {
        currentFilters.agents.min_level = this.value ? parseInt(this.value) : null;
        pagination.agents.page = 0;
        invalidateCache('/agents');
        fetchAgentsData();
    });

    // Pattern filter controls
    var patternOriginFilter = document.getElementById('filter-pattern-origin');
    if (patternOriginFilter) patternOriginFilter.addEventListener('change', function() {
        currentFilters.patterns.origin = this.value || null;
        pagination.patterns.page = 0;
        invalidateCache('/patterns');
        fetchPatternsData();
    });
    var patternTfFilter = document.getElementById('filter-pattern-tf');
    if (patternTfFilter) patternTfFilter.addEventListener('change', function() {
        currentFilters.patterns.timeframe = this.value || null;
        pagination.patterns.page = 0;
        invalidateCache('/patterns');
        fetchPatternsData();
    });
    var patternTradesFilter = document.getElementById('filter-pattern-trades');
    if (patternTradesFilter) patternTradesFilter.addEventListener('change', function() {
        currentFilters.patterns.min_trades = parseInt(this.value) || null;
        pagination.patterns.page = 0;
        invalidateCache('/patterns');
        fetchPatternsData();
    });
}

function bindBtn(id, fn) {
    var el = document.getElementById(id);
    if (el) el.addEventListener('click', fn);
}

function toggleDetails(id) {
    var el = document.getElementById(id);
    if (el) el.classList.toggle('show');
}

async function triggerAction(endpoint, method, msg) {
    addLogEntry('ACTION', 'Triggering ' + endpoint);
    try {
        var r = await fetch(API_URL + endpoint, { method: method });
        addLogEntry(r.ok ? 'SUCCESS' : 'ERROR', r.ok ? msg : 'Failed: ' + r.status);
    } catch (e) { addLogEntry('ERROR', e.message); }
}

async function spawnAgentsWithPrompt() {
    var count = prompt('How many agents to spawn?', '10');
    if (!count) return;
    var n = parseInt(count, 10);
    if (isNaN(n) || n < 1) return;
    addLogEntry('ACTION', 'Spawning ' + n + ' agents...');
    try {
        var r = await fetch(API_URL + '/actions/spawn?count=' + n, { method: 'POST' });
        var d = await r.json();
        addLogEntry(r.ok ? 'SUCCESS' : 'ERROR', r.ok ? 'Spawned ' + n + ' agents' : (d.detail || 'Failed'));
        invalidateCache('/agents');
    } catch (e) { addLogEntry('ERROR', e.message); }
}

var backtestPoll = null;
async function triggerBacktestWithProgress() {
    addLogEntry('ACTION', 'Starting backtest...');
    try {
        var r = await fetch(API_URL + '/actions/backtest', { method: 'POST' });
        addLogEntry(r.ok ? 'INFO' : 'ERROR', r.ok ? 'Backtest started' : 'Failed');
        if (r.ok && backtestPoll) clearInterval(backtestPoll);
        if (r.ok) backtestPoll = setInterval(pollBacktest, 2000);
    } catch (e) { addLogEntry('ERROR', e.message); }
}

async function pollBacktest() {
    try {
        var r = await fetch(API_URL + '/actions/backtest/status');
        var d = await r.json();
        if (d.running) {
            addLogEntry('INFO', 'Backtest: ' + d.progress + '/' + d.total);
        } else {
            clearInterval(backtestPoll); backtestPoll = null;
            addLogEntry('SUCCESS', 'Backtest complete');
        }
    } catch (e) { clearInterval(backtestPoll); }
}

async function cullWithPreview() {
    addLogEntry('ACTION', 'Cull preview...');
    try {
        var r = await fetch(API_URL + '/actions/cull?dry_run=true&survival_rate=0.6', { method: 'POST' });
        var d = await r.json();
        if (!r.ok) { addLogEntry('ERROR', 'Cull preview failed'); return; }
        if (d.would_cull === 0) { addLogEntry('INFO', 'Nothing to cull'); return; }
        if (confirm('Cull ' + d.would_cull + ' agents?')) {
            var cr = await fetch(API_URL + '/actions/cull?survival_rate=0.6', { method: 'POST' });
            addLogEntry(cr.ok ? 'SUCCESS' : 'ERROR', cr.ok ? 'Culled' : 'Failed');
        }
    } catch (e) { addLogEntry('ERROR', e.message); }
}

function initClock() { updateClock(); setInterval(updateClock, 1000); }
function updateClock() { document.getElementById('clock').textContent = new Date().toLocaleTimeString('en-US', { hour12: false }); }

// ============================================
// DATA REFRESH
// ============================================

function startDataRefresh() {
    fetchOverviewData();
    setInterval(function() {
        invalidateCache();
        switch(currentPage) {
            case 'overview': fetchOverviewData(); break;
            case 'pipeline': fetchPipelineData(); break;
            case 'evolution': fetchEvolutionData(); break;
            case 'paper': fetchPaperData(); break;
            case 'regimes': fetchRegimesData(); break;
            case 'market': fetchMarketData(); break;
            case 'patterns': fetchPatternsData(); break;
            case 'agents': fetchAgentsData(); break;
            case 'trades': fetchTradesData(); break;
            case 'system': fetchSystemData(); break;
        }
    }, REFRESH_INTERVAL);
}

function updateLastRefresh() {
    document.getElementById('last-update').textContent = 'Last update: ' + new Date().toLocaleTimeString('en-US', { hour12: false });
}

// ============================================
// OVERVIEW PAGE
// ============================================

async function fetchOverviewData() {
    try {
        var results = await Promise.allSettled([
            fetch(API_URL + '/agents/stats/average'),
            fetch(API_URL + '/patterns/stats/average'),
            fetch(API_URL + '/system/health'),
            fetch(API_URL + '/system/orchestrator'),
            fetch(API_URL + '/trading/paper/status'),
        ]);

        if (results[0].status === 'fulfilled' && results[0].value.ok) {
            var s = await results[0].value.json();
            setText('ov-agents', s.count || '--');
            setText('ov-fitness', s.average_fitness ? parseFloat(s.average_fitness).toFixed(1) : '--');
        }
        if (results[1].status === 'fulfilled' && results[1].value.ok) {
            var ps = await results[1].value.json();
            setText('ov-patterns', ps.count || '--');
        }
        if (results[2].status === 'fulfilled' && results[2].value.ok) {
            var h = await results[2].value.json();
            var streamsOk = h.streams ? Object.values(h.streams).every(function(s) { return s.state === 'connected'; }) : false;
            var el = document.getElementById('ov-health');
            if (el) { el.textContent = streamsOk ? 'OK' : 'WARN'; el.style.color = streamsOk ? 'var(--neon-green)' : 'var(--neon-yellow)'; }
        }
        if (results[3].status === 'fulfilled' && results[3].value.ok) {
            var o = await results[3].value.json();
            setText('ov-cycles', o.cycles_completed || 0);
            updateOverviewPipeline(o);
        }
        if (results[4].status === 'fulfilled' && results[4].value.ok) {
            var pt = await results[4].value.json();
            var agents = Array.isArray(pt) ? pt : [];
            setText('ov-paper', agents.length);
            renderOverviewPaperTable(agents);
        }

        fetchOverviewEvolution();
        fetchOverviewRegimes();
        updateLastRefresh();
    } catch (e) { console.error('Overview fetch error:', e); }
}

function renderOverviewPaperTable(agents) {
    var container = document.getElementById('ov-paper-table');
    if (!container) return;
    if (agents.length === 0) { container.innerHTML = '<div class="table-loading">No active paper traders</div>'; return; }
    var html = '<table><thead><tr><th>AGENT</th><th>BALANCE</th><th>TRADES</th><th>P&L</th></tr></thead><tbody>';
    agents.slice(0, 8).forEach(function(a) {
        var pnl = a.total_pnl || 0;
        html += '<tr><td>' + esc(a.agent_name || a.agent_id.slice(0, 8)) + '</td>';
        html += '<td>$' + (a.balance || 0).toFixed(2) + '</td>';
        html += '<td>' + (a.trades_count || 0) + '</td>';
        html += '<td class="metric ' + (pnl >= 0 ? 'positive' : 'negative') + '">' + (pnl >= 0 ? '+' : '') + pnl.toFixed(2) + '</td></tr>';
    });
    html += '</tbody></table>';
    container.innerHTML = html;
}

async function fetchOverviewEvolution() {
    try {
        var r = await fetch(API_URL + '/evolution/monitor/cycles');
        if (!r.ok) return;
        var cycles = await r.json();
        var container = document.getElementById('ov-evolution');
        if (!container) return;
        if (!cycles || cycles.length === 0) { container.innerHTML = '<div class="table-loading">No cycles yet</div>'; return; }
        var last = cycles[0];
        var phases = last.phases || {};
        var html = '<div class="evo-mini-grid">';
        var items = [
            ['Tested', phases.backtest ? phases.backtest.agents_tested : '--'],
            ['Bred', phases.breed ? phases.breed.children_spawned : '--'],
            ['Cloned', phases.clone ? phases.clone.clones_created : '--'],
            ['Culled', phases.cull ? 'Yes' : '--'],
            ['Spawned', phases.spawn ? phases.spawn.agents_spawned : '--'],
            ['Duration', last.duration_seconds ? last.duration_seconds.toFixed(0) + 's' : '--'],
        ];
        items.forEach(function(item) {
            html += '<div class="detail-item"><div class="detail-label">' + item[0] + '</div><div class="detail-value">' + item[1] + '</div></div>';
        });
        html += '</div>';
        container.innerHTML = html;
    } catch (e) { /* ignore */ }
}

async function fetchOverviewRegimes() {
    try {
        var r = await fetch(API_URL + '/system/progress');
        if (!r.ok) return;
        var data = await r.json();
        var rf = data.regime_fitness || {};
        var container = document.getElementById('ov-regime-heatmap');
        if (!container) return;
        var regimes = ['crash','bear','sideways','recovery','bull','blowoff'];
        var html = '<div class="regime-mini-grid">';
        regimes.forEach(function(regime) {
            var info = rf[regime] || {};
            var avg = info.avg_fitness || 0;
            var count = info.count || 0;
            var color = avg > 50 ? 'var(--neon-green)' : avg > 20 ? 'var(--neon-yellow)' : 'var(--neon-red)';
            html += '<div class="regime-mini-cell" style="border-left:3px solid ' + color + '">';
            html += '<div class="regime-mini-label">' + regime.toUpperCase() + '</div>';
            html += '<div class="regime-mini-value" style="color:' + color + '">' + avg.toFixed(1) + '</div>';
            html += '<div class="regime-mini-count">' + count + ' agents</div>';
            html += '</div>';
        });
        html += '</div>';
        container.innerHTML = html;
    } catch (e) { /* ignore */ }
}

// ============================================
// PIPELINE PAGE
// ============================================

async function fetchPipelineData() {
    try {
        var r = await fetch(API_URL + '/system/orchestrator');
        if (r.ok) {
            var data = await r.json();
            updatePipelineFromSSE(data);
            addLogEntry('PIPELINE', 'Phase: ' + (data.phase || 'idle') + ', cycles: ' + (data.cycles_completed || 0));
        }
        updateThroughputChart();
        updateLastRefresh();
    } catch (e) { console.error('Pipeline fetch error:', e); }
}

function updateThroughputChart() {
    var canvas = document.getElementById('throughput-chart');
    if (!canvas) return;
    var ctx = canvas.getContext('2d');
    var w = canvas.width, h = canvas.height;
    throughputHistory.push(Math.random() * 80 + 20);
    if (throughputHistory.length > 60) throughputHistory.shift();
    ctx.fillStyle = '#1a1a25';
    ctx.fillRect(0, 0, w, h);
    ctx.strokeStyle = '#2a2a3a';
    ctx.lineWidth = 1;
    for (var i = 0; i <= 4; i++) { ctx.beginPath(); ctx.moveTo(0, h*i/4); ctx.lineTo(w, h*i/4); ctx.stroke(); }
    if (throughputHistory.length > 1) {
        ctx.strokeStyle = '#00ffff';
        ctx.lineWidth = 2;
        ctx.shadowColor = '#00ffff';
        ctx.shadowBlur = 8;
        ctx.beginPath();
        throughputHistory.forEach(function(v, idx) {
            var x = (w / (throughputHistory.length - 1)) * idx;
            var y = h - (v / 100) * h;
            idx === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
        });
        ctx.stroke();
        ctx.shadowBlur = 0;
    }
}

// ============================================
// EVOLUTION PAGE
// ============================================

async function fetchEvolutionData() {
    try {
        var results = await Promise.allSettled([
            fetch(API_URL + '/evolution/monitor/cycles'),
            fetch(API_URL + '/evolution/monitor/current'),
            fetch(API_URL + '/agents?limit=100'),
        ]);

        var cycles = [];
        if (results[0].status === 'fulfilled' && results[0].value.ok) {
            cycles = await results[0].value.json();
        }

        var info = document.getElementById('evo-cycle-info');
        if (results[1].status === 'fulfilled' && results[1].value.ok) {
            var current = await results[1].value.json();
            if (info && current) info.textContent = 'Cycle: ' + (current.cycle_id || 'active');
        } else {
            if (info) info.textContent = 'No active cycle';
        }

        if (cycles.length > 0) {
            var last = cycles[0];
            var phases = last.phases || {};
            setText('evo-tested', phases.backtest ? phases.backtest.agents_tested || '--' : '--');
            setText('evo-bred', phases.breed ? phases.breed.children_spawned || '--' : '--');
            setText('evo-cloned', phases.clone ? phases.clone.clones_created || '--' : '--');
            setText('evo-culled', phases.cull ? 'Yes' : 'No');
            setText('evo-spawned', phases.spawn ? phases.spawn.agents_spawned || '--' : '--');
            var pop = last.final_population || {};
            setText('evo-pop', pop.active_count || '--');
            renderEvolutionPhases(phases);
        }

        if (results[2].status === 'fulfilled' && results[2].value.ok) {
            var agents = await results[2].value.json();
            renderFitnessDistribution(agents);
        }

        renderEvolutionHistory(cycles);
        updateLastRefresh();
    } catch (e) { console.error('Evolution fetch error:', e); }
}

function renderEvolutionPhases(phases) {
    var container = document.getElementById('evo-phases');
    if (!container) return;
    var phaseList = [
        ['Phase 0', 'Load Cache', phases.pattern_discovery ? 'Done' : '--'],
        ['Phase 0.5', 'Pattern Batch', phases.pattern_discovery ? 'Done' : '--'],
        ['Phase 1', 'Agent Backtest', phases.backtest ? (phases.backtest.agents_tested || 0) + ' agents' : '--'],
        ['Phase 1b', 'OOS Validation', phases.oos_validation ? (phases.oos_validation.agents_scored || 0) + ' scored' : '--'],
        ['Phase 2', 'Rank Agents', phases.rank ? 'Top: ' + (phases.rank.top_fitness || 0).toFixed(1) : '--'],
        ['Phase 2.5', 'Level Increment', phases.level_increment ? (phases.level_increment.agents_leveled || 0) + ' leveled' : '--'],
        ['Phase 3', 'Breeding', phases.breed ? (phases.breed.children_spawned || 0) + ' children' : '--'],
        ['Phase 3b', 'Cloning', phases.clone ? (phases.clone.clones_created || 0) + ' clones' : '--'],
        ['Phase 3c', 'Level-up', phases.levelup ? (phases.levelup.leveled || 0) + ' leveled' : '--'],
        ['Phase 4', 'Cull', phases.cull ? 'Executed' : '--'],
        ['Phase 5', 'Spawn Fresh', phases.spawn ? (phases.spawn.agents_spawned || 0) + ' spawned' : '--'],
    ];
    var html = '<table><thead><tr><th>PHASE</th><th>NAME</th><th>RESULT</th></tr></thead><tbody>';
    phaseList.forEach(function(p) {
        html += '<tr><td class="metric">' + p[0] + '</td><td>' + p[1] + '</td><td class="metric cyan">' + p[2] + '</td></tr>';
    });
    html += '</tbody></table>';
    container.innerHTML = html;
}

function renderEvolutionHistory(cycles) {
    var container = document.getElementById('evo-history-table');
    if (!container) return;
    if (!cycles || cycles.length === 0) { container.innerHTML = '<div class="table-loading">No cycles yet</div>'; return; }
    var html = '<table><thead><tr><th>START</th><th>DURATION</th><th>TESTED</th><th>BRED</th><th>CULLED</th><th>SPAWNED</th><th>POP</th></tr></thead><tbody>';
    cycles.slice(0, 20).forEach(function(c) {
        var phases = c.phases || {};
        html += '<tr>';
        html += '<td style="font-size:0.8em;color:var(--text-secondary)">' + (c.cycle_start ? new Date(c.cycle_start).toLocaleString() : '--') + '</td>';
        html += '<td class="metric">' + (c.duration_seconds ? c.duration_seconds.toFixed(0) + 's' : '--') + '</td>';
        html += '<td class="metric cyan">' + (phases.backtest ? phases.backtest.agents_tested || 0 : '-') + '</td>';
        html += '<td class="metric positive">' + (phases.breed ? phases.breed.children_spawned || 0 : '-') + '</td>';
        html += '<td class="metric negative">' + (phases.cull ? 'Yes' : '-') + '</td>';
        html += '<td class="metric yellow">' + (phases.spawn ? phases.spawn.agents_spawned || 0 : '-') + '</td>';
        var pop = c.final_population || {};
        html += '<td class="metric">' + (pop.active_count || '-') + '</td>';
        html += '</tr>';
    });
    html += '</tbody></table>';
    container.innerHTML = html;
}

function renderFitnessDistribution(agents) {
    var canvas = document.getElementById('evo-fitness-chart');
    if (!canvas) return;
    var ctx = canvas.getContext('2d');
    var w = canvas.width, h = canvas.height;
    var values = agents.map(function(a) { return parseFloat(a.fitness_score) || 0; }).filter(function(v) { return v > 0; });
    var buckets = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100];
    var counts = new Array(buckets.length - 1).fill(0);
    values.forEach(function(v) {
        for (var i = counts.length - 1; i >= 0; i--) {
            if (v >= buckets[i]) { counts[i]++; break; }
        }
    });
    ctx.fillStyle = '#1a1a25';
    ctx.fillRect(0, 0, w, h);
    var maxCount = Math.max.apply(null, counts.concat([1]));
    var barW = (w - 20) / counts.length - 4;
    counts.forEach(function(count, i) {
        var barH = (count / maxCount) * (h - 40);
        var x = i * (barW + 4) + 10;
        var y = h - barH - 25;
        ctx.fillStyle = '#00ff88';
        ctx.shadowColor = '#00ff88';
        ctx.shadowBlur = 6;
        ctx.fillRect(x, y, barW, barH);
        ctx.shadowBlur = 0;
        ctx.fillStyle = '#808090';
        ctx.font = '10px monospace';
        ctx.fillText(buckets[i] + '-' + buckets[i+1], x, h - 5);
    });
}

// ============================================
// PAPER TRADING PAGE
// ============================================

async function fetchPaperData() {
    try {
        var results = await Promise.allSettled([
            fetch(API_URL + '/trading/paper/status'),
            fetch(API_URL + '/trading/positions'),
            fetch(API_URL + '/trading/trades/recent?source=paper&limit=50'),
        ]);

        var activeAgents = [];
        var positions = [];
        var recentTrades = [];

        if (results[0].status === 'fulfilled' && results[0].value.ok) {
            activeAgents = await results[0].value.json();
            activeAgents = Array.isArray(activeAgents) ? activeAgents : [];
        }
        if (results[1].status === 'fulfilled' && results[1].value.ok) {
            positions = await results[1].value.json();
            positions = Array.isArray(positions) ? positions : [];
        }
        if (results[2].status === 'fulfilled' && results[2].value.ok) {
            recentTrades = await results[2].value.json();
            recentTrades = Array.isArray(recentTrades) ? recentTrades : [];
        }

        var totalPnl = activeAgents.reduce(function(s, a) { return s + (a.total_pnl || 0); }, 0);
        var totalTrades = activeAgents.reduce(function(s, a) { return s + (a.trades_count || 0); }, 0);
        var openPos = positions.length;

        setText('pt-active', activeAgents.length);
        setText('pt-positions', openPos);
        var pnlEl = document.getElementById('pt-pnl');
        if (pnlEl) { pnlEl.textContent = (totalPnl >= 0 ? '+$' : '-$') + Math.abs(totalPnl).toFixed(2); pnlEl.style.color = totalPnl >= 0 ? 'var(--neon-green)' : 'var(--neon-red)'; }
        setText('pt-trades', totalTrades);

        if (recentTrades.length > 0) {
            var wins = recentTrades.filter(function(t) { return t.is_winner || (t.pnl_usd || 0) > 0; }).length;
            setText('pt-winrate', (wins / recentTrades.length * 100).toFixed(1) + '%');
        }

        renderPaperAgentsTable(activeAgents);
        renderPaperPositionsTable(positions);
        renderPaperTradesTable(recentTrades);
        updateLastRefresh();
    } catch (e) { console.error('Paper trading fetch error:', e); }
}

function renderPaperAgentsTable(agents) {
    var container = document.getElementById('pt-agents-table');
    if (!container) return;
    if (agents.length === 0) { container.innerHTML = '<div class="table-loading">No active paper traders</div>'; return; }
    var html = '<table><thead><tr><th>AGENT</th><th>BALANCE</th><th>TRADES</th><th>P&L ($)</th><th>POSITIONS</th></tr></thead><tbody>';
    agents.forEach(function(a) {
        var pnl = a.total_pnl || 0;
        html += '<tr>';
        html += '<td style="font-family:var(--font-mono);font-size:0.85em">' + esc(a.agent_name || a.agent_id.slice(0, 12)) + '</td>';
        html += '<td class="metric">$' + (a.balance || 0).toFixed(2) + '</td>';
        html += '<td class="metric">' + (a.trades_count || 0) + '</td>';
        html += '<td class="metric ' + (pnl >= 0 ? 'positive' : 'negative') + '">' + (pnl >= 0 ? '+' : '') + pnl.toFixed(2) + '</td>';
        html += '<td class="metric">' + (a.positions || 0) + '</td>';
        html += '</tr>';
    });
    html += '</tbody></table>';
    container.innerHTML = html;
}

function renderPaperPositionsTable(positions) {
    var container = document.getElementById('pt-positions-table');
    if (!container) return;
    if (positions.length === 0) { container.innerHTML = '<div class="table-loading">No open positions</div>'; return; }
    var html = '<table><thead><tr><th>AGENT</th><th>SYMBOL</th><th>SIDE</th><th>ENTRY</th><th>SIZE ($)</th><th>TIME</th></tr></thead><tbody>';
    positions.forEach(function(p) {
        html += '<tr>';
        html += '<td style="font-family:var(--font-mono);font-size:0.8em">' + (p.agent_id || '').slice(-8) + '</td>';
        html += '<td>' + (p.symbol || '--') + '</td>';
        var side = (p.side || '').toUpperCase();
        html += '<td style="color:' + (side === 'LONG' ? 'var(--neon-green)' : 'var(--neon-red)') + '">' + side + '</td>';
        html += '<td class="metric">' + (p.entry_price ? p.entry_price.toFixed(2) : '--') + '</td>';
        html += '<td class="metric">$' + (p.size_usd || 0).toFixed(2) + '</td>';
        html += '<td style="font-size:0.8em;color:var(--text-secondary)">' + (p.entry_time ? new Date(p.entry_time).toLocaleString() : '--') + '</td>';
        html += '</tr>';
    });
    html += '</tbody></table>';
    container.innerHTML = html;
}

function renderPaperTradesTable(trades) {
    var container = document.getElementById('pt-trades-table');
    if (!container) return;
    if (trades.length === 0) { container.innerHTML = '<div class="table-loading">No recent trades</div>'; return; }
    var html = '<table><thead><tr><th>TIME</th><th>AGENT</th><th>SYMBOL</th><th>SIDE</th><th>ENTRY</th><th>EXIT</th><th>P&L</th></tr></thead><tbody>';
    trades.slice(0, 30).forEach(function(t) {
        var pnl = t.pnl_usd || 0;
        html += '<tr>';
        html += '<td style="font-size:0.8em;color:var(--text-secondary)">' + (t.exit_timestamp ? new Date(t.exit_timestamp).toLocaleString() : '--') + '</td>';
        html += '<td style="font-family:var(--font-mono);font-size:0.8em">' + (t.agent_id || '').slice(-8) + '</td>';
        html += '<td>' + (t.symbol || '--') + '</td>';
        var side = (t.side || '').toUpperCase();
        html += '<td style="color:' + (side === 'LONG' ? 'var(--neon-green)' : 'var(--neon-red)') + '">' + side + '</td>';
        html += '<td class="metric">' + (t.entry_price ? t.entry_price.toFixed(2) : '--') + '</td>';
        html += '<td class="metric">' + (t.exit_price ? t.exit_price.toFixed(2) : '--') + '</td>';
        html += '<td class="metric ' + (pnl >= 0 ? 'positive' : 'negative') + '">' + (pnl >= 0 ? '+' : '') + pnl.toFixed(2) + '</td>';
        html += '</tr>';
    });
    html += '</tbody></table>';
    container.innerHTML = html;
}

// ============================================
// REGIMES PAGE
// ============================================

async function fetchRegimesData() {
    try {
        var results = await Promise.allSettled([
            fetch(API_URL + '/system/progress'),
            fetch(API_URL + '/agents?limit=50'),
        ]);

        var regimeFitness = {};
        if (results[0].status === 'fulfilled' && results[0].value.ok) {
            var progress = await results[0].value.json();
            regimeFitness = progress.regime_fitness || {};
        }

        var agents = [];
        if (results[1].status === 'fulfilled' && results[1].value.ok) {
            agents = await results[1].value.json();
        }

        var regimes = ['crash','bear','sideways','recovery','bull','blowoff'];
        regimes.forEach(function(regime) {
            var info = regimeFitness[regime] || {};
            var avg = info.avg_fitness || 0;
            var max = info.max_fitness || 0;
            setText('reg-' + regime, avg > 0 ? avg.toFixed(1) : '--');
            var bar = document.getElementById('reg-' + regime + '-bar');
            if (bar) bar.style.width = Math.min(max, 100) + '%';
        });

        renderRegimeHeatmap(agents, regimes);
        renderRegimeSpecialists(regimes);
        renderRegimeDistChart(regimeFitness);
        updateLastRefresh();
    } catch (e) { console.error('Regimes fetch error:', e); }
}

function renderRegimeHeatmap(agents, regimes) {
    var container = document.getElementById('regime-full-heatmap');
    if (!container) return;

    var withRegime = agents.filter(function(a) { return a.fitness_by_regime && Object.keys(a.fitness_by_regime).length > 0; })
        .sort(function(a, b) { return (parseFloat(b.fitness_score) || 0) - (parseFloat(a.fitness_score) || 0); })
        .slice(0, 20);

    if (withRegime.length === 0) { container.innerHTML = '<div class="table-loading">No regime data yet (run backtests first)</div>'; return; }

    var html = '<table class="heatmap-table"><thead><tr><th>AGENT</th>';
    regimes.forEach(function(r) { html += '<th>' + r.toUpperCase().slice(0, 4) + '</th>'; });
    html += '</tr></thead><tbody>';

    withRegime.forEach(function(agent) {
        var fbr = agent.fitness_by_regime || {};
        html += '<tr><td style="font-family:var(--font-mono);font-size:0.75em">' + esc(agent.name || agent.agent_id.slice(0, 10)) + '</td>';
        regimes.forEach(function(regime) {
            var rd = fbr[regime];
            var fitness = rd ? (rd.fitness || rd) : null;
            if (typeof fitness === 'object') fitness = fitness.fitness || 0;
            var numFitness = parseFloat(fitness) || 0;
            var bg = numFitness > 60 ? 'rgba(0,255,136,0.3)' : numFitness > 30 ? 'rgba(255,204,0,0.2)' : numFitness > 0 ? 'rgba(255,51,102,0.15)' : 'var(--bg-hover)';
            html += '<td style="background:' + bg + ';text-align:center;font-family:var(--font-mono);font-size:0.85em">';
            html += numFitness > 0 ? numFitness.toFixed(1) : '-';
            html += '</td>';
        });
        html += '</tr>';
    });
    html += '</tbody></table>';
    container.innerHTML = html;
}

async function renderRegimeSpecialists(regimes) {
    var container = document.getElementById('regime-specialists');
    if (!container) return;

    var html = '';
    for (var i = 0; i < regimes.length; i++) {
        var regime = regimes[i];
        try {
            var r = await fetch(API_URL + '/agents/top-by-regime/' + regime);
            if (!r.ok) continue;
            var data = await r.json();
            var top = (data.agents || []).slice(0, 3);
            var color = regime === 'crash' || regime === 'bear' ? 'var(--neon-red)' : regime === 'bull' || regime === 'recovery' ? 'var(--neon-green)' : regime === 'blowoff' ? 'var(--neon-orange)' : 'var(--neon-cyan)';
            html += '<div class="regime-spec-group">';
            html += '<div class="regime-spec-header" style="color:' + color + '">' + regime.toUpperCase() + '</div>';
            if (top.length === 0) {
                html += '<div class="regime-spec-item">No specialists yet</div>';
            } else {
                top.forEach(function(a) {
                    html += '<div class="regime-spec-item">';
                    html += '<span class="regime-spec-name">' + esc(a.name || a.agent_id.slice(0, 8)) + '</span>';
                    html += '<span class="regime-spec-fitness">' + (a.regime_fitness || 0).toFixed(1) + '</span>';
                    html += '</div>';
                });
            }
            html += '</div>';
        } catch (e) { /* skip */ }
    }
    container.innerHTML = html || '<div class="table-loading">Loading...</div>';
}

function renderRegimeDistChart(regimeFitness) {
    var canvas = document.getElementById('regime-dist-chart');
    if (!canvas) return;
    var ctx = canvas.getContext('2d');
    var w = canvas.width, h = canvas.height;
    ctx.fillStyle = '#1a1a25';
    ctx.fillRect(0, 0, w, h);

    var regimes = ['crash','bear','sideways','recovery','bull','blowoff'];
    var counts = regimes.map(function(r) { return (regimeFitness[r] || {}).count || 0; });
    var maxCount = Math.max.apply(null, counts.concat([1]));
    var barW = (w - 60) / regimes.length - 10;
    var colors = ['#ff3366','#ff6600','#00ffff','#00ff88','#00ff88','#ffcc00'];

    counts.forEach(function(count, i) {
        var barH = (count / maxCount) * (h - 40);
        var x = i * (barW + 10) + 30;
        var y = h - barH - 25;
        ctx.fillStyle = colors[i];
        ctx.shadowColor = colors[i];
        ctx.shadowBlur = 8;
        ctx.fillRect(x, y, barW, barH);
        ctx.shadowBlur = 0;
        ctx.fillStyle = '#808090';
        ctx.font = '10px monospace';
        ctx.textAlign = 'center';
        ctx.fillText(regimes[i].slice(0, 4).toUpperCase(), x + barW/2, h - 5);
        ctx.fillStyle = '#e0e0e0';
        ctx.fillText(count, x + barW/2, y - 5);
    });
}

// ============================================
// MARKET PAGE
// ============================================

async function fetchMarketData() {
    try {
        var assets = ['BTC', 'ETH', 'SOL'];
        var results = await Promise.allSettled(
            assets.map(function(a) { return fetch(API_URL + '/market_data/candles?symbol=' + encodeURIComponent(a) + '&timeframe=1h&limit=2'); })
        );
        var tickers = [];
        for (var i = 0; i < results.length; i++) {
            if (results[i].status === 'fulfilled' && results[i].value.ok) {
                var candles = await results[i].value.json();
                if (candles && candles.length >= 2) {
                    tickers.push({ symbol: assets[i], price: candles[0].close, change: ((candles[0].close - candles[1].close) / candles[1].close) * 100 });
                }
            }
        }
        if (tickers.length > 0) updatePriceDisplays(tickers);
    } catch (e) { console.error('Market fetch error:', e); }

    try {
        var r = await fetch(API_URL + '/sentiment/summary');
        if (r.ok) {
            var s = await r.json();
            if (s.fear_greed) updateFearGreed(s.fear_greed.value);
            if (s.btc_dominance) updateBtcDominance(s.btc_dominance);
        }
    } catch (e) { updateFearGreed(50); }

    fetchFundingRates();
    updateLastRefresh();
}

function updatePriceDisplays(tickers) {
    var map = { 'BTC': { price: 'btc-price', change: 'btc-change' }, 'ETH': { price: 'eth-price', change: 'eth-change' }, 'SOL': { price: 'sol-price', change: 'sol-change' } };
    tickers.forEach(function(t) {
        var m = map[t.symbol];
        if (!m) return;
        var pe = document.getElementById(m.price);
        var ce = document.getElementById(m.change);
        if (pe && t.price) pe.textContent = '$' + t.price.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 });
        if (ce) { ce.textContent = (t.change >= 0 ? '+' : '') + t.change.toFixed(2) + '%'; ce.className = 'price-change ' + (t.change >= 0 ? 'positive' : 'negative'); }
    });
}

function updateFearGreed(value) {
    var needle = document.getElementById('fear-greed-needle');
    var valueEl = document.getElementById('fear-greed-value');
    var labelEl = document.getElementById('fear-greed-label');
    if (needle) needle.style.transform = 'translateX(-50%) rotate(' + ((value / 100) * 180 - 90) + 'deg)';
    if (valueEl) valueEl.textContent = value;
    if (labelEl) labelEl.textContent = value < 25 ? 'EXTREME FEAR' : value < 45 ? 'FEAR' : value < 55 ? 'NEUTRAL' : value < 75 ? 'GREED' : 'EXTREME GREED';
}

function updateBtcDominance(data) {
    var de = document.getElementById('btc-dominance-value');
    var ce = document.getElementById('market-cap-value');
    if (de && data.dominance) de.textContent = data.dominance.toFixed(1) + '%';
    if (ce && data.total_market_cap) {
        var cap = data.total_market_cap;
        ce.textContent = cap >= 1e12 ? '$' + (cap / 1e12).toFixed(2) + 'T' : cap >= 1e9 ? '$' + (cap / 1e9).toFixed(0) + 'B' : '$' + cap.toLocaleString();
    }
}

async function fetchFundingRates() {
    try {
        var r = await fetch(API_URL + '/sentiment/funding-rates?limit=100');
        if (!r.ok) return;
        var rates = await r.json();
        var latest = {};
        rates.forEach(function(r) { var s = r.symbol.replace('-USD', '').replace('USDT', ''); if (!latest[s]) latest[s] = r; });
        ['BTC', 'ETH', 'SOL'].forEach(function(s) {
            var el = document.getElementById('funding-' + s.toLowerCase());
            if (el && latest[s]) {
                var rate = latest[s].funding_rate * 100;
                el.textContent = (rate >= 0 ? '+' : '') + (rate * 100).toFixed(2) + ' bps';
                el.className = 'funding-value ' + (rate >= 0 ? 'positive' : 'negative');
            }
        });
    } catch (e) {}
}

// ============================================
// PATTERNS PAGE
// ============================================

async function fetchPatternsData() {
    try {
        var p = pagination.patterns;
        var f = currentFilters.patterns;
        var params = new URLSearchParams({
            sort_by: currentSort.patterns,
            order: currentSort.patterns_dir,
            limit: String(p.perPage),
            offset: String(p.page * p.perPage)
        });
        if (f.origin) params.set('origin', f.origin);
        if (f.timeframe) params.set('timeframe', f.timeframe);
        if (f.min_trades) params.set('min_trades', String(f.min_trades));

        var lbUrl = API_URL + '/patterns/leaderboard?' + params.toString();
        var results = await Promise.allSettled([
            fetch(lbUrl),
            fetch(API_URL + '/patterns/stats/average')
        ]);
        if (results[0].status === 'fulfilled' && results[0].value.ok) {
            var lb = await results[0].value.json();
            patternsData = lb.patterns || [];
            pagination.patterns.total = lb.total_count || patternsData.length;
            renderPatternsTable();
            renderPatternsPagination();
        }
        if (results[1].status === 'fulfilled' && results[1].value.ok) {
            var s = await results[1].value.json();
            var avgs = s.averages || {};
            setText('stat-pattern-total', s.count || patternsData.length);
            setText('stat-pattern-fitness', avgs.fitness_score ? avgs.fitness_score.toFixed(1) : '--');
            setText('stat-pattern-sharpe', avgs.sortino_ratio ? avgs.sortino_ratio.toFixed(2) : '--');
            setText('stat-pattern-roi', avgs.total_roi_pct ? avgs.total_roi_pct.toFixed(1) + '%' : '--');
        }
        updateLastRefresh();
    } catch (e) { console.error('Patterns fetch error:', e); }
}

function renderPatternsTable() {
    var container = document.getElementById('patterns-table');
    if (!container || patternsData.length === 0) { if (container) container.innerHTML = '<div class="table-loading">No patterns</div>'; return; }
    var cols = [
        {key:'rank',label:'RANK'},
        {key:'name',label:'PATTERN'},
        {key:'fitness_score',label:'FITNESS'},
        {key:'total_roi_pct',label:'ROI%'},
        {key:'sortino_ratio',label:'SORTINO'},
        {key:'win_rate',label:'WIN%'},
        {key:'max_drawdown_pct',label:'MAX DD'}
    ];
    var html = '<table><thead><tr>';
    cols.forEach(function(c) {
        var isSort = c.key === currentSort.patterns;
        var arrow = isSort ? (currentSort.patterns_dir === 'desc' ? ' &#9660;' : ' &#9650;') : '';
        var cl = isSort ? ' sort-active' : '';
        if (c.key === 'rank' || c.key === 'name') {
            html += '<th>' + c.label + '</th>';
        } else {
            html += '<th class="sortable' + cl + '" data-sort="' + c.key + '">' + c.label + arrow + '</th>';
        }
    });
    html += '</tr></thead><tbody>';
    patternsData.forEach(function(p, i) {
        var f = parseFloat(p.fitness_score) || 0;
        var roi = parseFloat(p.total_roi_pct) || 0;
        var so = parseFloat(p.sortino_ratio) || 0;
        var wr = (parseFloat(p.win_rate) || 0) * 100;
        var dd = parseFloat(p.max_drawdown_pct) || 0;
        html += '<tr onclick="toggleDetails(\'pdetails-' + i + '\')">';
        html += '<td class="rank' + (i < 3 ? ' rank-' + (i+1) : '') + '">' + (i+1) + '</td>';
        html += '<td style="font-family:var(--font-mono);font-size:0.8em">' + (p.pattern_id || '').slice(0, 16) + '</td>';
        html += '<td class="metric positive">' + f.toFixed(1) + '</td>';
        html += '<td class="metric ' + (roi >= 10 ? 'positive' : roi < 0 ? 'negative' : 'neutral') + '">' + roi.toFixed(1) + '%</td>';
        html += '<td class="metric">' + so.toFixed(2) + '</td>';
        html += '<td class="metric ' + (wr >= 55 ? 'positive' : wr < 45 ? 'negative' : 'neutral') + '">' + wr.toFixed(1) + '%</td>';
        html += '<td class="metric ' + (dd < 15 ? 'positive' : 'negative') + '">' + dd.toFixed(1) + '%</td>';
        html += '</tr>';
        html += '<tr class="details-row" id="pdetails-' + i + '"><td colspan="7"><div class="details-grid">';
        var details = [['Trades', p.total_trades || 0],['Origin', p.origin || '--'],['Status', p.status || '--'],['Profit Factor', (p.profit_factor || 0).toFixed(2)],['Timeframe', p.timeframe || '--']];
        details.forEach(function(d) { html += '<div class="detail-item"><div class="detail-label">' + d[0] + '</div><div class="detail-value">' + d[1] + '</div></div>'; });
        html += '</div></td></tr>';
    });
    html += '</tbody></table>';
    container.innerHTML = html;

    // Bind column header clicks
    container.querySelectorAll('th.sortable').forEach(function(th) {
        th.addEventListener('click', function() {
            var key = th.dataset.sort;
            if (currentSort.patterns === key) {
                currentSort.patterns_dir = currentSort.patterns_dir === 'desc' ? 'asc' : 'desc';
            } else {
                currentSort.patterns = key;
                currentSort.patterns_dir = 'desc';
            }
            pagination.patterns.page = 0;
            invalidateCache('/patterns');
            fetchPatternsData();
        });
    });
}

// ============================================
// AGENTS PAGE
// ============================================

async function fetchAgentsData() {
    try {
        var f = currentFilters.agents;
        var p = pagination.agents;
        var params = new URLSearchParams({
            limit: String(p.perPage),
            skip: String(p.page * p.perPage),
            sort_by: currentSort.agents,
            sort_dir: currentSort.agents_dir
        });
        if (f.live_status) params.set('live_status', f.live_status);
        if (f.min_generation) params.set('min_generation', String(f.min_generation));
        if (f.min_level) params.set('min_level', String(f.min_level));
        if (f.min_fitness) params.set('min_fitness', String(f.min_fitness));
        if (f.min_backtests) params.set('min_backtests', String(f.min_backtests));

        var results = await Promise.all([
            fetchWithCache(API_URL + '/agents?' + params.toString(), 5000),
            fetch(API_URL + '/agents/count?' + (f.live_status ? 'live_status=' + f.live_status : ''))
        ]);
        agentsData = results[0] || [];
        if (results[1].ok) {
            var cd = await results[1].json();
            pagination.agents.total = cd.count || 0;
        }
        renderAgentsTable();
        renderAgentsPagination();
        renderDistributions();

        if (results[1] && results[1].ok) {
            var s = await (await fetch(API_URL + '/agents/stats/average')).json();
            setText('stat-agent-active', s.count || agentsData.length);
            setText('stat-agent-fitness', s.average_fitness ? parseFloat(s.average_fitness).toFixed(1) : '--');
            var tGen = 0, tSort = 0, gC = 0, sC = 0;
            agentsData.forEach(function(a) {
                var g = parseInt(a.generation), so = parseFloat(a.sortino_ratio);
                if (g) { tGen += g; gC++; }
                if (so) { tSort += so; sC++; }
            });
            setText('stat-agent-gen-avg', gC > 0 ? (tGen/gC).toFixed(1) : '--');
            setText('stat-agent-sortino', sC > 0 ? (tSort/sC).toFixed(2) : '--');
        }
        updateLastRefresh();
    } catch (e) { console.error('Agents fetch error:', e); }
}

function renderAgentsTable() {
    var container = document.getElementById('agents-table');
    if (!container || agentsData.length === 0) { if (container) container.innerHTML = '<div class="table-loading">No agents</div>'; return; }
    var sorted = agentsData;
    var cols = [
        {key:'rank',label:'RANK'},
        {key:'name',label:'AGENT'},
        {key:'live_status',label:'STATUS'},
        {key:'generation',label:'GEN'},
        {key:'level',label:'LVL'},
        {key:'fitness_score',label:'FITNESS'},
        {key:'sortino_ratio',label:'SORTINO'},
        {key:'annualized_roi_pct',label:'ROI%'},
        {key:'backtest_count',label:'TESTS'}
    ];
    var html = '<table><thead><tr>';
    cols.forEach(function(c) {
        var isSort = c.key === currentSort.agents;
        var arrow = isSort ? (currentSort.agents_dir === 'desc' ? ' &#9660;' : ' &#9650;') : '';
        var cl = isSort ? ' sort-active' : '';
        html += '<th class="sortable' + cl + '" data-sort="' + c.key + '">' + c.label + arrow + '</th>';
    });
    html += '</tr></thead><tbody>';
    sorted.forEach(function(agent, i) {
        var f = parseFloat(agent.fitness_score) || 0;
        var so = parseFloat(agent.sortino_ratio) || 0;
        var roi = parseFloat(agent.annualized_roi_pct) || 0;
        var bt = agent.backtest_count || 0;
        var ls = agent.live_status || 'backtest';
        var lsColor = ls === 'paper_trading' ? 'var(--neon-green)' : ls === 'in_crucible' ? 'var(--neon-yellow)' : 'var(--text-dim)';
        var traits = agent.traits || {};
        html += '<tr onclick="toggleDetails(\'adetails-' + i + '\')">';
        html += '<td class="rank' + (i < 3 ? ' rank-' + (i+1) : '') + '">' + (i+1) + '</td>';
        html += '<td style="font-family:var(--font-mono);font-size:0.85em">' + esc(agent.name || ('Agent #' + agent.agent_id.slice(-6))) + '</td>';
        html += '<td style="color:' + lsColor + ';font-size:0.85em">' + ls.replace('_',' ').toUpperCase() + '</td>';
        html += '<td>G' + (agent.generation || 1) + '</td>';
        html += '<td>L' + (agent.level || 1) + '</td>';
        html += '<td class="metric positive">' + f.toFixed(1) + '</td>';
        html += '<td class="metric ' + (so >= 1.5 ? 'positive' : so < 0.5 ? 'negative' : 'neutral') + '">' + so.toFixed(2) + '</td>';
        html += '<td class="metric ' + (roi >= 15 ? 'positive' : roi < 0 ? 'negative' : 'neutral') + '">' + roi.toFixed(1) + '%</td>';
        html += '<td class="metric">' + bt + '</td>';
        html += '</tr>';
        html += '<tr class="details-row" id="adetails-' + i + '"><td colspan="9"><div class="details-grid">';
        var details = [
            ['Win Rate', ((parseFloat(agent.win_rate) || 0) * 100).toFixed(1) + '%'],
            ['Max DD', (parseFloat(agent.max_drawdown_pct) || 0).toFixed(1) + '%'],
            ['Risk Tol.', ((parseFloat(traits.risk_tolerance) || 0) * 100).toFixed(0) + '%'],
            ['Entry Agg.', ((parseFloat(traits.entry_aggression) || 0) * 100).toFixed(0) + '%'],
            ['Exit Agg.', ((parseFloat(traits.exit_aggression) || 0) * 100).toFixed(0) + '%'],
            ['Sentiment', ((parseFloat(traits.sentiment_weight) || 0) * 100).toFixed(0) + '%'],
        ];
        details.forEach(function(d) { html += '<div class="detail-item"><div class="detail-label">' + d[0] + '</div><div class="detail-value">' + d[1] + '</div></div>'; });
        html += '</div></td></tr>';
    });
    html += '</tbody></table>';
    container.innerHTML = html;

    // Bind column header clicks
    container.querySelectorAll('th.sortable').forEach(function(th) {
        th.addEventListener('click', function() {
            var key = th.dataset.sort;
            if (currentSort.agents === key) {
                currentSort.agents_dir = currentSort.agents_dir === 'desc' ? 'asc' : 'desc';
            } else {
                currentSort.agents = key;
                currentSort.agents_dir = 'desc';
            }
            invalidateCache('/agents');
            fetchAgentsData();
        });
    });
}

function renderDistributions() {
    renderDistribution('elo-distribution', agentsData.map(function(a) { return a.generation || 1; }), [1, 2, 3, 4, 5, 7, 10], '#ff00ff');
    renderDistribution('fitness-distribution', agentsData.map(function(a) { return parseFloat(a.fitness_score) || 0; }), [0, 20, 40, 60, 80], '#00ff88');
}

function renderAgentsPagination() {
    var p = pagination.agents;
    var totalPages = Math.ceil(p.total / p.perPage) || 1;
    var currentPage = p.page + 1;
    var container = document.getElementById('agents-pagination');
    if (!container) return;
    var html = '<div class="pagination-bar">';
    html += '<button class="action-btn" id="agents-prev"' + (currentPage <= 1 ? ' disabled' : '') + '>PREV</button>';
    html += '<span class="pagination-info">Page ' + currentPage + ' of ' + totalPages + ' (' + p.total + ' agents)</span>';
    html += '<button class="action-btn" id="agents-next"' + (currentPage >= totalPages ? ' disabled' : '') + '>NEXT</button>';
    html += '</div>';
    container.innerHTML = html;
    var prevBtn = document.getElementById('agents-prev');
    var nextBtn = document.getElementById('agents-next');
    if (prevBtn) prevBtn.addEventListener('click', function() { if (p.page > 0) { p.page--; invalidateCache('/agents'); fetchAgentsData(); } });
    if (nextBtn) nextBtn.addEventListener('click', function() { if (p.page < totalPages - 1) { p.page++; invalidateCache('/agents'); fetchAgentsData(); } });
}

function renderPatternsPagination() {
    var p = pagination.patterns;
    var totalPages = Math.ceil(p.total / p.perPage) || 1;
    var currentPage = p.page + 1;
    var container = document.getElementById('patterns-pagination');
    if (!container) return;
    var html = '<div class="pagination-bar">';
    html += '<button class="action-btn" id="patterns-prev"' + (currentPage <= 1 ? ' disabled' : '') + '>PREV</button>';
    html += '<span class="pagination-info">Page ' + currentPage + ' of ' + totalPages + ' (' + p.total + ' patterns)</span>';
    html += '<button class="action-btn" id="patterns-next"' + (currentPage >= totalPages ? ' disabled' : '') + '>NEXT</button>';
    html += '</div>';
    container.innerHTML = html;
    var prevBtn = document.getElementById('patterns-prev');
    var nextBtn = document.getElementById('patterns-next');
    if (prevBtn) prevBtn.addEventListener('click', function() { if (p.page > 0) { p.page--; invalidateCache('/patterns'); fetchPatternsData(); } });
    if (nextBtn) nextBtn.addEventListener('click', function() { if (p.page < totalPages - 1) { p.page++; invalidateCache('/patterns'); fetchPatternsData(); } });
}

function renderDistribution(canvasId, values, buckets, color) {
    var canvas = document.getElementById(canvasId);
    if (!canvas) return;
    var ctx = canvas.getContext('2d');
    var w = canvas.width, h = canvas.height;
    var counts = new Array(buckets.length).fill(0);
    values.forEach(function(v) { for (var i = counts.length - 1; i >= 0; i--) { if (v >= buckets[i]) { counts[i]++; break; } } });
    var maxC = Math.max.apply(null, counts.concat([1]));
    var bW = w / buckets.length - 10;
    ctx.fillStyle = '#1a1a25';
    ctx.fillRect(0, 0, w, h);
    counts.forEach(function(c, i) {
        var bH = (c / maxC) * (h - 20);
        ctx.fillStyle = color;
        ctx.shadowColor = color;
        ctx.shadowBlur = 10;
        ctx.fillRect(i * (bW + 10) + 5, h - bH - 10, bW, bH);
        ctx.shadowBlur = 0;
    });
}

// ============================================
// TRADES PAGE
// ============================================

async function fetchTradesData() {
    try {
        var limit = document.getElementById('filter-limit');
        var agent = document.getElementById('filter-agent');
        var asset = document.getElementById('filter-asset');
        var url = API_URL + '/trades?limit=' + (limit ? limit.value : 100);
        if (agent && agent.value) url += '&agent_id=' + agent.value;
        if (asset && asset.value) url += '&symbol=' + asset.value;
        var r = await fetch(url);
        if (r.ok) { tradesData = await r.json(); renderTradesTable(); updateTradeStats(); }
        updateLastRefresh();
    } catch (e) { console.error('Trades fetch error:', e); }
}

function renderTradesTable() {
    var container = document.getElementById('trades-table');
    if (!container || tradesData.length === 0) { if (container) container.innerHTML = '<div class="table-loading">No trades</div>'; return; }
    var html = '<table><thead><tr><th>TIME</th><th>AGENT</th><th>ASSET</th><th>SIDE</th><th>ENTRY</th><th>EXIT</th><th>P&L</th><th>ROI%</th></tr></thead><tbody>';
    tradesData.forEach(function(t) {
        var pnl = t.pnl_usd || 0;
        var roi = t.net_pnl_pct || t.gross_pnl_pct || 0;
        html += '<tr>';
        html += '<td style="font-size:0.8em;color:var(--text-secondary)">' + (t.exit_timestamp ? new Date(t.exit_timestamp).toLocaleString() : '--') + '</td>';
        html += '<td style="font-family:var(--font-mono);font-size:0.8em">' + (t.agent_id || '').slice(-6) + '</td>';
        html += '<td>' + (t.symbol || '--') + '</td>';
        var side = (t.side || '').toUpperCase();
        html += '<td style="color:' + (side === 'LONG' ? 'var(--neon-green)' : 'var(--neon-red)') + '">' + side + '</td>';
        html += '<td class="metric">' + (t.entry_price ? t.entry_price.toFixed(2) : '--') + '</td>';
        html += '<td class="metric">' + (t.exit_price ? t.exit_price.toFixed(2) : '--') + '</td>';
        html += '<td class="metric ' + (pnl >= 0 ? 'positive' : 'negative') + '">' + (pnl >= 0 ? '+' : '') + pnl.toFixed(2) + '</td>';
        html += '<td class="metric ' + (roi >= 0 ? 'positive' : 'negative') + '">' + (roi >= 0 ? '+' : '') + roi.toFixed(2) + '%</td>';
        html += '</tr>';
    });
    html += '</tbody></table>';
    container.innerHTML = html;
}

function updateTradeStats() {
    var tp = tradesData.reduce(function(s, t) { return s + (t.pnl_usd || 0); }, 0);
    var wins = tradesData.filter(function(t) { return t.is_winner || (t.pnl_usd || 0) > 0; }).length;
    var wr = tradesData.length > 0 ? (wins / tradesData.length) * 100 : 0;
    var avg = tradesData.length > 0 ? tp / tradesData.length : 0;
    setText('stat-trade-total', tradesData.length);
    var pe = document.getElementById('stat-trade-pnl');
    if (pe) pe.textContent = (tp >= 0 ? '+' : '') + tp.toFixed(2);
    setText('stat-trade-winrate', wr.toFixed(1) + '%');
    setText('stat-trade-avg', (avg >= 0 ? '+' : '') + avg.toFixed(2));
}

// ============================================
// SYSTEM PAGE
// ============================================

async function fetchSystemData() {
    try {
        var results = await Promise.allSettled([
            fetch(API_URL + '/system/health'),
            fetch(API_URL + '/taskmaster/components'),
            fetch(API_URL + '/taskmaster/alerts'),
        ]);

        if (results[0].status === 'fulfilled' && results[0].value.ok) {
            var h = await results[0].value.json();
            var streams = h.streams || {};
            var streamOk = Object.values(streams).every(function(s) { return s.state === 'connected'; });
            var se = document.getElementById('sys-overall');
            if (se) { se.textContent = streamOk ? 'HEALTHY' : 'DEGRADED'; se.style.color = streamOk ? 'var(--neon-green)' : 'var(--neon-yellow)'; }

            var sc = Object.keys(streams).length;
            var scon = Object.values(streams).filter(function(s) { return s.state === 'connected'; }).length;
            setText('sys-streams', scon + '/' + sc);

            var streamContainer = document.getElementById('sys-stream-detail');
            if (streamContainer) {
                var shtml = '<table><thead><tr><th>STREAM</th><th>EXCHANGE</th><th>STATE</th><th>LAST MSG</th><th>RECONNECTS</th></tr></thead><tbody>';
                Object.entries(streams).forEach(function(entry) {
                    var name = entry[0], info = entry[1];
                    var stateColor = info.state === 'connected' ? 'var(--neon-green)' : 'var(--neon-red)';
                    shtml += '<tr>';
                    shtml += '<td style="font-family:var(--font-mono)">' + esc(name) + '</td>';
                    shtml += '<td>' + esc(info.exchange || '--') + '</td>';
                    shtml += '<td style="color:' + stateColor + '">' + esc(info.state || '--') + '</td>';
                    shtml += '<td class="metric">' + (info.seconds_since_last_message != null ? info.seconds_since_last_message.toFixed(1) + 's' : '--') + '</td>';
                    shtml += '<td class="metric">' + (info.reconnect_count || 0) + '</td>';
                    shtml += '</tr>';
                });
                shtml += '</tbody></table>';
                streamContainer.innerHTML = shtml;
            }
        }

        if (results[1].status === 'fulfilled' && results[1].value.ok) {
            var components = await results[1].value.json();
            renderSystemComponents(components);
        }

        if (results[2].status === 'fulfilled' && results[2].value.ok) {
            var alerts = await results[2].value.json();
            renderSystemAlerts(alerts);
        }

        updateLastRefresh();
    } catch (e) { console.error('System fetch error:', e); }
}

function renderSystemComponents(components) {
    var container = document.getElementById('sys-components');
    if (!container) return;
    if (!components || components.length === 0) { container.innerHTML = '<div class="table-loading">No components</div>'; return; }
    var html = '';
    components.forEach(function(c) {
        var statusColor = c.status === 'healthy' ? 'var(--neon-green)' : c.status === 'degraded' ? 'var(--neon-yellow)' : 'var(--neon-red)';
        html += '<div class="component-card">';
        html += '<div class="component-status" style="background:' + statusColor + '"></div>';
        html += '<div class="component-info">';
        html += '<div class="component-name">' + esc(c.component_id || c.name || '--') + '</div>';
        html += '<div class="component-detail">' + esc(c.status || '--') + (c.last_activity ? ' | ' + new Date(c.last_activity).toLocaleTimeString() : '') + '</div>';
        html += '</div></div>';
    });
    container.innerHTML = html;
}

function renderSystemAlerts(alerts) {
    var container = document.getElementById('sys-alerts');
    if (!container) return;
    if (!alerts || alerts.length === 0) { container.innerHTML = '<div class="table-loading">No alerts - system healthy</div>'; return; }
    var html = '<table><thead><tr><th>SEVERITY</th><th>COMPONENT</th><th>MESSAGE</th><th>TIME</th></tr></thead><tbody>';
    alerts.forEach(function(a) {
        var sevColor = a.severity === 'critical' ? 'var(--neon-red)' : a.severity === 'warning' ? 'var(--neon-yellow)' : 'var(--text-secondary)';
        html += '<tr>';
        html += '<td style="color:' + sevColor + ';font-weight:600">' + esc(a.severity || 'info').toUpperCase() + '</td>';
        html += '<td style="font-family:var(--font-mono)">' + esc(a.component_id || '--') + '</td>';
        html += '<td>' + esc(a.message || '--') + '</td>';
        html += '<td style="font-size:0.8em;color:var(--text-secondary)">' + (a.timestamp ? new Date(a.timestamp).toLocaleString() : '--') + '</td>';
        html += '</tr>';
    });
    html += '</tbody></table>';
    container.innerHTML = html;
}

// ============================================
// UTILITIES
// ============================================

function setText(id, value) { var el = document.getElementById(id); if (el) el.textContent = value; }
function updateBar(id, pct) { var el = document.getElementById(id); if (el) el.style.width = Math.min(100, Math.max(0, pct)) + '%'; }
function esc(s) { if (!s) return ''; var d = document.createElement('div'); d.textContent = s; return d.innerHTML; }

function addLogEntry(component, message) {
    var log = document.getElementById('activity-log');
    if (!log) return;
    var entry = document.createElement('div');
    entry.className = 'log-entry';
    var time = new Date().toLocaleTimeString('en-US', { hour12: false });
    entry.innerHTML = '<span class="log-time">' + time + '</span><span class="log-component">[' + esc(component) + ']</span><span class="log-message">' + esc(message) + '</span>';
    log.insertBefore(entry, log.firstChild);
    while (log.children.length > 50) log.removeChild(log.lastChild);
}
