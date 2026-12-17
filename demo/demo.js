// Demo for GitHub Pages: plays the API in the browser instead of a server.
//
// data.json holds 500 generated tickets and the clusters the real model
// (all-MiniLM-L6-v2 + HDBSCAN) found for them when the page was built, with
// each cluster's summary, keywords and ticket embeddings. Everything the
// dashboard does works on a copy of that in memory: clear, run with test
// data, re-run the clustering, submit tickets, import a CSV, filter, name and
// resolve clusters. Reloading the page starts over.
//
// Tickets you add are embedded here with the same model (transformers.js,
// downloaded on first use) and join the cluster holding the most similar
// ticket, if it's within the clustering's own distance limit; otherwise
// they're noise. A server re-clusters everything instead.
(function () {
  const MODEL = 'Xenova/all-MiniLM-L6-v2';
  const TRANSFORMERS = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2';
  const TIER_WEIGHTS = { enterprise: 10, pro: 3, free: 1 };
  const MIN_RECENT_FOR_RISING = 3, RISING_FACTOR = 2;
  const HOUR = 3600e3, DAY = 24 * HOUR;

  const realFetch = window.fetch.bind(window);
  const data = realFetch('data.json').then(r => r.json());
  const state = { tickets: [], clusterState: {} };
  const ready = data.then(d => { state.tickets = testTickets(d, true); });

  const uid = () => (crypto.randomUUID ? crypto.randomUUID()
    : 'xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx'.replace(/[xy]/g, c => ((Math.random() * 16) | (c === 'x' ? 0 : 8)).toString(16)));
  const json = (body, status = 200) =>
    new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });
  const wait = ms => new Promise(r => setTimeout(r, ms));

  // The generated tickets, dated as if they had just been generated. With
  // clustered false they wait for the next analyze, like after /seed.
  function testTickets(d, clustered) {
    const now = Date.now();
    return d.tickets.map(t => ({
      id: uid(), text: t.text, timestamp: new Date(now - t.age * 1000).toISOString(),
      sdk_version: t.sdk_version, region: t.region, user_tier: t.user_tier, source: t.source,
      cluster_id: clustered ? t.cluster_id : null, _cluster: t.cluster_id,
    }));
  }

  function newTicket(t) {
    return {
      id: uid(), text: String(t.text || '').trim(), timestamp: t.timestamp || new Date().toISOString(),
      sdk_version: t.sdk_version, region: t.region, user_tier: t.user_tier || 'Free',
      source: t.source || 'web', cluster_id: null,
    };
  }
  const publicTicket = ({ _cluster, ...t }) => t;

  // --- embeddings for typed tickets -------------------------------------
  let extractor;
  function loadModel() {
    if (!extractor) {
      note('Loading the embedding model into your browser (about 25 MB, only the first time)...');
      extractor = import(TRANSFORMERS)
        .then(m => m.pipeline('feature-extraction', MODEL))
        .catch(err => { extractor = null; throw err; });
    }
    return extractor;
  }
  async function embed(texts) {
    const model = await loadModel();
    const out = await model(texts, { pooling: 'mean', normalize: true });
    return out.tolist();
  }
  // The cluster holding the most similar ticket, if that ticket is within
  // the clustering's distance limit; otherwise -1 (noise).
  function nearestCluster(vec, d) {
    let best = -1, bestSim = d.join_similarity;
    for (const [id, c] of Object.entries(d.clusters)) {
      for (const member of c.members) {
        let sim = 0;
        for (let i = 0; i < vec.length; i++) sim += vec[i] * member[i];
        if (sim >= bestSim) { best = Number(id); bestSim = sim; }
      }
    }
    return best;
  }

  // --- the API ------------------------------------------------------------
  const counter = values => {
    const m = new Map();
    values.forEach(v => m.set(v, (m.get(v) || 0) + 1));
    return m;
  };
  const mostCommon = values => {
    let best = 'unknown', n = 0;
    counter(values).forEach((count, v) => { if (count > n) { best = v; n = count; } });
    return best;
  };

  function trend(times, windowHours) {
    const now = Date.now(), w = windowHours * HOUR;
    let recent = 0, previous = 0, older = 0;
    times.forEach(ts => {
      if (now - w < ts && ts <= now) recent++;
      else if (now - 2 * w < ts && ts <= now - w) previous++;
      else if (ts <= now - 2 * w) older++;
    });
    let label;
    if (recent === 0 && previous === 0) label = 'quiet';
    else if (previous === 0 && older === 0) label = 'new';
    else if (previous === 0) label = recent >= MIN_RECENT_FOR_RISING ? 'rising' : 'steady';
    else if (recent >= MIN_RECENT_FOR_RISING && recent >= RISING_FACTOR * previous) label = 'rising';
    else if (recent * RISING_FACTOR <= previous) label = 'falling';
    else label = 'steady';
    const growth = previous ? Math.round(((recent - previous) / previous) * 100) / 100 : null;
    return { recent, previous, growth, label };
  }

  function daily(times, days = 14) {
    const now = Date.now(), counts = new Array(days).fill(0);
    times.forEach(ts => {
      if (ts > now) return;
      const age = Math.floor((now - ts) / DAY);
      if (age < days) counts[days - 1 - age]++;
    });
    return counts;
  }

  function insights(d, params) {
    const windowHours = Math.min(720, Math.max(1, parseInt(params.get('window_hours'), 10) || 24));
    const groups = new Map();
    state.tickets.forEach(t => {
      if (t.cluster_id === null || t.cluster_id === -1 || !d.clusters[t.cluster_id]) return;
      for (const f of ['region', 'user_tier', 'sdk_version']) if (params.get(f) && t[f] !== params.get(f)) return;
      if (!groups.has(t.cluster_id)) groups.set(t.cluster_id, []);
      groups.get(t.cluster_id).push(t);
    });
    const list = [...groups].map(([id, tickets]) => {
      const info = d.clusters[id], times = tickets.map(t => Date.parse(t.timestamp));
      const saved = state.clusterState[id] || {};
      const card = {
        cluster_id: id, size: tickets.length,
        impact_score: tickets.reduce((s, t) => s + (TIER_WEIGHTS[String(t.user_tier || '').toLowerCase()] || 1), 0),
        metadata: { top_sdk_version: mostCommon(tickets.map(t => t.sdk_version)), top_region: mostCommon(tickets.map(t => t.region)) },
        summary: info.summary, samples: info.samples, keywords: info.keywords,
        trend: trend(times, windowHours), daily: daily(times),
        name: saved.name || null, status: 'open', resolved_at: saved.resolved_at || null,
      };
      if (saved.resolved_at) {
        const newer = times.filter(ts => ts > Date.parse(saved.resolved_at)).length;
        card.status = newer ? 'reopened' : 'resolved';
        card.new_since_resolved = newer;
      }
      return card;
    });
    if (params.get('sort') === 'growth') {
      const order = { rising: 0, new: 1, steady: 2, falling: 3, quiet: 4 };
      list.sort((a, b) => order[a.trend.label] - order[b.trend.label] || b.trend.recent - a.trend.recent || b.impact_score - a.impact_score);
    } else {
      list.sort((a, b) => b.impact_score - a.impact_score);
    }
    list.sort((a, b) => (a.status === 'resolved') - (b.status === 'resolved'));
    return { clusters: list };
  }

  function health() {
    const clustered = state.tickets.filter(t => t.cluster_id !== null);
    const noise = clustered.filter(t => t.cluster_id === -1).length;
    return {
      db_status: 'ok', total_tickets: state.tickets.length,
      cluster_count: new Set(clustered.filter(t => t.cluster_id !== -1).map(t => t.cluster_id)).size,
      noise_ratio: clustered.length ? Math.round((noise / clustered.length) * 100) / 100 : 0,
    };
  }

  async function analyze(d) {
    const pending = state.tickets.filter(t => t.cluster_id === null);
    pending.filter(t => t._cluster !== undefined).forEach(t => { t.cluster_id = t._cluster; });
    const typed = pending.filter(t => t._cluster === undefined);
    if (typed.length) {
      let vectors;
      try {
        vectors = await embed(typed.map(t => t.text));
      } catch (err) {
        note('Could not load the embedding model in this browser, so the new tickets stay unclustered. Run the app locally to cluster them.');
        return json({ error: 'Embedding model unavailable', detail: String(err) }, 503);
      }
      typed.forEach((t, i) => { t.cluster_id = nearestCluster(vectors[i], d); });
      const joined = typed.filter(t => t.cluster_id !== -1).length;
      note(`${typed.length} new ticket${typed.length === 1 ? '' : 's'} embedded in your browser: ${joined} joined a cluster, ${typed.length - joined} left as noise.`);
    } else {
      await wait(900); // the real engine takes a moment too
      note('');
    }
    if (!state.tickets.length) return json({ processed_count: 0, clusters_found: 0 });
    const found = new Set(state.tickets.filter(t => t.cluster_id !== null && t.cluster_id !== -1).map(t => t.cluster_id));
    return json({ processed_count: state.tickets.length, clusters_found: found.size });
  }

  function validTicket(t) {
    return t && String(t.text || '').trim() && t.sdk_version && t.region;
  }

  window.fetch = async function (input, init = {}) {
    const url = new URL(typeof input === 'string' ? input : input.url, location.href);
    if (url.pathname.endsWith('/data.json')) return realFetch(input, init);
    const match = url.pathname.match(/\/(health|insights|tickets|analyze|ingest|seed|clear|clusters)(\/.*)?$/);
    if (!match || url.origin !== location.origin) return realFetch(input, init);
    const path = '/' + match[1] + (match[2] || '');
    const method = (init.method || 'GET').toUpperCase();
    const d = await data;
    await ready;
    const body = () => { try { return JSON.parse(init.body || '{}'); } catch (e) { return {}; } };

    if (method === 'GET' && path === '/health') return json(health());
    if (method === 'GET' && path === '/insights') return json(insights(d, url.searchParams));
    if (method === 'GET' && path === '/tickets') {
      const limit = Math.min(1000, Math.max(1, parseInt(url.searchParams.get('limit'), 10) || 100));
      const c = url.searchParams.get('cluster_id');
      const list = state.tickets.filter(t => c === null || t.cluster_id === Number(c))
        .sort((a, b) => b.timestamp.localeCompare(a.timestamp)).slice(0, limit).map(publicTicket);
      return json({ tickets: list });
    }
    if (method === 'POST' && path === '/analyze') return analyze(d);
    if (method === 'POST' && path === '/ingest') {
      const t = body();
      if (!validTicket(t)) return json({ detail: 'text, sdk_version and region are required' }, 422);
      const ticket = newTicket(t);
      state.tickets.push(ticket);
      return json({ ticket_id: ticket.id, status: 'success' });
    }
    if (method === 'POST' && path === '/ingest/batch') {
      const list = (body().tickets || []);
      if (!list.length || list.length > 1000 || !list.every(validTicket)) return json({ detail: 'Invalid batch' }, 422);
      const added = list.map(newTicket);
      state.tickets.push(...added);
      return json({ ticket_ids: added.map(t => t.id), count: added.length });
    }
    if (method === 'POST' && path === '/seed') {
      await wait(700);
      state.tickets.push(...testTickets(d, false));
      note('500 test tickets added. Click "Re-Run Clustering Engine" to group them.');
      return json({ status: 'success', message: 'Test data generated' });
    }
    if (method === 'POST' && path === '/clear') {
      state.tickets = [];
      state.clusterState = {};
      note('');
      return json({ status: 'success', message: 'All tickets cleared' });
    }
    const m = path.match(/^\/clusters\/(-?\d+)$/);
    if (method === 'PATCH' && m) {
      const id = Number(m[1]);
      if (id === -1 || !state.tickets.some(t => t.cluster_id === id)) return json({ detail: 'No such cluster' }, 404);
      const update = body(), saved = state.clusterState[id] = state.clusterState[id] || { name: null, resolved_at: null };
      if ('name' in update) saved.name = String(update.name || '').trim() || null;
      if (update.resolved === true) saved.resolved_at = new Date().toISOString();
      if (update.resolved === false) saved.resolved_at = null;
      return json({ cluster_id: id, ...saved });
    }
    return json({ detail: 'Not found' }, 404);
  };

  // --- banner ---------------------------------------------------------------
  let banner;
  function note(text) {
    if (banner) banner.querySelector('[data-note]').textContent = text;
  }
  document.addEventListener('DOMContentLoaded', async () => {
    const d = await data;
    banner = document.createElement('div');
    banner.className = 'bg-indigo-950 border-b border-indigo-800 text-indigo-100 text-sm px-4 py-2 text-center';
    banner.innerHTML =
      '<span>Demo running in your browser: ' + d.tickets.length + ' generated tickets, clustered with ' + d.model +
      ' and HDBSCAN when this page was built. Clear it, run it with test data, re-run the clustering or add your own tickets ' +
      '(they\'re embedded here by the same model). Nothing leaves your browser; reload to start over. </span>' +
      '<a class="underline" href="https://github.com/PixelCode01/emerging-issue-detector">Source and setup</a>' +
      '<div data-note class="text-amber-300 mt-1"></div>';
    document.body.prepend(banner);
  });
})();
