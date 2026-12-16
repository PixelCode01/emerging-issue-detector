// Read-only demo for GitHub Pages: answers the dashboard's requests from
// data.json (500 test tickets clustered by the real model when the page was
// built) instead of a server.
(function () {
  const data = fetch('data.json').then(r => r.json());
  const realFetch = window.fetch.bind(window);
  const json = (body, status = 200) =>
    new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });

  function readOnly() {
    note('This demo is read-only. Run the app locally (see the README) to add tickets, name clusters or re-seed.');
    return json({ error: 'read-only demo', detail: 'This demo is read-only.' }, 403);
  }

  window.fetch = async function (input, init = {}) {
    const url = new URL(typeof input === 'string' ? input : input.url, location.href);
    const path = url.pathname.replace(/^.*\/(?=(health|insights|tickets|analyze|ingest|seed|clear|clusters)\b)/, '/');
    const method = (init.method || 'GET').toUpperCase();
    if (path === 'data.json' || url.pathname.endsWith('/data.json')) return realFetch(input, init);
    const d = await data;
    if (method === 'GET' && path === '/health') return json(d.health);
    if (method === 'GET' && path === '/insights') return json(d.insights[url.searchParams.get('sort') || 'impact'] || d.insights.impact);
    if (method === 'GET' && path === '/tickets') {
      const c = url.searchParams.get('cluster_id');
      return json(c === null ? d.tickets : (d.cluster_tickets[c] || { tickets: [] }));
    }
    if (method === 'POST' && path === '/analyze') {
      const clusters = d.insights.impact.clusters;
      return json({ processed_count: d.health.total_tickets, clusters_found: clusters.length });
    }
    if (/^\/(ingest|seed|clear|clusters)/.test(path)) return readOnly();
    return realFetch(input, init);
  };
  // Clear Data asks the user to confirm before it would be refused anyway.
  const realConfirm = window.confirm.bind(window);
  window.confirm = msg => (/delete all tickets/i.test(msg) ? true : realConfirm(msg));

  let banner;
  function note(text) {
    if (!banner) return;
    banner.querySelector('[data-note]').textContent = text;
  }
  document.addEventListener('DOMContentLoaded', async () => {
    const d = await data;
    banner = document.createElement('div');
    banner.className = 'bg-indigo-950 border-b border-indigo-800 text-indigo-100 text-sm px-4 py-2 text-center';
    const built = new Date(d.built).toLocaleString();
    banner.innerHTML =
      '<span>Live demo: 500 generated tickets, clustered with all-MiniLM-L6-v2 and HDBSCAN on ' + built +
      '. Click a cluster to see its tickets. </span>' +
      '<a class="underline" href="https://github.com/PixelCode01/emerging-issue-detector">Source and setup</a>' +
      '<div data-note class="text-amber-300 mt-1"></div>';
    document.body.prepend(banner);
    // The demo's clusters were worked out when the page was built, so it can't filter them.
    const filters = document.getElementById('insight-filters');
    if (filters) filters.remove();
  });
})();
