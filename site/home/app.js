(() => {
  'use strict';

  // 1. numbers: every [data-v] takes its value from the generated FACTS (results/*.json)
  const F = window.FACTS;
  document.querySelectorAll('[data-v]').forEach((el) => {
    const key = el.dataset.v;
    if (key in F) el.textContent = String(F[key]);
    else console.error(`no value for ${key}`);
  });

  // 2. links: the repository URL, and evidence links to files of the repository
  const repo = F.repoUrl;
  document.querySelectorAll('[data-href]').forEach((a) => { a.href = repo; a.rel = 'noopener'; });
  document.querySelectorAll('[data-href-file]').forEach((a) => {
    a.href = `${repo}/blob/main/${a.dataset.hrefFile}`;
    a.rel = 'noopener';
  });

  // 3. the results table from RESULTS; the highest value of each numeric column is bold (as in the paper)
  const R = window.RESULTS;
  const host = document.querySelector('[data-table="main"]');
  if (host && R) {
    const numeric = R.columns.filter((c) => c.key !== 'name');
    const best = {};
    for (const c of numeric) best[c.key] = Math.max(...R.rows.map((r) => r[c.key]));
    const fmt = (c, v) => (c.key.startsWith('pickscore') ? v.toFixed(2) : v.toFixed(3));
    const table = document.createElement('table');
    table.className = 'tbl';
    const head = R.columns.map((c) => `<th scope="col">${c.label}</th>`).join('');
    const body = R.rows.map((r) => {
      const cells = R.columns.map((c) => {
        if (c.key === 'name') return `<th scope="row">${r.name}</th>`;
        const text = fmt(c, r[c.key]);
        return `<td>${r[c.key] === best[c.key] ? `<b>${text}</b>` : text}</td>`;
      });
      return `<tr${r.name.startsWith('ComposeOPD') ? ' class="ours"' : ''}>${cells.join('')}</tr>`;
    }).join('');
    table.innerHTML = `<thead><tr>${head}</tr></thead><tbody>${body}</tbody>`;
    host.append(table);
  }

  // 4. judge win rates from RESULTS
  const list = document.querySelector('[data-judge]');
  if (list && R && R.judge_win_rate_of_composeopd) {
    for (const [name, v] of Object.entries(R.judge_win_rate_of_composeopd.values)) {
      const li = document.createElement('li');
      li.textContent = `${name}: ${v.toFixed(3)}`;
      list.append(li);
    }
  }

  // 5. BibTeX from CITE
  const bib = document.querySelector('[data-bib]');
  if (bib && window.CITE) bib.textContent = window.CITE.bibtex;

  // 6. copy buttons
  document.querySelectorAll('[data-copy]').forEach((b) => b.addEventListener('click', async () => {
    const source = document.getElementById(b.dataset.copy);
    if (!source) return;
    try {
      await navigator.clipboard.writeText(source.innerText);
      const old = b.textContent;
      b.textContent = 'copied';
      setTimeout(() => { b.textContent = old; }, 1200);
    } catch (err) {
      b.textContent = 'select and copy';
    }
  }));
})();
