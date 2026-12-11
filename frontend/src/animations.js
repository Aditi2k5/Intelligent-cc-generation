// Motion helpers for Caption Studio. Standalone: it observes the DOM that
// main.js already builds, so main.js needs no changes.
(() => {
  const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  // Ripple on every button press.
  document.addEventListener('pointerdown', e => {
    const btn = e.target.closest('.primary-button,.row-action-button,.outline-button,.download-button');
    if (!btn || btn.disabled || reduce) return;
    const r = btn.getBoundingClientRect(), size = Math.max(r.width, r.height) / 2;
    const dot = document.createElement('span');
    dot.className = 'ripple';
    dot.style.cssText = `width:${size}px;height:${size}px;left:${e.clientX - r.left - size / 2}px;top:${e.clientY - r.top - size / 2}px`;
    btn.appendChild(dot);
    setTimeout(() => dot.remove(), 650);
  });

  // Staggered entrance for caption rows as they are rendered, and a green
  // flash when a row's text changes (i.e. a blank was just saved).
  const seen = new WeakSet();
  const animateRows = list => {
    [...list.children].forEach((row, i) => {
      if (seen.has(row)) return;
      seen.add(row);
      if (reduce) return;
      row.style.setProperty('--i', Math.min(i, 14));
      row.classList.add('row-enter');
      setTimeout(() => row.classList.remove('row-enter'), 1200 + Math.min(i, 14) * 45);
    });
  };
  const flash = row => {
    if (!row || reduce) return;
    row.classList.remove('row-changed'); void row.offsetWidth; row.classList.add('row-changed');
    setTimeout(() => row.classList.remove('row-changed'), 1200);
  };
  const prevBlank = new Map();
  const watchList = id => {
    const list = document.getElementById(id);
    if (!list) return;
    new MutationObserver(() => {
      animateRows(list);
      [...list.children].forEach(row => {
        const key = row.dataset.id || row.dataset.search || row.textContent.slice(0, 40);
        const blank = row.classList.contains('is-blank');
        if (prevBlank.get(id + key) === true && !blank) flash(row);
        prevBlank.set(id + key, blank);
      });
    }).observe(list, { childList: true });
  };
  watchList('srtList'); watchList('reportList');

  // Counter tick when "blanks remaining" changes.
  const remaining = document.getElementById('blanksRemaining');
  if (remaining) new MutationObserver(() => {
    remaining.classList.remove('tick'); void remaining.offsetWidth; remaining.classList.add('tick');
  }).observe(remaining, { childList: true, characterData: true, subtree: true });

  // Save buttons: brief green "saved" state, finalize button success state.
  const watchBtn = (btn, test, cls) => new MutationObserver(() => btn.classList.toggle(cls, test(btn))).observe(btn, { childList: true, characterData: true, subtree: true });
  const hook = root => root.querySelectorAll?.('#finalizeBtn').forEach(b => {
    if (b._m) return; b._m = 1; watchBtn(b, x => x.textContent.includes('Finalized'), 'is-done');
  });
  hook(document);
  new MutationObserver(() => hook(document)).observe(document.body, { childList: true, subtree: true });

  // Animated count-up for the result stats.
  // The count-up writes to the element itself, which fires the observer
  // below; those writes must be ignored, or every frame starts another
  // count-up and the loops multiply until the page freezes.
  let counting = false, countFrame = 0;
  const countUp = el => {
    const target = parseInt(el.textContent, 10);
    if (reduce || !Number.isFinite(target) || target < 2 || el.dataset.counted === String(target)) return;
    el.dataset.counted = String(target);
    cancelAnimationFrame(countFrame);
    const t0 = performance.now(), dur = 900;
    const step = t => {
      const p = Math.min(1, (t - t0) / dur);
      counting = true;
      el.textContent = Math.round(target * (1 - Math.pow(1 - p, 3)));
      queueMicrotask(() => { counting = false; });
      if (p < 1) countFrame = requestAnimationFrame(step);
    };
    countFrame = requestAnimationFrame(step);
  };
  const stat = document.getElementById('statCount');
  if (stat) new MutationObserver(() => { if (counting || !/^\d+$/.test(stat.textContent) || stat.dataset.counted === stat.textContent) return; countUp(stat); }).observe(stat, { childList: true });

  // Upload drop zone: pointer-following spotlight and a springy "landing"
  // when a file is dropped.
  const zone = document.getElementById('dropZone');
  if (zone) {
    zone.addEventListener('pointermove', e => {
      const r = zone.getBoundingClientRect();
      zone.style.setProperty('--mx', `${e.clientX - r.left}px`);
      zone.style.setProperty('--my', `${e.clientY - r.top}px`);
    });
    zone.addEventListener('drop', () => {
      if (reduce) return;
      zone.classList.remove('just-dropped'); void zone.offsetWidth; zone.classList.add('just-dropped');
      setTimeout(() => zone.classList.remove('just-dropped'), 750);
    });
  }

  // Progress: bump the percentage as it changes, ease the label in when the
  // step changes, and switch to a success state at 100%.
  const progressBox = document.getElementById('progress');
  const percent = document.getElementById('progressPercent');
  const label = document.getElementById('progressLabel');
  const retrigger = (el, cls) => { el.classList.remove(cls); void el.offsetWidth; el.classList.add(cls); };
  if (percent) new MutationObserver(() => {
    progressBox?.classList.toggle('is-complete', parseInt(percent.textContent, 10) >= 100);
    if (!reduce) retrigger(percent, 'tick');
  }).observe(percent, { childList: true, characterData: true, subtree: true });
  let lastLabel = label?.textContent;
  if (label) new MutationObserver(() => {
    if (label.textContent === lastLabel) return;
    lastLabel = label.textContent;
    if (!reduce) retrigger(label, 'swap');
  }).observe(label, { childList: true, characterData: true, subtree: true });

  // "Play audio moment": mark the button as playing until the video stops.
  const video = document.getElementById('resultVideo');
  const toSeconds = t => t.trim().split(':').reduce((acc, n) => acc * 60 + parseFloat(n), 0);
  let playingBtn, playingTimer;
  const stopPlaying = () => { playingBtn?.classList.remove('playing'); playingBtn = null; clearTimeout(playingTimer); };
  document.addEventListener('click', e => {
    const btn = e.target.closest('.play-moment');
    if (!btn) return;
    stopPlaying();
    const [from, to] = (btn.closest('.report-row')?.querySelector('.timestamp-link')?.textContent || '').split('—');
    const dur = Math.max(0.5, toSeconds(to || '') - toSeconds(from || '')) || 3;
    btn.style.setProperty('--dur', `${dur}s`);
    btn.classList.add('playing');
    playingBtn = btn;
    playingTimer = setTimeout(stopPlaying, (dur + 1) * 1000);
  });
  video?.addEventListener('pause', stopPlaying);
  video?.addEventListener('ended', stopPlaying);

  // Edit + save: light up a row's save button once its text has changed,
  // spin while an edit saves, and flash the row when it comes back.
  document.addEventListener('input', e => {
    const box = e.target.closest('textarea[data-edit-input]');
    if (!box) return;
    const dirty = box.value.trim() !== '' && box.value !== box.defaultValue;
    box.classList.toggle('is-dirty', dirty);
    box.closest('.report-row')?.querySelector('.save-edit,.save-blank')?.classList.toggle('is-dirty', dirty);
  });
  let savedId = null;
  document.addEventListener('click', e => {
    const btn = e.target.closest('[data-save-edit]');
    if (!btn) return;
    const box = document.querySelector(`[data-edit-input="${btn.dataset.saveEdit}"]`);
    if (!box?.value.trim()) return;
    savedId = btn.dataset.saveEdit;
    btn.classList.add('is-busy');
    setTimeout(() => { btn.classList.remove('is-busy'); if (savedId === btn.dataset.saveEdit) savedId = null; }, 6000);
  });
  const reportList = document.getElementById('reportList');
  if (reportList) new MutationObserver(() => {
    if (savedId === null) return;
    flash(reportList.querySelector(`[data-edit-input="${savedId}"]`)?.closest('.report-row'));
    savedId = null;
  }).observe(reportList, { childList: true });
})();