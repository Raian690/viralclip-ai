/* Clip cards + the clip editor window (edit clip / reframing / subtitles / hook).
   The editor keeps the WHOLE set of choices in one object (`edit`), shows a small fast preview of it (draft) and, on
   "Apply", renders the real clip. Server side: app/editor.py + POST /api/jobs/<id>/clips/<mid>/edit. */
(() => {
  const esc = (t) => String(t ?? "").replace(/[&<>"']/g, (c) => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
  const fmt = (s) => { s = Math.max(0, Math.round(s)); return Math.floor(s / 60) + ":" + String(s % 60).padStart(2, "0"); };
  const J = (r) => r.json().catch(() => ({}));
  const bust = {};                                  // "jobId/mid" -> timestamp of the last finished edit (forces the player to reload)
  const ICON = {
    clip: '<path d="M6 6l12 12M6 18L18 6"/><circle cx="6" cy="6" r="2.2"/><circle cx="6" cy="18" r="2.2"/>',
    reframe: '<path d="M4 8V5h3M17 5h3v3M20 16v3h-3M7 19H4v-3"/><rect x="8" y="8" width="8" height="8" rx="1"/>',
    subs: '<path d="M5 6h14M12 6v13M9 19h6"/>',
    hook: '<path d="M12 3l1.8 5.2L19 10l-5.2 1.8L12 17l-1.8-5.2L5 10l5.2-1.8z"/><path d="M18 16l.7 2 2 .7-2 .7-.7 2-.7-2-2-.7 2-.7z"/>',
    down: '<path d="M12 4v11M7 11l5 5 5-5M5 20h14"/>',
    copy: '<rect x="9" y="9" width="11" height="11" rx="2"/><path d="M5 15V6a2 2 0 012-2h9"/>',
  };
  const icon = (k) => `<svg class="ic" viewBox="0 0 24 24"><path d="${{ear: "M7 10a5 5 0 1110 0c0 2.5-2 3-2 5a3 3 0 01-6 0M10 10a2 2 0 114 0", plus: "M12 5v14M5 12h14"}[k]}"/></svg>`;
  const svg = (k) => `<svg viewBox="0 0 24 24">${ICON[k]}</svg>`;
  const url = (u, jid, mid) => { const b = bust[jid + "/" + mid]; return b && u ? u + (u.includes("?") ? "&" : "?") + "b=" + b : u; };

  // ================================================================= clip card
  function card(d) {
    const ready = d.status === "done" && d.url;
    const can = ready && d.jid && d.mid && !d.editing;
    const tags = (d.hashtags || []).map((h) => "#" + String(h).replace(/^#/, "")).join(" ");
    const caption = [d.hook, tags].filter(Boolean).join(" ");
    const tool = (k, label) => `<button class="tool" data-ed="${k}" ${can ? "" : "disabled"}>${svg({clip: "clip", reframe: "reframe", subs: "subs", hook: "hook"}[k])}<span>${label}</span></button>`;
    return `<div class="clipcard" data-jid="${esc(d.jid || "")}" data-mid="${esc(d.mid || "")}">
      <div class="vid">
        <div class="vtag"><span>${esc(d.label || "Clip")}</span>${d.score != null ? `<span><em>~</em> viral <b>${Math.round(d.score)}</b> /100</span>` : ""}</div>
        ${ready ? `<video data-job="${esc(d.jid || "")}" data-mid="${esc(d.mid || "")}" src="${esc(url(d.url, d.jid, d.mid))}" controls preload="metadata" playsinline></video>`
          : `<div class="vwait">${d.status === "error" ? `<span class="badc">Failed<br>${esc(d.error || "")}</span>` : esc(d.waitText || "Working on it…")}</div>`}
      </div>
      <div class="body">
        <h3>${esc(d.title || d.label || "Clip")}</h3>
        ${d.desc ? `<div class="desc">${esc(d.desc)}</div>` : ""}
        <div class="chiprow"><span class="chip">${esc(d.seconds != null ? fmt(d.seconds) : "")}</span><span class="chip">9:16</span>${d.style ? `<span class="chip">${esc(d.style)}</span>` : ""}${(d.extra || []).map((x) => `<span class="chip">${esc(x)}</span>`).join("")}</div>
        ${d.title ? `<div class="social"><span class="net">TITLE</span><span class="txt">${esc(d.title)}</span><button data-copy="${esc(d.title)}" title="Copy">${svg("copy").replace("<svg", '<svg width="15" height="15" style="stroke:currentColor;fill:none;stroke-width:1.6"')}</button></div>` : ""}
        ${caption ? `<div class="social"><span class="net">CAPTION</span><span class="txt">${esc(caption)}</span><button data-copy="${esc(caption)}" title="Copy">${svg("copy").replace("<svg", '<svg width="15" height="15" style="stroke:currentColor;fill:none;stroke-width:1.6"')}</button></div>` : ""}
        ${d.desc ? `<details class="viewdesc"><summary>view description</summary><div>${esc(d.title || "")}\n\n${esc(d.desc)}\n\n${esc(tags)}</div></details>` : ""}
        ${d.note ? `<div class="muted small" style="margin-bottom:8px">${esc(d.note)}</div>` : ""}
        ${d.editing ? `<div class="busy">Applying your edit… the clip below updates when it finishes.</div>` : ""}
        ${d.editError ? `<div class="err small" style="margin:8px 0">Edit failed, your old clip is kept: ${esc(d.editError)}</div>` : ""}
        ${d.checks ? `<details class="checks"><summary class="${d.checks.ready ? "okc" : "badc"}">${d.checks.ready ? "✓" : "⚠"} ${esc(d.checks.summary)}</summary>
          ${d.checks.rows.map((r) => `<div class="${r.ok ? "okc" : "badc"} small">${r.ok ? "✓" : "✗"} ${esc(r.name)} <span class="muted">· ${esc(r.detail)}</span></div>`).join("")}</details>` : ""}
        <div class="tools">${d.jid ? tool("clip", "edit clip") + tool("reframe", "reframing") + tool("subs", "subtitles") + tool("hook", "edit hook") : ""}
          ${ready ? `<a class="tool primary" href="${esc(d.dl || d.url)}" download>${svg("down")}<span>download</span></a>` : ""}
          ${(d.actions || []).map((a) => `<button class="tool" data-act="${esc(a.act)}" ${Object.entries(a.data || {}).map(([k, v]) => `data-${k}="${esc(v)}"`).join(" ")} ${a.disabled ? "disabled" : ""}><span>${esc(a.label)}</span></button>`).join("")}
        </div>
      </div>
    </div>`;
  }

  // Keep the elements of cards that did not change (a playing video must never be redrawn): items = [{key, sig, html}]
  function sync(box, items) {
    const have = new Map([...box.children].map((el) => [el.dataset.key, el]));
    let prev = null;
    for (const it of items) {
      let el = have.get(it.key);
      if (!el || el.dataset.sig !== it.sig) {
        const t = document.createElement("div"); t.innerHTML = it.html.trim();
        const fresh = t.firstElementChild; fresh.dataset.key = it.key; fresh.dataset.sig = it.sig;
        if (el) el.replaceWith(fresh); el = fresh;
      }
      have.delete(it.key);
      if (prev ? prev.nextElementSibling !== el : box.firstElementChild !== el) box.insertBefore(el, prev ? prev.nextElementSibling : box.firstElementChild);
      prev = el;
    }
    have.forEach((el) => el.remove());
  }

  document.addEventListener("click", (e) => {
    const c = e.target.closest("[data-copy]");
    if (c) { navigator.clipboard.writeText(c.dataset.copy).then(() => toast("Copied")); return; }
    const b = e.target.closest("button[data-ed]");
    if (b && !b.disabled) {
      const cc = b.closest(".clipcard");
      if (cc && cc.dataset.jid) open(cc.dataset.jid, cc.dataset.mid, {clip: "clip", reframe: "reframe", subs: "subs", hook: "hook"}[b.dataset.ed]);
    }
  });

  function toast(t) {
    const bad = /fail|error|could not|cannot|wrong|limit|upgrade|please|did not|missing/i.test(t);
    const el = document.createElement("div"); el.className = "toast" + (bad ? " bad" : ""); el.setAttribute("role", "status"); el.textContent = t; document.body.appendChild(el);
    setTimeout(() => el.remove(), bad ? 5200 : 2600);
  }
  // a proper dialog instead of the browser's confirm()
  function confirmBox(title, text, okLabel) {
    return new Promise((resolve) => {
      const el = document.createElement("div"); el.className = "auth"; el.setAttribute("role", "dialog"); el.setAttribute("aria-modal", "true");
      el.innerHTML = `<div class="box"><h2 style="font-size:22px">${esc(title)}</h2><div class="muted" style="margin:6px 0 16px">${esc(text || "")}</div>
        <div style="display:flex;gap:10px;justify-content:flex-end"><button class="ghost" data-no>Cancel</button><button class="primary" data-yes>${esc(okLabel || "OK")}</button></div></div>`;
      const done = (v) => { el.remove(); document.removeEventListener("keydown", key); resolve(v); };
      const key = (e) => { if (e.key === "Escape") done(false); };
      el.addEventListener("click", (e) => { if (e.target === el || e.target.closest("[data-no]")) done(false); if (e.target.closest("[data-yes]")) done(true); });
      document.addEventListener("keydown", key); document.body.appendChild(el); el.querySelector("[data-yes]").focus();
    });
  }

  // ================================================================= editor window
  let OPTS = null, S = null;
  const clone = (o) => JSON.parse(JSON.stringify(o || {}));
  const SIZES = [["s", "S"], ["m", "M"], ["l", "L"], ["xl", "XL"]];
  const ANIMS = [["pop", "pop"], ["glow", "glow"], ["box", "box"], ["none", "none"], ["type", "typewriter"], ["single", "big word"], ["lines", "two lines"]];
  const HOOK_IDEAS = ["Wait for it…", "You won't believe this", "Watch till the end", "This went wrong fast", "Nobody saw this coming"];
  const LAYOUTS = [["auto", "Auto", "Finds the streamer cam and picks the best layout"], ["stack", "Cam on top + gameplay", "Streamer panel above, the game below"],
                   ["fill", "Follow the face", "Crops to the speaker and follows them"], ["fit", "Whole screen", "Everything visible, blurred sides"]];
  const CAMS = [["top-left", "↖"], ["top-right", "↗"], ["bottom-left", "↙"], ["bottom-right", "↘"]];

  const pauseAll = () => document.querySelectorAll("video").forEach((v) => { try { v.pause(); } catch (e) {} });

  async function open(jobId, mid, tab) {
    pauseAll();
    if (S) close();
    if (!OPTS) OPTS = await J(await fetch("/api/editor/options"));
    const r = await fetch(`/api/jobs/${jobId}/clips/${mid}/editor`);
    const data = await J(r);
    if (!r.ok) { toast(data.detail || "This clip cannot be edited yet."); return; }
    S = {jobId, mid, tab: tab || "subs", data, wo: data.words, edit: clone(data.edit), saved: clone(data.edit),
         dirty: false, showing: "current", draftBusy: false, pending: false, applying: false, timers: []};
    const el = document.createElement("div"); el.className = "ed"; el.id = "editor";
    el.innerHTML = `
      <div class="ed-head"><div><div class="mono" id="edKicker"></div><h2 id="edTitle"></h2></div><button class="x" data-x title="Close">✕</button></div>
      <div class="ed-body">
        <div class="ed-stage">
          <div class="ed-phone"><video id="edVideo" controls playsinline></video><div id="edDrag" class="dragl"></div>
            <div class="ov" id="edOv"><div><div class="spin"></div><span id="edOvText"></span></div></div></div>
          <div class="ed-bar">
            <div class="seg" id="edSeg"><button data-show="current" class="on">Current clip</button><button data-show="draft" disabled>Preview</button></div>
            <label class="small muted" style="display:flex;gap:6px;align-items:center"><input type="checkbox" id="edAuto" checked> auto preview</label>
          </div>
          <div class="stat" id="edStat"></div>
        </div>
        <div class="ed-side">
          <div class="ed-tabs" id="edTabs">
            <button data-tab="style">presets</button><button data-tab="clip">edit clip</button><button data-tab="reframe">reframing</button><button data-tab="subs">subtitles</button><button data-tab="hook">edit hook</button><button data-tab="fx">effects</button>
          </div>
          <div class="ed-pane" id="edPane"></div>
          <div class="ed-foot"><button class="ghost small" data-reset>Reset</button><button class="ghost small" data-preview>Preview</button>
            <button class="primary" data-apply>Apply &amp; export</button></div>
        </div>
      </div>`;
    pauseAll();
    document.body.appendChild(el); document.body.style.overflow = "hidden";
    S.el = el;
    el.addEventListener("click", onClick); el.addEventListener("input", onInput); el.addEventListener("change", onChange);
    window.addEventListener("keydown", onKey);
    $("edVideo").addEventListener("timeupdate", () => {
      const box = $("edLines"); if (!box) return;
      const ct = $("edVideo").currentTime; let hit = null;
      box.querySelectorAll(".line").forEach((r) => { const on = ct >= +r.dataset.start - 0.05 && ct <= +r.dataset.end + 0.15; r.classList.toggle("on", on); if (on) hit = r; });
      if (hit && S.lastHit !== hit.dataset.start) { S.lastHit = hit.dataset.start; if (!box.contains(document.activeElement)) hit.scrollIntoView({block: "nearest"}); }
    });
    $("edVideo").src = url(data.url, jobId, mid);
    if (data.draft && data.draft.status === "rendering") watchDraft();
    if (data.editing) { S.applying = true; overlay("Exporting your last edit…"); watchApply(); }
    draw();
  }
  const $ = (id) => document.getElementById(id);
  const onKey = (e) => { if (e.key === "Escape") close(); };

  function close() {
    if (!S) return;
    S.timers.forEach(clearTimeout); S.closed = true;
    window.removeEventListener("keydown", onKey);
    try { $("edVideo").pause(); } catch (e) {}
    S.el.remove(); document.body.style.overflow = ""; S = null;
  }

  function overlay(text) { if (!S) return; $("edOv").classList.toggle("on", !!text); $("edOvText").textContent = text || ""; }

  const TITLES = {style: ["Editor · presets", "style presets"], clip: ["Editor · clip", "edit clip"], reframe: ["Editor · framing", "reframing"], subs: ["Editor · subtitles", "subtitles"], hook: ["Editor · hook", "edit hook"], fx: ["Editor · effects", "sounds, effects & frames"]};
  function draw() {
    $("edKicker").textContent = TITLES[S.tab][0]; $("edTitle").textContent = TITLES[S.tab][1];
    S.el.querySelectorAll("#edTabs button").forEach((b) => b.classList.toggle("on", b.dataset.tab === S.tab));
    $("edPane").innerHTML = PANES[S.tab]();
    stat(); buttons(); drawDrag(); if (S.tab === "style") loadPresets();
  }
  function stat() {
    const [s, e] = windowNow();
    $("edStat").textContent = `${fmt(s)} → ${fmt(e)} · ${Math.round(e - s)} s${(S.edit.fixes || []).length + (S.edit.adds || []).length ? ` · ${(S.edit.fixes || []).length + (S.edit.adds || []).length} subtitle edits` : ""}`;
  }
  function buttons() {
    const busy = S.applying || S.data.editing;
    S.el.querySelector("[data-apply]").disabled = busy || (!S.dirty);
    S.el.querySelector("[data-preview]").disabled = busy;
    S.el.querySelector("[data-apply]").textContent = busy ? "Exporting…" : "Apply & export";
  }
  function windowNow() {
    const t = S.edit.trim || {}, [o0, o1] = S.data.original, dur = S.data.source_duration;
    let s = Math.max(0, o0 + (t.start || 0)), e = Math.min(dur, o1 + (t.end || 0));
    if (e - s < 3) { e = Math.min(dur, s + 3); s = Math.max(0, e - 3); }
    return [s, Math.min(e, s + 120)];
  }

  // ---- helpers that build controls
  const seg = (k, opts, cur, attr = "data-k") => `<div class="grid${opts.length === 4 ? 4 : opts.length === 3 ? 3 : 2}">${opts.map(([v, l]) =>
    `<button class="opt ${cur === v ? "on" : ""}" ${attr}="${k}" data-v="${esc(v)}">${esc(l)}</button>`).join("")}</div>`;
  const toggle = (label, k, on, attr = "data-t") => `<div class="row"><span class="mono">${label}</span><button class="sw ${on ? "on" : ""}" ${attr}="${k}" aria-pressed="${!!on}"></button></div>`;
  const hk = () => S.edit.hook || {};

  // caption lines: the heard words grouped like the captions (a pause or ~7 words starts a new line), plus the lines you added
  function groupLines() {
    const out = []; let cur = null;
    for (const w of S.wo) {
      if (!cur || w.start - cur.end > 0.6 || cur.n >= 7 || cur.chars + w.word.length > 42) { cur = {t0: w.start, t1: w.start, end: w.end, words: [w.word], n: 1, chars: w.word.length}; out.push(cur); }
      else { cur.t1 = w.start; cur.end = w.end; cur.words.push(w.word); cur.n++; cur.chars += w.word.length + 1; }
    }
    return out;
  }
  const near = (a, b) => Math.abs(a - b) < 0.03;
  function linesHtml() {
    const rows = groupLines().map((l) => {
      const orig = l.words.join(" "), fx = (S.edit.fixes || []).find((f) => near(f.t0, l.t0) && near(f.t1, l.t1));
      return {t: l.t0, html: `<div class="line ${fx ? "fixed" : ""}" data-start="${l.t0}" data-end="${l.end}">
        <button class="ltime" data-seek="${l.t0}">${fmt(l.t0)}</button>
        <input class="lineIn" value="${esc(fx ? fx.text : orig)}" data-t0="${l.t0}" data-t1="${l.t1}" data-orig="${esc(orig)}" spellcheck="true">
        <button class="lrev" data-revert data-t0="${l.t0}" data-t1="${l.t1}" title="Back to what was heard">↺</button></div>`};
    });
    (S.edit.adds || []).forEach((a, i) => rows.push({t: a.t0, html: `<div class="line fixed" data-start="${a.t0}" data-end="${a.t1}">
        <button class="ltime" data-seek="${a.t0}">${fmt(a.t0)}</button>
        <input class="lineIn" value="${esc(a.text)}" data-add="${i}" placeholder="type the words said here" spellcheck="true">
        <button class="lrev" data-deladd="${i}" title="Remove this line">✕</button></div>`}));
    return rows.sort((a, b) => a.t - b.t).map((r) => r.html).join("");
  }
  const PANES = {
    fx() {
      const e = S.edit, sa = e.sfx_add || [], fx = e.fx || [], fr = e.frame || {style: "none", color: "#ffffff", size: "medium"};
      const opt = (arr, cur) => arr.map((o) => `<option value="${o.id}" ${o.id === cur ? "selected" : ""}>${esc(o.label)}</option>`).join("");
      const num = (v, attr) => `<input type="number" class="tnum" step="0.1" min="0" value="${v}" ${attr}>`;
      const colors = ["#ffffff", "#ff2a6d", "#ffe600", "#39ff14", "#00e5ff", "#8b5cff", "#ff8a2a"];
      return `<div class="hint">Move the video to the moment you want, then add. Times are seconds into this clip. Tick "Auto-preview" or press Preview to see them.</div>
        <div class="sec"><div class="seclab">Sound effects</div>
          <div class="addrow"><select id="sfxKind">${opt(OPTS.sfx, "whoosh")}</select>
            <button class="ghost small" data-hear="sel">▶ Hear</button><button class="primary small" data-sfxadd>+ Add at playhead</button></div>
          ${sa.length ? sa.map((a, i) => `<div class="fxrow"><span class="mono">at</span>${num(a.t, `data-sa="${i}:t"`)}<span class="fxname">${esc((OPTS.sfx.find((o) => o.id === a.kind) || {}).label || a.kind)}</span>
            <input type="range" min="10" max="150" value="${Math.round(a.vol * 100)}" data-sa="${i}:vol" title="Volume"><button class="ghost small" data-hear="${a.kind}">▶</button><button class="ghost small" data-del="sfx_add:${i}" aria-label="Remove">✕</button></div>`).join("") : '<div class="muted small">No sounds added yet. Automatic sound effects can be switched in "edit clip".</div>'}
        </div>
        <div class="sec"><div class="seclab">Picture effects</div>
          <div class="addrow"><select id="fxKind">${opt(OPTS.fx, "flash")}</select>
            <select id="fxLen"><option value="0.3">0.3 s</option><option value="0.6" selected>0.6 s</option><option value="1">1 s</option><option value="2">2 s</option><option value="4">4 s</option></select>
            <button class="primary small" data-fxadd>+ Add at playhead</button></div>
          ${fx.length ? fx.map((a, i) => `<div class="fxrow"><span class="fxname">${esc((OPTS.fx.find((o) => o.id === a.kind) || {}).label || a.kind)}</span>
            <span class="mono">from</span>${num(a.t0, `data-fxr="${i}:t0"`)}<span class="mono">to</span>${num(a.t1, `data-fxr="${i}:t1"`)}<button class="ghost small" data-del="fx:${i}" aria-label="Remove">✕</button></div>`).join("") : '<div class="muted small">No effects added yet.</div>'}
        </div>
        <div class="sec"><div class="seclab">Frame</div>
          <div class="fgrid">${OPTS.frames.map((f) => `<button class="fcard ${fr.style === f.id ? "on" : ""}" data-fs="${f.id}"><span class="fprev fp-${f.id}" style="--c:${fr.color}"></span><span>${esc(f.label)}</span></button>`).join("")}</div>
          ${fr.style !== "none" && fr.style !== "film" ? `<div class="addrow" style="margin-top:10px"><span class="mono">colour</span>${colors.map((c) => `<button class="sw ${fr.color === c ? "on" : ""}" style="background:${c}" data-fcol="${c}" aria-label="${c}"></button>`).join("")}<input type="color" value="${fr.color}" data-fcolor>
            <span class="mono" style="margin-left:8px">thickness</span>${["thin", "medium", "thick"].map((z) => `<button class="chip ${fr.size === z ? "on" : ""}" data-fsize="${z}">${z}</button>`).join("")}</div>` : ""}
        </div>`;
    },
    style() {
      const cur = S.edit.style || S.data.style, p = S.presets || {}, items = p.items || {};
      const card = (st) => `<button class="pcard ${cur === st.id ? "on" : ""}" data-style="${st.id}">
        <div class="pimg">${items[st.id] ? `<img alt="${esc(st.label)} preview" src="/api/jobs/${S.jobId}/clips/${S.mid}/preset/${st.id}.jpg?v=${p.stamp}">` : `<div class="pwait"><div class="spin"></div></div>`}</div>
        <div class="pname">${esc(st.label)}${cur === st.id ? '<span class="pcur">in use</span>' : ""}</div></button>`;
      return `<div class="hint">Pick the look for this clip. Each picture is this clip in that preset. Your own tweaks (subtitle look, size, position…) are cleared when you pick a new preset.</div>
        <div class="pgrid">${OPTS.styles.map(card).join("")}</div>
        <div style="margin-top:12px;display:flex;gap:8px;align-items:center"><button class="ghost small" data-prefresh>Refresh pictures</button>
          <span class="muted small">${p.status === "rendering" ? "Making previews… " + Object.keys(items).length + " of " + OPTS.styles.length : p.status === "error" ? "Some previews failed" : ""}</span></div>`;
    },
    subs() {
      const e = S.edit, words = S.wo;
      return `
      ${toggle("Show subtitles", "captions", e.captions !== false)}
      <div class="sec"><span class="mono">Preset</span><div class="grid3">
        <button class="opt ${!e.look ? "on" : ""}" data-k="look" data-v="">Current</button>
        ${OPTS.looks.map((l) => `<button class="opt ${e.look === l.id ? "on" : ""}" data-k="look" data-v="${l.id}"><i class="dot" style="background:${l.dot}"></i>${esc(l.label)}</button>`).join("")}</div></div>
      <div class="sec"><span class="mono">Letters</span>${seg("uppercase", [["", "auto"], ["true", "ABC"], ["false", "abc"]], e.uppercase === undefined ? "" : String(e.uppercase))}</div>
      <div class="sec"><div class="row" style="margin:0 0 4px"><span class="mono">Dim inactive words</span><span class="mono" id="inactiveV">${e.inactive ?? 100}%</span></div>
        <input type="range" min="0" max="100" value="${e.inactive ?? 100}" data-r="inactive"></div>
      <div class="sec"><div class="row" style="margin:0 0 4px"><span class="mono">Background glow</span><span class="mono" id="bg_glowV">${e.bg_glow ? e.bg_glow + "%" : "off"}</span></div>
        <input type="range" min="0" max="100" value="${e.bg_glow || 0}" data-r="bg_glow"></div>
      <div class="sec"><span class="mono">Position</span><div class="muted small" style="margin:0 0 8px">Pick a place, or <b>drag the “subtitles” box on the video</b> anywhere you like (double-click it to reset).${e.cap_pos ? ' <a href="#" data-resetcap-link>Reset</a>' : ""}</div>${seg("position", [["auto", "auto"], ["top", "top"], ["middle", "middle"], ["bottom", "bottom"]], e.position || "auto")}</div>
      <div class="sec"><span class="mono">Size</span>${seg("size", SIZES, e.size || "s")}</div>
      ${toggle("One word at a time", "one_word", !!e.one_word)}${toggle("Reveal word by word", "reveal", !!e.reveal)}
      <div class="sec"><span class="mono">Animation</span><div class="grid4">${ANIMS.map(([v, l]) => `<button class="opt ${e.anim === v ? "on" : ""}" data-k="anim" data-v="${v}" style="font-size:11.5px">${l}</button>`).join("")}</div></div>
      <div class="sec"><span class="mono">Font</span><select data-sel="font"><option value="">Current</option>${OPTS.fonts.map((f) => `<option value="${f.id}" ${e.font === f.id ? "selected" : ""}>${esc(f.label)}</option>`).join("")}</select></div>
      <div class="sec"><div class="row" style="margin:0 0 6px"><span class="mono">Edit the words (${words.length} heard)</span></div>
        <div class="muted small" style="margin-bottom:8px">Click a time to jump there, then fix only the lines that are wrong. Everything else keeps its timing. Changes show in the preview.</div>
        ${words.length || (e.adds || []).length ? "" : `<div class="warn small">No speech was found in this clip. Try “Listen again”, or add the lines yourself.</div>`}
        <div class="lines" id="edLines">${linesHtml()}</div>
        <div style="display:flex;gap:8px;margin-top:8px"><button class="ghost small" data-addline style="flex:1">${icon("plus")} Add a line here</button>
          <button class="ghost small" data-relisten style="flex:1">${icon("ear")} Listen again</button></div></div>`;
    },
    hook() {
      const h = hk(), on = h.on !== false, txt = h.text ?? S.data.hook ?? "";
      return `
      ${toggle("Show hook text", "on", on, "data-h")}
      <div class="sec"><span class="mono">Hook text</span><textarea id="edHook" maxlength="120" style="min-height:80px">${esc(txt)}</textarea>
        <div class="muted small" style="margin:4px 0 8px">Shown from the first frame. Short and curious works best. Leave it empty to get the automatic one.</div>
        <div style="display:flex;flex-wrap:wrap;gap:6px">${HOOK_IDEAS.map((t) => `<button class="chipbtn" data-idea="${esc(t)}">${esc(t)}</button>`).join("")}</div></div>
      <div class="sec"><span class="mono">Position</span><div class="muted small" style="margin:0 0 8px">Pick a place, or <b>drag the “hook” box on the video</b> anywhere you like (double-click it to reset).</div><div class="grid3">${[["auto", "auto"], ["top", "top"], ["cam", "under cam"], ["middle", "middle"], ["bottom", "bottom"]].map(([v, l]) =>
        `<button class="opt ${(h.pos || "auto") === v ? "on" : ""}" data-hk="pos" data-v="${v}">${l}</button>`).join("")}</div></div>
      <div class="sec"><span class="mono">Look</span><div class="grid3">${[["classic", "Classic"], ["box", "White box"], ["yellow", "Yellow"]].map(([v, l]) =>
        `<button class="opt ${(h.look || "classic") === v ? "on" : ""}" data-hk="look" data-v="${v}">${l}</button>`).join("")}</div></div>
      <div class="sec"><div class="row" style="margin:0 0 4px"><span class="mono">On screen for</span><span class="mono" id="hsecV">${h.seconds ?? 3.2} s</span></div>
        <input type="range" min="1" max="8" step="0.2" value="${h.seconds ?? 3.2}" data-hr="seconds"></div>
      <div class="sec"><div class="row" style="margin:0 0 4px"><span class="mono">Size</span><span class="mono" id="hsizeV">${Math.round((h.size ?? 1) * 100)}%</span></div>
        <input type="range" min="0.6" max="1.8" step="0.05" value="${h.size ?? 1}" data-hr="size"></div>`;
    },
    reframe() {
      const e = S.edit;
      return `<div class="hint">The streamer cam and the game are found again and the clip is rebuilt with your choice.</div>
      <div class="sec"><span class="mono">Layout</span><div style="display:grid;gap:8px">${LAYOUTS.map(([v, l, d]) =>
        `<button class="opt tall ${(e.layout || "auto") === v ? "on" : ""}" data-k="layout" data-v="${v}">${l}<small>${d}</small></button>`).join("")}</div></div>
      <div class="sec"><span class="mono">Where is the streamer cam on the stream?</span>
        <button class="opt ${(e.cam || "auto") === "auto" ? "on" : ""}" data-k="cam" data-v="auto" style="width:150px;margin-bottom:6px">find it for me</button>
        <div class="camgrid">${CAMS.map(([v, l]) => `<button class="opt ${e.cam === v ? "on" : ""}" data-k="cam" data-v="${v}" style="font-size:18px">${l}</button>`).join("")}</div></div>
      <div class="sec"><span class="mono">Opening effect</span><select data-sel="intro"><option value="">Current</option>${OPTS.intros.map((i) => `<option value="${i.id}" ${e.intro === i.id ? "selected" : ""}>${esc(i.id)}</option>`).join("")}</select></div>`;
    },
    clip() {
      const e = S.edit, t = e.trim || {}, [s, en] = windowNow();
      return `<div class="sec"><span class="mono">Trim</span>
        <div class="row" style="margin:6px 0 2px"><span class="small muted" style="flex:1">Start</span><span class="stat" id="tsV">${(t.start || 0) > 0 ? "+" : ""}${t.start || 0} s</span></div>
        <input type="range" min="-30" max="30" step="0.5" value="${t.start || 0}" data-tr="start">
        <div class="row" style="margin:10px 0 2px"><span class="small muted" style="flex:1">End</span><span class="stat" id="teV">${(t.end || 0) > 0 ? "+" : ""}${t.end || 0} s</span></div>
        <input type="range" min="-30" max="30" step="0.5" value="${t.end || 0}" data-tr="end">
        <div class="muted small" style="margin-top:8px">Left = earlier, right = later. The clip runs ${fmt(s)} → ${fmt(en)} of the source video (${Math.round(en - s)} s). Pull the end later if the action was cut early.</div></div>
      ${toggle("Smart zoom", "zoom", e.zoom !== false)}${toggle("Sound effects", "sfx", e.sfx !== false)}${toggle("Audio cleanup", "cleanup", e.cleanup !== false)}`;
    },
  };

  // ---- effects tab: sounds, picture effects, frame
  const playhead = () => { const v = $("edVideo"); return Math.max(0, Math.round((v && v.currentTime || 0) * 10) / 10); };
  const hear = (kind) => { try { const a = new Audio(`/api/sfx/${kind}.wav`); a.volume = 0.8; a.play(); } catch (e) {} };
  function fxClick(t) {
    if (t.dataset.hear) return hear(t.dataset.hear === "sel" ? $("sfxKind").value : t.dataset.hear), true;
    if (t.hasAttribute("data-sfxadd")) { (S.edit.sfx_add = S.edit.sfx_add || []).push({t: playhead(), kind: $("sfxKind").value, vol: 0.8}); hear($("sfxKind").value); draw(); mark(); return true; }
    if (t.hasAttribute("data-fxadd")) { const a = playhead(); (S.edit.fx = S.edit.fx || []).push({t0: a, t1: Math.round((a + +$("fxLen").value) * 10) / 10, kind: $("fxKind").value}); draw(); mark(); return true; }
    if (t.dataset.del) { const [k, i] = t.dataset.del.split(":"); S.edit[k].splice(+i, 1); if (!S.edit[k].length) delete S.edit[k]; draw(); mark(); return true; }
    if (t.dataset.fs) { const fr = S.edit.frame || {color: "#ffffff", size: "medium"}; if (t.dataset.fs === "none") delete S.edit.frame; else S.edit.frame = {...fr, style: t.dataset.fs}; draw(); mark(); return true; }
    if (t.dataset.fcol) { S.edit.frame = {...S.edit.frame, color: t.dataset.fcol}; draw(); mark(); return true; }
    if (t.dataset.fsize) { S.edit.frame = {...S.edit.frame, size: t.dataset.fsize}; draw(); mark(); return true; }
    return false;
  }
  function fxInput(t) {
    if (t.dataset.sa) { const [i, k] = t.dataset.sa.split(":"); S.edit.sfx_add[+i][k] = k === "vol" ? +t.value / 100 : Math.max(0, +t.value); mark(); return true; }
    if (t.dataset.fxr) { const [i, k] = t.dataset.fxr.split(":"); S.edit.fx[+i][k] = Math.max(0, +t.value); mark(); return true; }
    if (t.hasAttribute("data-fcolor")) { S.edit.frame = {...S.edit.frame, color: t.value}; mark(); return true; }
    return false;
  }

  // ---- events
  function mark() { S.dirty = true; buttons(); stat(); if ($("edAuto").checked) { clearTimeout(S.t); S.t = setTimeout(runDraft, 1000); S.timers.push(S.t); } }
  function setKey(k, v) {
    if (v === "" || v === undefined) delete S.edit[k]; else S.edit[k] = v;
  }
  function setHook(k, v) { S.edit.hook = {...(S.edit.hook || {}), [k]: v}; }

  function onClick(e) {
    const lk = e.target.closest("[data-resetcap-link]"); if (lk) { e.preventDefault(); return resetPos("cap"); }
    const t = e.target.closest("button"); if (!t) return;
    if (fxClick(t)) return;
    if (t.dataset.x !== undefined) return close();
    if (t.dataset.tab) { S.tab = t.dataset.tab; return draw(); }
    if (t.dataset.show) return show(t.dataset.show);
    if (t.hasAttribute("data-reset")) { S.edit = clone(S.saved); S.dirty = false; S.textOpen = false; clearTimeout(S.t); show("current"); return draw(); }
    if (t.hasAttribute("data-preview")) return runDraft();
    if (t.hasAttribute("data-apply")) return apply();
    if (t.dataset.k !== undefined) {
      if (t.dataset.k === "position") delete S.edit.cap_pos;          // a chosen place replaces a dragged one
      let v = t.dataset.v;
      if (v === "true" || v === "false") v = v === "true";
      setKey(t.dataset.k, v); draw(); return mark();
    }
    if (t.dataset.hk) { if (t.dataset.hk === "pos" && S.edit.hook) { delete S.edit.hook.x; delete S.edit.hook.y; } setHook(t.dataset.hk, t.dataset.v); draw(); return mark(); }
    if (t.dataset.t) {
      const k = t.dataset.t;
      if (k === "one_word" || k === "reveal") { if (S.edit[k]) delete S.edit[k]; else S.edit[k] = true; }
      else S.edit[k] = S.edit[k] === false;          // these are on unless switched off
      draw(); return mark();
    }
    if (t.dataset.h) { const on = hk().on !== false; setHook("on", !on); draw(); return mark(); }
    if (t.dataset.idea) { setHook("text", t.dataset.idea); setHook("on", true); draw(); return mark(); }
    if (t.dataset.style) {
      S.edit.style = t.dataset.style;
      ["look", "anim", "font", "size", "position", "uppercase", "one_word", "reveal", "inactive", "cap_pos", "intro", "bg_glow"].forEach((k) => delete S.edit[k]);
      draw(); return mark();
    }
    if (t.hasAttribute("data-prefresh")) { S.presets = null; S.presetsBusy = false; draw(); return loadPresets(true); }
    if (t.hasAttribute("data-resetcap")) return resetPos("cap");
    if (t.hasAttribute("data-resethook")) return resetPos("hook");
    if (t.hasAttribute("data-relisten")) return relisten();
    if (t.dataset.seek !== undefined) { const v = $("edVideo"); v.currentTime = +t.dataset.seek; v.play().catch(() => {}); return; }
    if (t.hasAttribute("data-revert")) { S.edit.fixes = (S.edit.fixes || []).filter((f) => !(near(f.t0, +t.dataset.t0) && near(f.t1, +t.dataset.t1))); if (!S.edit.fixes.length) delete S.edit.fixes; draw(); return mark(); }
    if (t.dataset.deladd !== undefined) { S.edit.adds.splice(+t.dataset.deladd, 1); if (!S.edit.adds.length) delete S.edit.adds; draw(); return mark(); }
    if (t.hasAttribute("data-addline")) {
      const v = $("edVideo"), t0 = Math.max(0, v.currentTime || 0), t1 = Math.min(t0 + 2.5, v.duration || t0 + 2.5);
      S.edit.adds = [...(S.edit.adds || []), {t0: +t0.toFixed(2), t1: +t1.toFixed(2), text: ""}];
      draw(); const ins = [...document.querySelectorAll("#edLines .lineIn")].find((i) => i.dataset.add === String(S.edit.adds.length - 1)); if (ins) ins.focus(); return;
    }
    if (t.hasAttribute("data-resettext")) { delete S.edit.text; S.textOpen = true; draw(); return mark(); }
  }
  function onInput(e) {
    const t = e.target;
    if (fxInput(t)) return;
    if (t.dataset.r === "bg_glow") { setKey("bg_glow", +t.value > 0 ? +t.value : undefined); $("bg_glowV").textContent = +t.value > 0 ? t.value + "%" : "off"; return mark(); }
    if (t.dataset.r) { setKey(t.dataset.r, +t.value >= 100 ? undefined : +t.value); $("inactiveV").textContent = t.value + "%"; return mark(); }
    if (t.dataset.hr) { setHook(t.dataset.hr, +t.value); $(t.dataset.hr === "seconds" ? "hsecV" : "hsizeV").textContent = t.dataset.hr === "seconds" ? t.value + " s" : Math.round(t.value * 100) + "%"; return mark(); }
    if (t.dataset.tr) {
      S.edit.trim = {...(S.edit.trim || {}), [t.dataset.tr]: +t.value};
      $(t.dataset.tr === "start" ? "tsV" : "teV").textContent = (+t.value > 0 ? "+" : "") + t.value + " s"; return mark();
    }
    if (t.classList.contains("lineIn")) {
      if (t.dataset.add !== undefined) S.edit.adds[+t.dataset.add].text = t.value;
      else {
        const v = t.value.replace(/\s+/g, " ").trim(), t0 = +t.dataset.t0, t1 = +t.dataset.t1;
        let fx = (S.edit.fixes || []).filter((f) => !(near(f.t0, t0) && near(f.t1, t1)));
        if (v !== t.dataset.orig) fx.push({t0, t1, text: v});
        if (fx.length) S.edit.fixes = fx; else delete S.edit.fixes;
        t.closest(".line").classList.toggle("fixed", v !== t.dataset.orig);
      }
      return mark();
    }
    if (t.id === "edHook") { setHook("text", t.value); return mark(); }
  }
  async function onChange(e) {
    const t = e.target;
    if (t.dataset.sel) { setKey(t.dataset.sel, t.value); return mark(); }
    if (t.dataset.tr) {                    // the words of the clip change with the trim: load them again (unless you typed your own)
      const tr = S.edit.trim || {};
      const d = await J(await fetch(`/api/jobs/${S.jobId}/clips/${S.mid}/editor?trim_start=${tr.start || 0}&trim_end=${tr.end || 0}`));
      if (S && d.words) { S.wo = d.words; if (S.tab === "subs") draw(); }
    }
  }
  async function relisten() {
    const tr = S.edit.trim || {};
    overlay("Listening to the clip again… this can take a minute.");
    try {
      const r = await fetch(`/api/jobs/${S.jobId}/clips/${S.mid}/retranscribe?trim_start=${tr.start || 0}&trim_end=${tr.end || 0}`, {method: "POST"});
      const d = await J(r);
      if (!r.ok) throw new Error(d.detail || "failed");
      overlay("");
      if (!d.words.length) return toast("Still no speech found here. You can type the words yourself.");
      S.wo = d.words; delete S.edit.text; delete S.edit.fixes; S.edit.captions = true; draw(); toast(`Found ${d.words.length} words`); mark();
    } catch (e) { overlay(""); toast("Could not listen again: " + e.message); }
  }
  async function loadPresets(refresh) {
    if (S.presetsBusy) return;
    S.presetsBusy = true;
    const hook = (S.edit.hook || {}).text ?? S.data.hook ?? "";
    const r = await fetch(`/api/jobs/${S.jobId}/clips/${S.mid}/preset-previews?refresh=${refresh ? "true" : "false"}&hook=${encodeURIComponent(hook)}`, {method: "POST"});
    if (!r.ok) { S.presetsBusy = false; return; }
    S.presets = await J(r);
    const tick = async () => {
      if (!S) return;
      const d = await J(await fetch(`/api/jobs/${S.jobId}/clips/${S.mid}/preset-previews`));
      const grew = Object.keys(d.items || {}).length !== Object.keys((S.presets || {}).items || {}).length;
      S.presets = d;
      if (S.tab === "style" && (grew || d.status !== "rendering")) { const pane = $("edPane"), y = pane.scrollTop; pane.innerHTML = PANES.style(); pane.scrollTop = y; }
      if (d.status === "rendering") return S.timers.push(setTimeout(tick, 1200));
      S.presetsBusy = false;
    };
    if (S.presets.status === "rendering") tick(); else { S.presetsBusy = false; if (S.tab === "style") $("edPane").innerHTML = PANES.style(); }
  }

  // ---- drag the subtitles / hook anywhere on the video
  const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
  function drawDrag() {
    const box = $("edDrag"); if (!box) return;
    if (S.tab !== "subs" && S.tab !== "hook") { box.innerHTML = ""; return; }
    const cap = S.edit.cap_pos || S.data.defaults.cap, h = S.edit.hook || {}, hk = h.x != null ? {x: h.x, y: h.y} : S.data.defaults.hook;
    box.innerHTML = `<div class="dragbox cap ${S.tab === "subs" ? "" : "dim"}" data-drag="cap" style="left:${cap.x * 100}%;top:${cap.y * 100}%" title="Drag: the centre of the subtitles goes exactly here. Double-click to reset.">⠿ subtitles centre</div>
      ${h.on === false ? "" : `<div class="dragbox hook ${S.tab === "hook" ? "" : "dim"}" data-drag="hook" style="left:${hk.x * 100}%;top:${hk.y * 100}%" title="Drag: the centre of the hook goes exactly here. Double-click to reset.">⠿ hook centre</div>`}`;
    box.querySelectorAll(".dragbox").forEach((b) => { b.addEventListener("pointerdown", (e) => startDrag(e, b)); b.addEventListener("dblclick", () => resetPos(b.dataset.drag)); });
  }
  function resetPos(which) {
    if (which === "cap") delete S.edit.cap_pos; else if (S.edit.hook) { delete S.edit.hook.x; delete S.edit.hook.y; }
    draw(); mark();
  }
  function startDrag(e, b) {
    e.preventDefault(); e.stopPropagation();
    const r = b.parentElement.getBoundingClientRect(); let p = null;
    b.setPointerCapture(e.pointerId);
    const move = (ev) => {
      p = {x: clamp((ev.clientX - r.left) / r.width, 0.05, 0.95), y: clamp((ev.clientY - r.top) / r.height, 0.04, 0.96)};
      if (Math.abs(p.x - 0.5) < 0.03) p.x = 0.5;
      b.parentElement.classList.add("moving"); b.parentElement.style.setProperty("--gx", p.x * 100 + "%"); b.parentElement.style.setProperty("--gy", p.y * 100 + "%");
      b.style.left = p.x * 100 + "%"; b.style.top = p.y * 100 + "%";
    };
    const up = () => {
      b.removeEventListener("pointermove", move); b.removeEventListener("pointerup", up); b.removeEventListener("pointercancel", up);
      b.parentElement.classList.remove("moving");
      if (!p) return;
      p = {x: +p.x.toFixed(3), y: +p.y.toFixed(3)};
      if (b.dataset.drag === "cap") { S.edit.cap_pos = p; delete S.edit.position; }
      else { S.edit.hook = {...(S.edit.hook || {}), x: p.x, y: p.y}; delete S.edit.hook.pos; }
      mark();
    };
    b.addEventListener("pointermove", move); b.addEventListener("pointerup", up); b.addEventListener("pointercancel", up);
  }
  function show(which) {
    if (which === "draft" && !(S.data.draft && S.data.draft.status === "done")) return;
    S.showing = which;
    $("edVideo").src = which === "draft" ? `/api/jobs/${S.jobId}/clips/${S.mid}/draft.mp4?v=${S.data.draft.version}` : url(S.data.url, S.jobId, S.mid);
    $("edVideo").play().catch(() => {});
    S.el.querySelectorAll("#edSeg button").forEach((b) => b.classList.toggle("on", b.dataset.show === which));
  }

  // ---- draft preview (small, fast) and the real export
  const post = (body) => fetch(`/api/jobs/${S.jobId}/clips/${S.mid}/edit`, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
  async function runDraft() {
    if (!S || S.applying) return;
    if (S.draftBusy) { S.pending = true; return; }
    S.draftBusy = true; overlay("Rendering a preview…");
    const r = await post({edit: S.edit, draft: true});
    if (!r.ok) { S.draftBusy = false; overlay(""); return toast((await J(r)).detail || "Preview failed"); }
    watchDraft();
  }
  function watchDraft() {
    if (!S) return;
    S.draftBusy = true; overlay("Rendering a preview…");
    const tick = async () => {
      if (!S) return;
      const st = await J(await fetch(`/api/jobs/${S.jobId}/clips/${S.mid}/editor/status`));
      const d = st.draft || {};
      if (d.status === "rendering") return S.timers.push(setTimeout(tick, 800));
      S.draftBusy = false; overlay("");
      if (d.status === "error") toast("Preview failed: " + (d.error || ""));
      if (d.status === "done") { S.data.draft = d; $("edSeg").querySelector('[data-show="draft"]').disabled = false; show("draft"); }
      if (S.pending) { S.pending = false; runDraft(); }
    };
    tick();
  }
  async function apply() {
    if (S.applying) return;
    S.applying = true; buttons(); overlay("Exporting your clip… this can take a minute.");
    const r = await post({edit: S.edit, draft: false});
    if (!r.ok) { S.applying = false; overlay(""); buttons(); return toast((await J(r)).detail || "Could not start the export"); }
    S.data.editing = true; ping(); watchApply();
  }
  const ping = () => document.dispatchEvent(new CustomEvent("clip-edit", {detail: {jobId: S.jobId, mid: S.mid}}));
  function watchApply() {
    const jobId = S.jobId, mid = S.mid;
    const tick = async () => {
      const st = await J(await fetch(`/api/jobs/${jobId}/clips/${mid}/editor/status`));
      if (st.editing) return setTimeout(tick, 1200);
      if (st.edit_error) { toast("Export failed, your old clip is kept: " + st.edit_error); }
      else {
        bust[jobId + "/" + mid] = Date.now();
        document.querySelectorAll(`video[data-job="${jobId}"][data-mid="${mid}"]`).forEach((v) => { v.src = url(st.url.split("?")[0], jobId, mid); });
        toast("Clip updated");
      }
      document.dispatchEvent(new CustomEvent("clip-edit", {detail: {jobId, mid}}));
      if (S && S.jobId === jobId && S.mid === mid) {
        S.applying = false; S.data.editing = false;
        if (!st.edit_error) { S.saved = clone(S.edit); S.dirty = false; S.data.url = st.url; S.data.original = S.data.original; overlay(""); show("current"); }
        else overlay("");
        buttons();
      }
    };
    setTimeout(tick, 900);
  }

  window.Editor = {open, close};
  window.ClipCard = {html: card, sync, toast, confirm: confirmBox, url};
})();
