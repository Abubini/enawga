"""The embeddable chat widget, served by the API itself at /v1/widget.js."""

WIDGET_JS = r"""
(function () {
  'use strict';

  var script = document.currentScript || document.querySelector('script[data-project-id][src*="widget.js"]');
  if (!script) return;

  var projectId = script.getAttribute('data-project-id');
  var apiKey = script.getAttribute('data-api-key');
  if (!projectId || !apiKey) {
    console.error('[Enawga] Missing data-project-id or data-api-key on the widget script tag.');
    return;
  }
  if (window.__enawgaWidgetLoaded === projectId) return;
  window.__enawgaWidgetLoaded = projectId;

  var apiUrl = (script.getAttribute('data-api-url') || new URL(script.src).origin).replace(/\/+$/, '');
  var title = script.getAttribute('data-title') || 'Chat with us';
  var welcome = script.getAttribute('data-welcome') || 'Hi! How can I help you today?';
  var position = script.getAttribute('data-position') === 'bottom-left' ? 'left' : 'right';
  var THEMES = { indigo: '#4F46E5', blue: '#2563EB', teal: '#0D9488', green: '#16A34A', rose: '#E11D48', slate: '#334155' };
  var color = script.getAttribute('data-color') || script.getAttribute('data-theme') || 'indigo';
  color = THEMES[color] || color;
  if (!/^#[0-9a-fA-F]{3,8}$/.test(color)) color = THEMES.indigo;

  var MAX_CHARS = 2000;
  var HISTORY_LIMIT = 16;
  var STORE_TTL = 24 * 60 * 60 * 1000;
  var storeKey = 'enawga_widget_' + projectId;

  // ---- storage helpers (never throw: storage can be blocked) ----
  function getVisitorId() {
    try {
      var id = localStorage.getItem('enawga_visitor_id');
      if (!id) {
        id = (window.crypto && crypto.randomUUID) ? crypto.randomUUID() : String(Date.now()) + Math.random().toString(36).slice(2);
        localStorage.setItem('enawga_visitor_id', id);
      }
      return id;
    } catch (e) { return 'anon' + Math.random().toString(36).slice(2, 10); }
  }
  var visitorId = getVisitorId();

  function dropFailedTurns(msgs) {
    var out = [];
    msgs.forEach(function (m) {
      var dead = m.role === 'assistant' && (m.failed || !m.content);
      if (dead) { if (out.length && out[out.length - 1].role === 'user') out.pop(); return; }
      out.push(m);
    });
    return out;
  }

  function loadMessages() {
    try {
      var raw = localStorage.getItem(storeKey);
      if (!raw) return [];
      var data = JSON.parse(raw);
      if (!data || !Array.isArray(data.messages) || Date.now() - data.savedAt > STORE_TTL) {
        localStorage.removeItem(storeKey);
        return [];
      }
      return dropFailedTurns(data.messages);
    } catch (e) { return []; }
  }

  function saveMessages() {
    try {
      if (!messages.length) { localStorage.removeItem(storeKey); return; }
      var clean = dropFailedTurns(messages).slice(-60).map(function (m) { return { role: m.role, content: m.content }; });
      localStorage.setItem(storeKey, JSON.stringify({ savedAt: Date.now(), messages: clean }));
    } catch (e) { /* ignore */ }
  }

  var messages = loadMessages();
  var sending = false;

  // ---- UI (Shadow DOM keeps the host page's CSS from breaking the widget) ----
  var host = document.createElement('div');
  host.setAttribute('data-enawga-widget', projectId);
  var shadow = host.attachShadow({ mode: 'open' });

  var css =
    ':host{all:initial}' +
    '*{box-sizing:border-box;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif}' +
    '.launcher{position:fixed;bottom:20px;' + position + ':20px;width:56px;height:56px;border-radius:50%;border:0;cursor:pointer;background:' + color + ';color:#fff;box-shadow:0 6px 20px rgba(0,0,0,.25);display:flex;align-items:center;justify-content:center;z-index:2147483000}' +
    '.launcher:hover{transform:scale(1.05)}' +
    '.panel{position:fixed;bottom:90px;' + position + ':20px;width:380px;max-width:calc(100vw - 24px);height:560px;max-height:calc(100vh - 110px);background:#fff;color:#1f2937;border-radius:16px;box-shadow:0 12px 40px rgba(0,0,0,.28);display:none;flex-direction:column;overflow:hidden;z-index:2147483000}' +
    '.panel.open{display:flex}' +
    '.header{background:' + color + ';color:#fff;padding:14px 16px;display:flex;align-items:center;gap:8px}' +
    '.title{flex:1;font-weight:600;font-size:15px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}' +
    '.hbtn{background:rgba(255,255,255,.18);border:0;color:#fff;border-radius:8px;height:28px;min-width:28px;padding:0 8px;cursor:pointer;font-size:12px}' +
    '.hbtn:hover{background:rgba(255,255,255,.3)}' +
    '.messages{flex:1;overflow-y:auto;padding:16px;display:flex;flex-direction:column;gap:10px;background:#f8fafc}' +
    '.bubble{max-width:85%;padding:10px 13px;border-radius:14px;font-size:14px;line-height:1.45;white-space:pre-wrap;word-wrap:break-word}' +
    '.bot{background:#fff;border:1px solid #e5e7eb;align-self:flex-start;border-bottom-left-radius:4px}' +
    '.me{background:' + color + ';color:#fff;align-self:flex-end;border-bottom-right-radius:4px}' +
    '.err{background:#fef2f2;border:1px solid #fecaca;color:#b91c1c;align-self:flex-start}' +
    '.dots span{display:inline-block;width:6px;height:6px;margin:0 2px;border-radius:50%;background:#9ca3af;animation:b 1.2s infinite}' +
    '.dots span:nth-child(2){animation-delay:.15s}.dots span:nth-child(3){animation-delay:.3s}' +
    '@keyframes b{0%,60%,100%{transform:translateY(0);opacity:.5}30%{transform:translateY(-4px);opacity:1}}' +
    '.composer{display:flex;gap:8px;padding:10px;border-top:1px solid #e5e7eb;background:#fff}' +
    'textarea{flex:1;resize:none;border:1px solid #d1d5db;border-radius:10px;padding:9px 11px;font-size:14px;max-height:96px;outline:none;color:#1f2937;background:#fff}' +
    'textarea:focus{border-color:' + color + '}' +
    '.send{border:0;border-radius:10px;background:' + color + ';color:#fff;padding:0 14px;font-size:14px;cursor:pointer}' +
    '.send:disabled{opacity:.5;cursor:not-allowed}' +
    '.foot{text-align:center;font-size:11px;color:#9ca3af;padding:0 0 8px;background:#fff}' +
    '@media(max-width:480px){.panel{width:calc(100vw - 16px);' + position + ':8px;bottom:84px;height:calc(100vh - 100px)}}';

  var styleEl = document.createElement('style');
  styleEl.textContent = css;
  shadow.appendChild(styleEl);

  function el(tag, cls, text) {
    var node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text != null) node.textContent = text;
    return node;
  }

  var launcher = el('button', 'launcher');
  launcher.setAttribute('aria-label', 'Open chat');
  launcher.innerHTML = '<svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>';

  var panel = el('div', 'panel');
  var header = el('div', 'header');
  var titleEl = el('div', 'title', title);
  var newBtn = el('button', 'hbtn', 'New chat');
  var closeBtn = el('button', 'hbtn', '\u2715');
  closeBtn.setAttribute('aria-label', 'Close chat');
  header.appendChild(titleEl); header.appendChild(newBtn); header.appendChild(closeBtn);

  var list = el('div', 'messages');
  var composer = el('form', 'composer');
  var input = el('textarea');
  input.rows = 1; input.maxLength = MAX_CHARS; input.placeholder = 'Type your question\u2026';
  var sendBtn = el('button', 'send', 'Send');
  sendBtn.type = 'submit';
  composer.appendChild(input); composer.appendChild(sendBtn);
  var foot = el('div', 'foot', 'Powered by Enawga');

  panel.appendChild(header); panel.appendChild(list); panel.appendChild(composer); panel.appendChild(foot);
  shadow.appendChild(launcher); shadow.appendChild(panel);

  function render() {
    list.textContent = '';
    list.appendChild(el('div', 'bubble bot', welcome));
    messages.forEach(function (m, i) {
      if (m.role === 'user') { list.appendChild(el('div', 'bubble me', m.content)); return; }
      if (m.failed) { list.appendChild(el('div', 'bubble err', m.error || 'Something went wrong. Please try again.')); return; }
      if (!m.content && sending && i === messages.length - 1) {
        var d = el('div', 'bubble bot dots');
        d.innerHTML = '<span></span><span></span><span></span>';
        list.appendChild(d); return;
      }
      list.appendChild(el('div', 'bubble bot', m.content));
    });
    list.scrollTop = list.scrollHeight;
    sendBtn.disabled = sending;
  }

  // ---- talking to the API ----
  function friendlyError(e) {
    var msg = e && e.message ? e.message : '';
    if (msg === 'Failed to fetch' || msg === 'Load failed' || msg === 'NetworkError when attempting to fetch resource.') {
      return 'Could not reach the assistant. Please check your connection and try again.';
    }
    return msg || 'Something went wrong. Please try again.';
  }

  async function send(text) {
    text = (text || '').trim();
    if (!text || sending) return;
    var history = dropFailedTurns(messages).slice(-HISTORY_LIMIT).map(function (m) { return { role: m.role, content: m.content }; });
    var reply = { role: 'assistant', content: '' };
    messages.push({ role: 'user', content: text }); messages.push(reply);
    sending = true; render();

    try {
      var res = await fetch(apiUrl + '/v1/chat/' + encodeURIComponent(projectId), {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-API-Key': apiKey },
        body: JSON.stringify({ message: text, session_id: 'w-' + visitorId, history: history })
      });
      if (!res.ok || !res.body) {
        var detail = 'Something went wrong. Please try again.';
        try {
          var j = await res.json();
          if (typeof j.detail === 'string') detail = j.detail;
          else if (Array.isArray(j.detail) && j.detail[0] && j.detail[0].msg) detail = j.detail[0].msg;
        } catch (e) { /* not json */ }
        throw new Error(detail);
      }

      var reader = res.body.getReader();
      var decoder = new TextDecoder();
      var buffer = '';
      var finished = false;
      while (!finished) {
        var chunk = await reader.read();
        if (chunk.done) break;
        buffer += decoder.decode(chunk.value, { stream: true });
        var parts = buffer.split('\n\n');
        buffer = parts.pop();
        for (var p = 0; p < parts.length; p++) {
          var dataLines = [];
          parts[p].split('\n').forEach(function (line) {
            if (line.indexOf('data:') !== 0) return;
            var v = line.slice(5);
            if (v.charAt(0) === ' ') v = v.slice(1);
            dataLines.push(v);
          });
          if (!dataLines.length) continue;
          var payload = dataLines.join('\n');
          if (payload === '[DONE]') { finished = true; break; }
          reply.content += payload;
          render();
        }
      }
      if (!reply.content) { reply.failed = true; reply.error = 'No answer was received. Please try again.'; }
    } catch (e) {
      reply.failed = true;
      reply.error = friendlyError(e);
    }
    sending = false;
    saveMessages();
    render();
  }

  // ---- events ----
  launcher.addEventListener('click', function () {
    panel.classList.toggle('open');
    if (panel.classList.contains('open')) { render(); input.focus(); }
  });
  closeBtn.addEventListener('click', function () { panel.classList.remove('open'); });
  newBtn.addEventListener('click', function () {
    if (sending) return;
    messages = []; saveMessages(); render();
  });
  composer.addEventListener('submit', function (e) {
    e.preventDefault();
    var t = input.value;
    input.value = '';
    send(t);
  });
  input.addEventListener('keydown', function (e) {
    if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); composer.requestSubmit(); }
  });

  function mount() { document.body.appendChild(host); render(); }
  if (document.body) mount(); else document.addEventListener('DOMContentLoaded', mount);
})();
"""