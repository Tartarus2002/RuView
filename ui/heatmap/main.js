/**
 * RuView — Multistatic Presence Heatmap
 *
 * Reads the live `signal_field` (20×20 grid) from the sensing-server WebSocket
 * and renders an interpolated top-down view. No pose synthesis — this shows
 * exactly what the 6-node CSI mesh actually produces.
 */

const canvas = document.getElementById('floor-canvas');
const ctx = canvas.getContext('2d');

const ovPresence = document.getElementById('ov-presence');
const ovConf     = document.getElementById('ov-conf');
const ovMotion   = document.getElementById('ov-motion');
const ovBreath   = document.getElementById('ov-breath');
const ovSource   = document.getElementById('ov-source');

const statRssi    = document.getElementById('stat-rssi');
const statVar     = document.getElementById('stat-var');
const statMotion  = document.getElementById('stat-motion');
const statBreath  = document.getElementById('stat-breath');
const statFreq    = document.getElementById('stat-freq');
const statPersons = document.getElementById('stat-persons');

const meshCount = document.getElementById('mesh-count');
const meshList  = document.getElementById('mesh-list');

const statusDot   = document.getElementById('status-dot');
const statusLabel = document.getElementById('status-label');
const tickDisplay = document.getElementById('tick-display');

const wsUrlInput   = document.getElementById('ws-url');
const connectBtn   = document.getElementById('connect-ws-btn');

let latestUpdate = null;
let ws = null;
let lastWsMessageTime = 0;

const PER_NODE_WINDOW = 24;
const perNodeHistory = {};
const perNodeActivity = {};
let activitySmoothed = {};

// Reusable offscreen canvas — avoid allocating a new one every frame.
const offCanvas = document.createElement('canvas');
const offCtx = offCanvas.getContext('2d');

const NODE_LAYOUT = {
  1: { x: 0.10, y: 0.50, label: 'Living rm (far)' },
  3: { x: 0.50, y: 0.82, label: 'Couch (LD2410)' },
  4: { x: 0.85, y: 0.22, label: 'Kitchen' },
  5: { x: 0.85, y: 0.78, label: 'Dining' },
  6: { x: 0.15, y: 0.20, label: 'Entry' },
  7: { x: 0.50, y: 0.18, label: 'Hallway' },
};

function resize() {
  const rect = canvas.parentElement.getBoundingClientRect();
  canvas.width = Math.floor(rect.width);
  canvas.height = Math.floor(rect.height);
}
window.addEventListener('resize', resize);
resize();

function colorMap(v) {
  v = Math.max(0, Math.min(1, v));
  if (v < 0.33) {
    const t = v / 0.33;
    return [Math.round(0 + t * 10), Math.round(26 + t * 140), Math.round(51 + t * 71)];
  }
  if (v < 0.66) {
    const t = (v - 0.33) / 0.33;
    return [Math.round(10 + t * 245), Math.round(166 + t * 45), Math.round(122 - t * 48)];
  }
  const t = (v - 0.66) / 0.34;
  return [255, Math.round(211 - t * 131), Math.round(74 - t * 24)];
}

/**
 * Track per-node activity (RSSI variance + amplitude variance) over a sliding window.
 * This is the real signal driving the heatmap — the server's signal_field collapses
 * to flat when the edge-vitals path runs (N3 with LD2410 doesn't supply subcarrier
 * variances), so we derive spatial activity from each node's temporal behavior.
 */
function updatePerNodeActivity(update) {
  if (!update || !Array.isArray(update.nodes)) return;
  const now = Date.now();

  for (const n of update.nodes) {
    if (n.node_id == null) continue;
    if (!perNodeHistory[n.node_id]) {
      perNodeHistory[n.node_id] = { rssi: [], ampMean: [], lastSeen: now };
    }
    const h = perNodeHistory[n.node_id];
    h.lastSeen = now;

    if (typeof n.rssi_dbm === 'number') {
      h.rssi.push(n.rssi_dbm);
      if (h.rssi.length > PER_NODE_WINDOW) h.rssi.shift();
    }
    if (Array.isArray(n.amplitude) && n.amplitude.length > 0) {
      let sum = 0;
      for (let i = 0; i < n.amplitude.length; i++) sum += n.amplitude[i];
      h.ampMean.push(sum / n.amplitude.length);
      if (h.ampMean.length > PER_NODE_WINDOW) h.ampMean.shift();
    }

    const rssiVar = variance(h.rssi);
    const ampVar = variance(h.ampMean);
    const raw = Math.min(1, rssiVar / 4 + ampVar / 8);

    const prev = activitySmoothed[n.node_id] || 0;
    activitySmoothed[n.node_id] = prev * 0.7 + raw * 0.3;
    perNodeActivity[n.node_id] = activitySmoothed[n.node_id];
  }
}

function variance(arr) {
  if (!arr || arr.length < 2) return 0;
  let m = 0;
  for (const v of arr) m += v;
  m /= arr.length;
  let s = 0;
  for (const v of arr) s += (v - m) * (v - m);
  return s / arr.length;
}

/**
 * Render a heatmap built from per-node Gaussian blobs centered at each node's
 * floorplan position. Blob radius is fixed (signal reaches ~30% of room width);
 * blob intensity = that node's recent activity. Where two or more nodes light
 * up simultaneously, the field intersection produces a hot spot near you.
 */
function drawNodeBlobHeatmap(w, h, liveNodes, motionLevel, presence) {
  const gridW = 80;
  const gridH = 60;
  if (offCanvas.width !== gridW) offCanvas.width = gridW;
  if (offCanvas.height !== gridH) offCanvas.height = gridH;
  const img = offCtx.createImageData(gridW, gridH);

  const sigma = 0.22;
  const baseline = presence ? 0.05 : 0.02;
  const motionBoost = motionLevel === 'active' ? 1.3 :
                       motionLevel === 'present_moving' ? 1.15 :
                       motionLevel === 'present_still' ? 0.85 : 0.6;

  for (let py = 0; py < gridH; py++) {
    for (let px = 0; px < gridW; px++) {
      const fx = px / gridW;
      const fy = py / gridH;

      let v = baseline;
      for (const n of liveNodes) {
        const layout = NODE_LAYOUT[n.node_id] || { x: 0.5, y: 0.5 };
        const act = (perNodeActivity[n.node_id] || 0) * motionBoost;
        if (act < 0.01) continue;
        const dx = fx - layout.x;
        const dy = fy - layout.y;
        const d2 = dx * dx + dy * dy;
        v += act * Math.exp(-d2 / (2 * sigma * sigma));
      }

      const intensity = Math.min(1, v);
      const [r, g, b] = colorMap(intensity);
      const di = (py * gridW + px) * 4;
      img.data[di] = r;
      img.data[di + 1] = g;
      img.data[di + 2] = b;
      img.data[di + 3] = 230;
    }
  }
  offCtx.putImageData(img, 0, 0);

  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.fillStyle = '#04070b';
  ctx.fillRect(0, 0, w, h);
  ctx.drawImage(offCanvas, 0, 0, w, h);
  drawGridOverlay(w, h);
}

function drawGridOverlay(w, h) {
  ctx.strokeStyle = 'rgba(255,255,255,0.06)';
  ctx.lineWidth = 1;
  for (let i = 1; i < 5; i++) {
    const x = (w / 5) * i;
    ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke();
    const y = (h / 5) * i;
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke();
  }
  ctx.strokeStyle = 'rgba(255,255,255,0.2)';
  ctx.strokeRect(2, 2, w - 4, h - 4);
}

function drawNodes(liveNodes, w, h) {
  for (const n of liveNodes) {
    const layout = NODE_LAYOUT[n.node_id] || { x: 0.5, y: 0.5, label: `N${n.node_id}` };
    const px = layout.x * w;
    const py = layout.y * h;
    const fresh = n.ageMs < 2000;
    const rssi = n.rssi || 0;
    const strength = rssi > -50 ? 1 : rssi > -65 ? 0.7 : rssi > -80 ? 0.4 : 0.2;

    if (fresh) {
      const grad = ctx.createRadialGradient(px, py, 4, px, py, 28);
      grad.addColorStop(0, `rgba(0,255,170,${0.45 * strength})`);
      grad.addColorStop(1, 'rgba(0,255,170,0)');
      ctx.fillStyle = grad;
      ctx.beginPath(); ctx.arc(px, py, 28, 0, Math.PI * 2); ctx.fill();
    }
    ctx.fillStyle = fresh ? '#00ffaa' : '#888';
    ctx.beginPath(); ctx.arc(px, py, 6, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = '#000'; ctx.lineWidth = 2; ctx.stroke();

    ctx.fillStyle = '#fff';
    ctx.font = 'bold 11px JetBrains Mono, monospace';
    ctx.textAlign = 'center';
    ctx.fillText(`N${n.node_id}`, px, py - 12);

    // Room label (e.g. "Kitchen", "Entry")
    ctx.font = '9px JetBrains Mono, monospace';
    ctx.fillStyle = 'rgba(255,255,255,0.55)';
    ctx.fillText(layout.label || '', px, py - 24);

    // RSSI below the dot
    ctx.fillStyle = '#bbb';
    ctx.fillText(`${Math.round(rssi)} dBm`, px, py + 22);
  }
}

/** Draw data freshness & source badge in the bottom-right corner. */
function drawFreshnessBadge(w, h, source) {
  const age = lastWsMessageTime > 0 ? ((Date.now() - lastWsMessageTime) / 1000) : -1;
  let label, color;
  if (age < 0) {
    label = 'No data yet';
    color = '#888';
  } else if (age < 2) {
    label = 'Live';
    color = '#00ffaa';
  } else if (age < 10) {
    label = `${age.toFixed(0)}s ago`;
    color = '#ffd34a';
  } else {
    label = `Stale (${age.toFixed(0)}s)`;
    color = '#ff5050';
  }

  const srcLabel = source === 'simulate' ? ' SIM' : source === 'hardware' ? ' HW' : '';
  const text = `${label}${srcLabel}`;

  ctx.font = '10px JetBrains Mono, monospace';
  ctx.textAlign = 'right';
  ctx.fillStyle = 'rgba(0,0,0,0.55)';
  const tw = ctx.measureText(text).width + 16;
  ctx.fillRect(w - tw - 8, h - 28, tw + 4, 20);
  ctx.fillStyle = color;
  ctx.fillText(text, w - 12, h - 14);
}

function render() {
  const w = canvas.width;
  const h = canvas.height;
  if (!latestUpdate) {
    // No data yet — draw empty floor with message
    ctx.fillStyle = '#04070b';
    ctx.fillRect(0, 0, w, h);
    drawGridOverlay(w, h);
    ctx.fillStyle = '#666';
    ctx.font = '13px JetBrains Mono, monospace';
    ctx.textAlign = 'center';
    ctx.fillText('Waiting for CSI data…', w / 2, h / 2);
    drawFreshnessBadge(w, h, 'none');
    return;
  }
  const liveNodes = getLiveNodesFromUpdate(latestUpdate);
  const cls = latestUpdate.classification || {};

  drawNodeBlobHeatmap(w, h, liveNodes, cls.motion_level, cls.presence);
  drawNodes(liveNodes, w, h);
  drawFreshnessBadge(w, h, latestUpdate._source || 'unknown');
}

function getLiveNodesFromUpdate(u) {
  if (!u || !Array.isArray(u.nodes)) return [];
  const now = Date.now();
  return u.nodes.map(n => ({
    node_id: n.node_id,
    rssi: n.rssi_dbm,
    ageMs: now - (u.timestamp ? u.timestamp * 1000 : now),
  }));
}

function updateStats(u) {
  if (!u) return;
  const cls = u.classification || {};
  const f = u.features || {};
  ovPresence.textContent = cls.presence ? 'YES' : 'no';
  ovPresence.style.color = cls.presence ? 'var(--green-glow)' : 'var(--text-label)';
  ovConf.textContent = (cls.confidence != null) ? cls.confidence.toFixed(2) : '--';
  ovMotion.textContent = cls.motion_level || '--';
  const br = u.vital_signs && u.vital_signs.breathing_rate_bpm;
  ovBreath.textContent = br ? `${br.toFixed(1)} bpm` : '--';

  // Data source badge (SIM vs HW)
  const src = u.source || u._source || '';
  if (ovSource) {
    if (src === 'simulate') {
      ovSource.textContent = 'SIMULATED';
      ovSource.style.color = '#ffd34a';
    } else if (src === 'hardware' || src === 'udp') {
      ovSource.textContent = 'LIVE HARDWARE';
      ovSource.style.color = '#00ffaa';
    } else {
      ovSource.textContent = src || '--';
    }
  }

  statRssi.textContent    = f.mean_rssi != null ? `${f.mean_rssi.toFixed(1)} dBm` : '--';
  statVar.textContent     = f.variance != null ? f.variance.toFixed(3) : '--';
  statMotion.textContent  = f.motion_band_power != null ? f.motion_band_power.toFixed(3) : '--';
  statBreath.textContent  = f.breathing_band_power != null ? f.breathing_band_power.toFixed(3) : '--';
  statFreq.textContent    = f.dominant_freq_hz != null ? `${f.dominant_freq_hz.toFixed(2)} Hz` : '--';
  statPersons.textContent = u.estimated_persons != null ? String(u.estimated_persons) : (cls.presence ? '1' : '0');

  if (u.tick != null) tickDisplay.textContent = `tick ${u.tick}`;
}

function updateMeshList(u) {
  const nodes = getLiveNodesFromUpdate(u);
  meshCount.textContent = `(${nodes.length} node${nodes.length === 1 ? '' : 's'})`;
  if (nodes.length === 0) {
    meshList.innerHTML = '<div style="color:#888;font-size:10.5px;padding:8px 4px">No live nodes</div>';
    return;
  }
  meshList.innerHTML = nodes
    .sort((a, b) => a.node_id - b.node_id)
    .map(n => {
      const layout = NODE_LAYOUT[n.node_id] || { label: `Node ${n.node_id}` };
      const r = Math.round(n.rssi || 0);
      const dotColor = r > -60 ? '#00ffaa' : r > -75 ? '#ffd34a' : '#ff7766';
      return `<div class="node-row">
        <span class="nd" style="background:${dotColor}"></span>
        <strong style="min-width:28px">N${n.node_id}</strong>
        <span style="flex:1;color:#aaa">${layout.label}</span>
        <span>${r} dBm</span>
      </div>`;
    }).join('');
}

function connect(url) {
  if (ws) { try { ws.close(); } catch (_) {} ws = null; }
  statusLabel.textContent = 'CONNECTING…';
  statusDot.classList.add('offline');
  try {
    ws = new WebSocket(url);
    ws.onopen = () => {
      statusLabel.textContent = 'LIVE CSI';
      statusDot.classList.remove('offline');
      connectBtn.textContent = '✓ Connected';
      connectBtn.classList.add('active');
    };
    ws.onmessage = (evt) => {
      if (typeof evt.data !== 'string') return;
      try {
        const msg = JSON.parse(evt.data);
        if (msg.type === 'sensing_update') {
          lastWsMessageTime = Date.now();
          msg._source = msg.source || 'unknown';
          latestUpdate = msg;
          updatePerNodeActivity(msg);
          updateStats(msg);
          updateMeshList(msg);
        }
      } catch (_) {}
    };
    ws.onclose = () => {
      statusLabel.textContent = 'OFFLINE';
      statusDot.classList.add('offline');
      connectBtn.textContent = 'Connect';
      connectBtn.classList.remove('active');
      setTimeout(() => connect(url), 2000);
    };
    ws.onerror = () => {};
  } catch (err) {
    console.error('[Heatmap] WS error:', err);
  }
}

// Restore saved WS URL from localStorage (survives reloads / crashes)
const savedUrl = localStorage.getItem('ruview_heatmap_ws');
if (savedUrl) wsUrlInput.value = savedUrl;

connectBtn.addEventListener('click', () => {
  const url = wsUrlInput.value.trim();
  localStorage.setItem('ruview_heatmap_ws', url);
  connect(url);
});
connect(wsUrlInput.value.trim());

function loop() {
  render();
  requestAnimationFrame(loop);
}
requestAnimationFrame(loop);
