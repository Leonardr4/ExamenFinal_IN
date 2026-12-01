'use strict';

const CLASSES = [
  { id: 'casco', label: 'Casco' },
  { id: 'chaleco', label: 'Chaleco' },
  { id: 'guante', label: 'Guante' },
  { id: 'bota', label: 'Bota' }
];

const BACKGROUNDS = [
  { top: '#f7f9f8', bottom: '#e5ece8', grid: 'rgba(130, 150, 140, 0.08)' },
  { top: '#eef1f4', bottom: '#d8dfe6', grid: 'rgba(90, 110, 130, 0.08)' },
  { top: '#f6f2ea', bottom: '#e7dfd0', grid: 'rgba(140, 120, 90, 0.08)' },
  { top: '#e4e9e6', bottom: '#cdd6d0', grid: 'rgba(70, 90, 80, 0.09)' }
];

const ROWS = 2;
const COLS = 4;
const TOTAL_SLOTS = ROWS * COLS;

// Dimensiones exactas de exportacion del tablero 2x4 (para recortar sin bordes)
const BOARD_LAYOUT = {
  width: 960,
  height: 520,
  padX: 36,
  padY: 36,
  cellW: 210,
  cellH: 210,
  gap: 16
};

const boardState = {
  slots: [],
  selectedSlot: null,
  scenarioId: 'equilibrado',
  scenarioLabel: 'Equilibrado (2 por clase)',
  grayscale: false
};

const singleState = {
  classId: 'casco',
  split: 'train',
  offsetX: 0,
  offsetY: 0,
  scale: 1.0,
  angle: 0,
  variant: 0,
  bgIndex: 0,
  flip: false,
  grayscale: false,
  seed: 101
};

const el = {
  tabBoard: document.getElementById('tabBoard'),
  tabSingle: document.getElementById('tabSingle'),
  panelBoard: document.getElementById('panelBoard'),
  panelSingle: document.getElementById('panelSingle'),

  boardGrid: document.getElementById('boardGrid'),
  boardGrayscale: document.getElementById('boardGrayscale'),
  captureModeBtn: document.getElementById('captureModeBtn'),
  captureExitBtn: document.getElementById('captureExitBtn'),
  boardScenarioLabel: document.getElementById('boardScenarioLabel'),
  selectedSlotBadge: document.getElementById('selectedSlotBadge'),
  selectedSlotInfo: document.getElementById('selectedSlotInfo'),
  boardClassSelect: document.getElementById('boardClassSelect'),
  boardApplySlotBtn: document.getElementById('boardApplySlotBtn'),
  boardVariateSlotBtn: document.getElementById('boardVariateSlotBtn'),
  boardScenarioSelect: document.getElementById('boardScenarioSelect'),
  boardScenarioBtn: document.getElementById('boardScenarioBtn'),
  boardRevarBtn: document.getElementById('boardRevarBtn'),
  boardSummary: document.getElementById('boardSummary'),
  kitAlert: document.getElementById('kitAlert'),
  batchTrainBoards: document.getElementById('batchTrainBoards'),
  batchTestBoards: document.getElementById('batchTestBoards'),
  boardZipBtn: document.getElementById('boardZipBtn'),
  boardDownloadPairBtn: document.getElementById('boardDownloadPairBtn'),
  boardPngBtn: document.getElementById('boardPngBtn'),
  boardJsonBtn: document.getElementById('boardJsonBtn'),
  boardStatus: document.getElementById('boardStatus'),

  singleCanvas: document.getElementById('singleCanvas'),
  grayscalePreview: document.getElementById('grayscalePreview'),
  classSelect: document.getElementById('classSelect'),
  splitSelect: document.getElementById('splitSelect'),
  posXRange: document.getElementById('posXRange'),
  posYRange: document.getElementById('posYRange'),
  scaleRange: document.getElementById('scaleRange'),
  angleRange: document.getElementById('angleRange'),
  posXVal: document.getElementById('posXVal'),
  posYVal: document.getElementById('posYVal'),
  scaleVal: document.getElementById('scaleVal'),
  angleVal: document.getElementById('angleVal'),
  variantSelect: document.getElementById('variantSelect'),
  bgSelect: document.getElementById('bgSelect'),
  flipCheck: document.getElementById('flipCheck'),
  randomizeOneBtn: document.getElementById('randomizeOneBtn'),
  downloadOneBtn: document.getElementById('downloadOneBtn'),
  singleStatus: document.getElementById('singleStatus')
};

function createRng(seed) {
  let t = seed >>> 0;
  return function () {
    t += 0x6d2b79f5;
    let r = Math.imul(t ^ (t >>> 15), 1 | t);
    r ^= r + Math.imul(r ^ (r >>> 7), 61 | r);
    return ((r ^ (r >>> 14)) >>> 0) / 4294967296;
  };
}

function shuffle(items, rng) {
  const arr = items.slice();
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = arr[i];
    arr[i] = arr[j];
    arr[j] = tmp;
  }
  return arr;
}

function drawBackground(ctx, width, height, bgIndex, seed) {
  const palette = BACKGROUNDS[bgIndex % BACKGROUNDS.length];
  const grad = ctx.createLinearGradient(0, 0, width, height);
  grad.addColorStop(0, palette.top);
  grad.addColorStop(1, palette.bottom);
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, width, height);

  const rng = createRng(seed);
  ctx.strokeStyle = palette.grid;
  ctx.lineWidth = 1;
  const step = 24;
  const shift = Math.floor(rng() * 14);
  for (let x = shift; x < width; x += step) {
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, height);
    ctx.stroke();
  }
  for (let y = shift; y < height; y += step) {
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(width, y);
    ctx.stroke();
  }

  ctx.fillStyle = 'rgba(20, 32, 26, 0.08)';
  ctx.beginPath();
  ctx.ellipse(width * 0.5, height * 0.84, width * 0.25, height * 0.04, 0, 0, Math.PI * 2);
  ctx.fill();
}

function drawCasco(ctx, variant) {
  const mainColors = ['#e8a825', '#d97724', '#3d7bb3'][variant % 3];
  const darkColors = ['#9c6b0e', '#8e4510', '#234c70'][variant % 3];

  ctx.fillStyle = mainColors;
  ctx.strokeStyle = '#1d2722';
  ctx.lineWidth = 3.2;
  ctx.beginPath();
  ctx.arc(0, 8, 50, Math.PI, 0, false);
  ctx.lineTo(54, 16);
  ctx.quadraticCurveTo(0, 24, -54, 16);
  ctx.closePath();
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = darkColors;
  ctx.beginPath();
  ctx.moveTo(36, 8);
  ctx.quadraticCurveTo(68, 12, 70, 22);
  ctx.quadraticCurveTo(44, 24, 28, 19);
  ctx.closePath();
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = '#24312b';
  ctx.beginPath();
  ctx.roundRect(-55, 13, 108, 9, 4);
  ctx.fill();

  ctx.fillStyle = darkColors;
  ctx.beginPath();
  ctx.moveTo(-12, -41);
  ctx.quadraticCurveTo(0, -47, 12, -41);
  ctx.lineTo(8, 12);
  ctx.lineTo(-8, 12);
  ctx.closePath();
  ctx.fill();
  ctx.stroke();

  if (variant === 1) {
    ctx.fillStyle = '#e7edf2';
    ctx.strokeStyle = '#1d2722';
    ctx.lineWidth = 2.4;
    ctx.fillRect(35, -14, 16, 14);
    ctx.strokeRect(35, -14, 16, 14);
  } else if (variant === 2) {
    ctx.strokeStyle = '#f9e7b2';
    ctx.lineWidth = 4;
    ctx.beginPath();
    ctx.arc(0, 6, 34, Math.PI * 1.15, Math.PI * 1.85);
    ctx.stroke();
  }
}

function drawChaleco(ctx, variant) {
  const vestColor = ['#e07a1f', '#89b82e', '#d65a24'][variant % 3];
  const stripeColor = '#eef4f7';

  ctx.fillStyle = vestColor;
  ctx.strokeStyle = '#1b2620';
  ctx.lineWidth = 3.2;

  ctx.beginPath();
  ctx.moveTo(-36, -58);
  ctx.lineTo(-14, -58);
  ctx.lineTo(0, -24);
  ctx.lineTo(14, -58);
  ctx.lineTo(36, -58);
  ctx.quadraticCurveTo(32, -26, 48, -12);
  ctx.lineTo(52, 58);
  ctx.lineTo(-52, 58);
  ctx.lineTo(-48, -12);
  ctx.quadraticCurveTo(-32, -26, -36, -58);
  ctx.closePath();
  ctx.fill();
  ctx.stroke();

  ctx.strokeStyle = '#1f2b25';
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.moveTo(0, -24);
  ctx.lineTo(0, 58);
  ctx.stroke();

  ctx.fillStyle = stripeColor;
  ctx.strokeStyle = '#4f626a';
  ctx.lineWidth = 2;
  ctx.fillRect(-49, 10, 98, 12);
  ctx.strokeRect(-49, 10, 98, 12);
  ctx.fillRect(-50, 32, 100, 12);
  ctx.strokeRect(-50, 32, 100, 12);

  ctx.fillRect(-33, -56, 12, 66);
  ctx.strokeRect(-33, -56, 12, 66);
  ctx.fillRect(21, -56, 12, 66);
  ctx.strokeRect(21, -56, 12, 66);

  if (variant === 1) {
    ctx.fillStyle = '#25332d';
    ctx.fillRect(-40, 46, 24, 10);
    ctx.fillRect(16, 46, 24, 10);
  } else if (variant === 2) {
    ctx.strokeStyle = stripeColor;
    ctx.lineWidth = 7;
    ctx.beginPath();
    ctx.moveTo(-26, -24);
    ctx.lineTo(26, 10);
    ctx.moveTo(26, -24);
    ctx.lineTo(-26, 10);
    ctx.stroke();
  }
}

function drawGuante(ctx, variant) {
  const gloveColor = ['#3b6ea5', '#c85a32', '#4c7c59'][variant % 3];
  const cuffColor = '#27343b';

  ctx.fillStyle = gloveColor;
  ctx.strokeStyle = '#18221d';
  ctx.lineWidth = 3;

  ctx.beginPath();
  ctx.moveTo(-26, 42);
  ctx.lineTo(-26, 12);
  ctx.lineTo(-50, -6);
  ctx.quadraticCurveTo(-56, -16, -45, -22);
  ctx.lineTo(-24, -8);
  ctx.lineTo(-25, -52);
  ctx.quadraticCurveTo(-18, -62, -11, -52);
  ctx.lineTo(-10, -18);
  ctx.lineTo(-8, -60);
  ctx.quadraticCurveTo(0, -70, 7, -60);
  ctx.lineTo(7, -18);
  ctx.lineTo(10, -54);
  ctx.quadraticCurveTo(17, -63, 24, -54);
  ctx.lineTo(23, -15);
  ctx.lineTo(28, -39);
  ctx.quadraticCurveTo(35, -47, 41, -38);
  ctx.lineTo(35, 16);
  ctx.lineTo(28, 42);
  ctx.closePath();
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = cuffColor;
  ctx.beginPath();
  ctx.roundRect(-29, 38, 60, 24, 5);
  ctx.fill();
  ctx.stroke();

  ctx.strokeStyle = '#d8e2e6';
  ctx.lineWidth = 2;
  for (let x = -18; x <= 18; x += 9) {
    ctx.beginPath();
    ctx.moveTo(x, 42);
    ctx.lineTo(x, 58);
    ctx.stroke();
  }

  if (variant === 1) {
    ctx.fillStyle = '#2d3a3f';
    ctx.beginPath();
    ctx.roundRect(-16, -4, 34, 28, 8);
    ctx.fill();
  } else if (variant === 2) {
    ctx.strokeStyle = '#e8f0f2';
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(-18, 28);
    ctx.lineTo(20, 28);
    ctx.stroke();
  }
}

function drawBota(ctx, variant) {
  const bootColor = ['#6b4528', '#2f3a40', '#8b5a2b'][variant % 3];
  const soleColor = '#1c2321';

  ctx.fillStyle = bootColor;
  ctx.strokeStyle = '#141b18';
  ctx.lineWidth = 3.2;

  ctx.beginPath();
  ctx.moveTo(-42, -56);
  ctx.lineTo(-4, -56);
  ctx.lineTo(-2, -6);
  ctx.quadraticCurveTo(12, 8, 46, 16);
  ctx.quadraticCurveTo(60, 22, 58, 42);
  ctx.lineTo(-46, 42);
  ctx.lineTo(-42, -56);
  ctx.closePath();
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = soleColor;
  ctx.beginPath();
  ctx.moveTo(-48, 42);
  ctx.lineTo(60, 42);
  ctx.lineTo(58, 56);
  ctx.lineTo(14, 56);
  ctx.lineTo(10, 51);
  ctx.lineTo(-10, 51);
  ctx.lineTo(-14, 56);
  ctx.lineTo(-48, 56);
  ctx.closePath();
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = '#53625d';
  for (let x = -42; x <= 48; x += 12) {
    ctx.fillRect(x, 53, 6, 4);
  }

  ctx.fillStyle = '#363d40';
  ctx.beginPath();
  ctx.moveTo(28, 13);
  ctx.quadraticCurveTo(56, 18, 58, 42);
  ctx.lineTo(28, 42);
  ctx.closePath();
  ctx.fill();
  ctx.stroke();

  if (variant === 0 || variant === 2) {
    ctx.strokeStyle = '#e8dfd1';
    ctx.lineWidth = 2.6;
    for (let y = -36; y <= -4; y += 10) {
      ctx.beginPath();
      ctx.moveTo(-14, y);
      ctx.lineTo(-2, y + 3);
      ctx.stroke();
    }
  }
  if (variant === 1) {
    ctx.fillStyle = '#cbd5d8';
    ctx.fillRect(-38, -42, 30, 8);
    ctx.strokeRect(-38, -42, 30, 8);
  }
}

function drawClassShape(ctx, classId, variant) {
  if (classId === 'casco') drawCasco(ctx, variant);
  else if (classId === 'chaleco') drawChaleco(ctx, variant);
  else if (classId === 'guante') drawGuante(ctx, variant);
  else if (classId === 'bota') drawBota(ctx, variant);
}

function renderObjectIntoCell(ctx, cellSize, params) {
  const { classId, offsetX, offsetY, scale, angle, variant, bgIndex, flip, seed } = params;
  ctx.save();
  drawBackground(ctx, cellSize, cellSize, bgIndex, seed);

  if (classId === 'empty') {
    ctx.strokeStyle = 'rgba(70, 90, 80, 0.25)';
    ctx.setLineDash([6, 6]);
    ctx.lineWidth = 2;
    ctx.strokeRect(24, 24, cellSize - 48, cellSize - 48);
    ctx.restore();
    return;
  }

  ctx.translate(cellSize / 2 + offsetX, cellSize / 2 + offsetY);
  ctx.rotate((angle * Math.PI) / 180);
  const ratio = (cellSize / 240) * scale;
  ctx.scale(flip ? -ratio : ratio, ratio);

  drawClassShape(ctx, classId, variant);
  ctx.restore();
}

function applyGrayscaleFilter(ctx, width, height) {
  const img = ctx.getImageData(0, 0, width, height);
  const d = img.data;
  for (let i = 0; i < d.length; i += 4) {
    const lum = 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2];
    d[i] = lum;
    d[i + 1] = lum;
    d[i + 2] = lum;
  }
  ctx.putImageData(img, 0, 0);
}

function randomParams(classId, rng) {
  if (classId === 'empty') {
    return {
      classId: 'empty',
      offsetX: 0,
      offsetY: 0,
      scale: 1,
      angle: 0,
      variant: 0,
      bgIndex: Math.floor(rng() * BACKGROUNDS.length),
      flip: false,
      seed: Math.floor(rng() * 1000000)
    };
  }
  return {
    classId,
    offsetX: Math.round((rng() * 2 - 1) * 20),
    offsetY: Math.round((rng() * 2 - 1) * 18),
    scale: Number((0.76 + rng() * 0.32).toFixed(2)),
    angle: Math.round((rng() * 2 - 1) * 25),
    variant: Math.floor(rng() * 3),
    bgIndex: Math.floor(rng() * BACKGROUNDS.length),
    flip: rng() > 0.5,
    seed: Math.floor(rng() * 1000000)
  };
}

// ==========================================
// MODO PRINCIPAL: MATRIZ 2x4
// ==========================================
function buildSlotsForScenario(scenarioId, rng) {
  let classList;
  if (scenarioId === 'equilibrado') {
    classList = ['casco', 'chaleco', 'guante', 'bota', 'casco', 'chaleco', 'guante', 'bota'];
  } else if (scenarioId === 'predominio') {
    classList = ['casco', 'casco', 'casco', 'chaleco', 'chaleco', 'chaleco', 'guante', 'bota'];
  } else if (scenarioId === 'faltante_clase') {
    classList = ['casco', 'casco', 'casco', 'chaleco', 'chaleco', 'chaleco', 'bota', 'bota'];
  } else if (scenarioId === 'demo_vacios') {
    classList = ['casco', 'chaleco', 'empty', 'bota', 'casco', 'empty', 'guante', 'empty'];
  } else {
    classList = Array.from({ length: TOTAL_SLOTS }, () => CLASSES[Math.floor(rng() * CLASSES.length)].id);
  }
  return shuffle(classList, rng).map(id => randomParams(id, rng));
}

function applyBoardScenario(scenarioId) {
  const labels = {
    equilibrado: 'Equilibrado (2 por clase)',
    predominio: 'Predominio cascos/chalecos',
    faltante_clase: 'Faltante de guantes',
    aleatorio_4: 'Aleatorio (4 clases)',
    demo_vacios: 'Demo con vacíos'
  };
  const rng = createRng(Date.now() ^ Math.floor(Math.random() * 999999));
  boardState.slots = buildSlotsForScenario(scenarioId, rng);
  boardState.scenarioId = scenarioId;
  boardState.scenarioLabel = labels[scenarioId] || 'Personalizado';
  boardState.selectedSlot = null;
  syncSlotEditor();
  renderBoard();
}

function revariateBoard() {
  const rng = createRng(Date.now() ^ Math.floor(Math.random() * 999999));
  boardState.slots = boardState.slots.map(s => randomParams(s.classId, rng));
  renderBoard();
  el.boardStatus.textContent = 'Ángulos, tamaños y posiciones actualizados en los 8 casilleros.';
}

function selectBoardSlot(index) {
  boardState.selectedSlot = index;
  syncSlotEditor();
  renderBoardGrid();
}

function syncSlotEditor() {
  const idx = boardState.selectedSlot;
  if (idx === null) {
    el.selectedSlotBadge.textContent = '—';
    el.selectedSlotInfo.textContent = 'Haz clic en un casillero de la matriz 2×4 para asignarle un EPP o re-variarlo.';
    el.boardClassSelect.disabled = true;
    el.boardApplySlotBtn.disabled = true;
    el.boardVariateSlotBtn.disabled = true;
    return;
  }
  const slot = boardState.slots[idx];
  el.selectedSlotBadge.textContent = `#${String(idx + 1).padStart(2, '0')}`;
  const label = slot.classId === 'empty' ? 'Vacío' : (CLASSES.find(c => c.id === slot.classId)?.label || slot.classId);
  el.selectedSlotInfo.textContent = `Casillero ${String(idx + 1).padStart(2, '0')} · Actual: ${label}`;
  el.boardClassSelect.value = slot.classId;
  el.boardClassSelect.disabled = false;
  el.boardApplySlotBtn.disabled = false;
  el.boardVariateSlotBtn.disabled = false;
}

function renderBoardGrid() {
  el.boardGrid.replaceChildren();
  boardState.slots.forEach((slot, idx) => {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'board-cell' + (boardState.selectedSlot === idx ? ' selected' : '');
    btn.setAttribute('aria-label', `Casillero ${idx + 1}`);

    const cellCanvas = document.createElement('canvas');
    cellCanvas.width = BOARD_LAYOUT.cellW;
    cellCanvas.height = BOARD_LAYOUT.cellH;
    const ctx = cellCanvas.getContext('2d');
    renderObjectIntoCell(ctx, BOARD_LAYOUT.cellW, slot);
    if (boardState.grayscale) {
      applyGrayscaleFilter(ctx, BOARD_LAYOUT.cellW, BOARD_LAYOUT.cellH);
    }

    const badge = document.createElement('span');
    badge.className = 'cell-badge';
    badge.textContent = String(idx + 1).padStart(2, '0');

    btn.append(cellCanvas, badge);
    btn.addEventListener('click', () => selectBoardSlot(idx));
    el.boardGrid.appendChild(btn);
  });
}

function renderBoardSummary() {
  const counts = { casco: 0, chaleco: 0, guante: 0, bota: 0, empty: 0 };
  boardState.slots.forEach(s => { counts[s.classId] = (counts[s.classId] || 0) + 1; });

  el.boardSummary.replaceChildren();
  const rows = [
    ['Cascos', counts.casco],
    ['Chalecos', counts.chaleco],
    ['Guantes', counts.guante],
    ['Botas', counts.bota],
    ['Vacíos', counts.empty]
  ];
  for (const [label, val] of rows) {
    const div = document.createElement('div');
    div.className = 'summary-item';
    div.innerHTML = `<span>${label}</span><strong>${val}</strong>`;
    el.boardSummary.appendChild(div);
  }

  const missing = CLASSES.filter(c => counts[c.id] === 0).map(c => c.label);
  if (missing.length === 0) {
    el.kitAlert.className = 'kit-alert';
    el.kitAlert.textContent = 'Cobertura 4/4: están presentes las 4 categorías de EPP.';
  } else {
    el.kitAlert.className = 'kit-alert warn';
    el.kitAlert.textContent = `Alerta de faltantes: sin unidades de ${missing.join(', ')}.`;
  }
}

function renderBoard() {
  el.boardScenarioLabel.textContent = boardState.scenarioLabel;
  renderBoardGrid();
  renderBoardSummary();
}

function drawBoardToCanvas(slots, scenarioLabel) {
  const { width, height, padX, padY, cellW, cellH, gap } = BOARD_LAYOUT;
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');

  // Fondo exterior y marco limpio (sin texto ni etiquetas en las celdas)
  ctx.fillStyle = '#dde5e0';
  ctx.fillRect(0, 0, width, height);

  ctx.fillStyle = '#243c32';
  ctx.beginPath();
  ctx.roundRect(14, 14, width - 28, height - 28, 14);
  ctx.fill();

  const startX = (width - (COLS * cellW + (COLS - 1) * gap)) / 2;
  const startY = (height - (ROWS * cellH + (ROWS - 1) * gap)) / 2;

  const off = document.createElement('canvas');
  off.width = cellW;
  off.height = cellH;
  const octx = off.getContext('2d');

  slots.forEach((slot, idx) => {
    const r = Math.floor(idx / COLS);
    const c = idx % COLS;
    const x = startX + c * (cellW + gap);
    const y = startY + r * (cellH + gap);

    renderObjectIntoCell(octx, cellW, slot);
    ctx.drawImage(off, x, y);
    ctx.strokeStyle = '#9db3a6';
    ctx.lineWidth = 2;
    ctx.strokeRect(x, y, cellW, cellH);
  });

  return canvas;
}

function buildBoardJson(slots, scenarioId, scenarioLabel) {
  const { width, height, cellW, cellH, gap } = BOARD_LAYOUT;
  const startX = (width - (COLS * cellW + (COLS - 1) * gap)) / 2;
  const startY = (height - (ROWS * cellH + (ROWS - 1) * gap)) / 2;

  const counts = { casco: 0, chaleco: 0, guante: 0, bota: 0, empty: 0 };
  slots.forEach(s => { counts[s.classId] = (counts[s.classId] || 0) + 1; });

  return {
    schema_version: '1.0',
    exported_at: new Date().toISOString(),
    scenario: { id: scenarioId, name: scenarioLabel },
    grid: {
      rows: ROWS,
      columns: COLS,
      total_slots: TOTAL_SLOTS,
      image_width: width,
      image_height: height,
      start_x: startX,
      start_y: startY,
      cell_width: cellW,
      cell_height: cellH,
      gap
    },
    classes: CLASSES,
    slots: slots.map((s, idx) => ({
      slot: idx + 1,
      row: Math.floor(idx / COLS) + 1,
      column: (idx % COLS) + 1,
      occupied: s.classId !== 'empty',
      class_id: s.classId
    })),
    summary: { counts }
  };
}

// ==========================================
// DESCARGAS Y EMPAQUETADOR ZIP
// ==========================================
function canvasToPngBytes(canvas) {
  return new Promise((resolve, reject) => {
    canvas.toBlob(async (blob) => {
      if (!blob) return reject(new Error('No se pudo generar el PNG.'));
      resolve(new Uint8Array(await blob.arrayBuffer()));
    }, 'image/png');
  });
}

function triggerDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1500);
}

const CRC_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
    table[i] = c >>> 0;
  }
  return table;
})();

function crc32(bytes) {
  let crc = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) {
    crc = CRC_TABLE[(crc ^ bytes[i]) & 0xff] ^ (crc >>> 8);
  }
  return (crc ^ 0xffffffff) >>> 0;
}

function buildZip(entries) {
  const encoder = new TextEncoder();
  const localParts = [];
  const centralParts = [];
  let offset = 0;

  for (const entry of entries) {
    const nameBytes = encoder.encode(entry.name);
    const data = entry.data;
    const crc = crc32(data);

    const local = new Uint8Array(30 + nameBytes.length);
    const lv = new DataView(local.buffer);
    lv.setUint32(0, 0x04034b50, true);
    lv.setUint16(4, 20, true);
    lv.setUint16(6, 0x0800, true);
    lv.setUint16(8, 0, true);
    lv.setUint32(14, crc, true);
    lv.setUint32(18, data.length, true);
    lv.setUint32(22, data.length, true);
    lv.setUint16(26, nameBytes.length, true);
    local.set(nameBytes, 30);

    const central = new Uint8Array(46 + nameBytes.length);
    const cv = new DataView(central.buffer);
    cv.setUint32(0, 0x02014b50, true);
    cv.setUint16(4, 20, true);
    cv.setUint16(6, 20, true);
    cv.setUint16(8, 0x0800, true);
    cv.setUint16(10, 0, true);
    cv.setUint32(16, crc, true);
    cv.setUint32(20, data.length, true);
    cv.setUint32(24, data.length, true);
    cv.setUint16(28, nameBytes.length, true);
    cv.setUint32(42, offset, true);
    central.set(nameBytes, 46);

    localParts.push(local, data);
    centralParts.push(central);
    offset += local.length + data.length;
  }

  let centralSize = 0;
  for (const part of centralParts) centralSize += part.length;

  const eocd = new Uint8Array(22);
  const ev = new DataView(eocd.buffer);
  ev.setUint32(0, 0x06054b50, true);
  ev.setUint16(8, entries.length, true);
  ev.setUint16(10, entries.length, true);
  ev.setUint32(12, centralSize, true);
  ev.setUint32(16, offset, true);

  return new Blob([...localParts, ...centralParts, eocd], { type: 'application/zip' });
}

function boardStem() {
  const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
  return `tablero_2x4_${boardState.scenarioId}_${stamp}`;
}

async function downloadBoardPair() {
  const stem = boardStem();
  const canvas = drawBoardToCanvas(boardState.slots, boardState.scenarioLabel);
  const pngBytes = await canvasToPngBytes(canvas);
  const jsonText = JSON.stringify(buildBoardJson(boardState.slots, boardState.scenarioId, boardState.scenarioLabel), null, 2);

  triggerDownload(new Blob([pngBytes], { type: 'image/png' }), `${stem}.png`);
  setTimeout(() => {
    triggerDownload(new Blob([jsonText], { type: 'application/json;charset=utf-8' }), `${stem}.json`);
  }, 150);
  el.boardStatus.textContent = `Descargados: ${stem}.png y ${stem}.json`;
}

async function downloadBoardPngOnly() {
  const stem = boardStem();
  const canvas = drawBoardToCanvas(boardState.slots, boardState.scenarioLabel);
  const pngBytes = await canvasToPngBytes(canvas);
  triggerDownload(new Blob([pngBytes], { type: 'image/png' }), `${stem}.png`);
  el.boardStatus.textContent = `PNG descargado: ${stem}.png`;
}

function downloadBoardJsonOnly() {
  const stem = boardStem();
  const jsonText = JSON.stringify(buildBoardJson(boardState.slots, boardState.scenarioId, boardState.scenarioLabel), null, 2);
  triggerDownload(new Blob([jsonText], { type: 'application/json;charset=utf-8' }), `${stem}.json`);
  el.boardStatus.textContent = `JSON descargado: ${stem}.json`;
}

async function downloadBoardBatchZip() {
  const trainBoards = Math.max(2, Math.min(15, parseInt(el.batchTrainBoards.value, 10) || 4));
  const testBoards = Math.max(1, Math.min(10, parseInt(el.batchTestBoards.value, 10) || 2));
  el.boardZipBtn.disabled = true;
  el.boardStatus.textContent = 'Generando lote de tableros 2×4...';

  try {
    const encoder = new TextEncoder();
    const entries = [];
    const trainRng = createRng(20261201);
    const testRng = createRng(88776655);

    for (let i = 1; i <= trainBoards; i++) {
      const slots = buildSlotsForScenario('equilibrado', trainRng);
      const stem = `tablero_train_${String(i).padStart(2, '0')}`;
      const pngBytes = await canvasToPngBytes(drawBoardToCanvas(slots, `Entrenamiento ${i}`));
      const jsonBytes = encoder.encode(JSON.stringify(buildBoardJson(slots, 'equilibrado', `Entrenamiento ${i}`), null, 2));
      entries.push({ name: `capturas/train/${stem}.png`, data: pngBytes });
      entries.push({ name: `capturas/train/${stem}.json`, data: jsonBytes });
    }

    for (let i = 1; i <= testBoards; i++) {
      const scenario = i === 1 ? 'equilibrado' : 'aleatorio_4';
      const slots = buildSlotsForScenario(scenario, testRng);
      const stem = `tablero_test_${String(i).padStart(2, '0')}`;
      const pngBytes = await canvasToPngBytes(drawBoardToCanvas(slots, `Prueba ${i}`));
      const jsonBytes = encoder.encode(JSON.stringify(buildBoardJson(slots, scenario, `Prueba ${i}`), null, 2));
      entries.push({ name: `capturas/test/${stem}.png`, data: pngBytes });
      entries.push({ name: `capturas/test/${stem}.json`, data: jsonBytes });
    }

    const zipBlob = buildZip(entries);
    triggerDownload(zipBlob, 'capturas_2x4_epp.zip');
    el.boardStatus.textContent = `ZIP descargado: ${trainBoards} tableros train (${trainBoards * 8} casilleros) y ${testBoards} tableros test (${testBoards * 8} casilleros).`;
  } catch (err) {
    el.boardStatus.textContent = `Error: ${err.message}`;
  } finally {
    el.boardZipBtn.disabled = false;
  }
}

// ==========================================
// MODO SECUNDARIO: 1x1 INDIVIDUAL
// ==========================================
function renderSinglePreview() {
  const ctx = el.singleCanvas.getContext('2d');
  renderObjectIntoCell(ctx, 240, singleState);
  if (singleState.grayscale) applyGrayscaleFilter(ctx, 240, 240);
}

function syncSingleControlsFromState() {
  el.classSelect.value = singleState.classId;
  el.splitSelect.value = singleState.split;
  el.posXRange.value = String(singleState.offsetX);
  el.posYRange.value = String(singleState.offsetY);
  el.scaleRange.value = String(Math.round(singleState.scale * 100));
  el.angleRange.value = String(singleState.angle);
  el.variantSelect.value = String(singleState.variant);
  el.bgSelect.value = String(singleState.bgIndex);
  el.flipCheck.checked = singleState.flip;

  el.posXVal.textContent = `${singleState.offsetX} px`;
  el.posYVal.textContent = `${singleState.offsetY} px`;
  el.scaleVal.textContent = `${Math.round(singleState.scale * 100)}%`;
  el.angleVal.textContent = `${singleState.angle}°`;
}

function randomizeSingle() {
  const rng = createRng(Date.now() ^ Math.floor(Math.random() * 999999));
  Object.assign(singleState, randomParams(singleState.classId, rng));
  syncSingleControlsFromState();
  renderSinglePreview();
}

async function downloadCurrentPng() {
  const off = document.createElement('canvas');
  off.width = 240;
  off.height = 240;
  renderObjectIntoCell(off.getContext('2d'), 240, singleState);
  const bytes = await canvasToPngBytes(off);
  const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
  const name = `${singleState.classId}_${singleState.split}_${stamp}.png`;
  triggerDownload(new Blob([bytes], { type: 'image/png' }), name);
  el.singleStatus.textContent = `Imagen descargada: ${name}`;
}

// ==========================================
// EVENTOS
// ==========================================
el.tabBoard.addEventListener('click', () => {
  el.tabBoard.classList.add('active');
  el.tabSingle.classList.remove('active');
  el.panelBoard.classList.remove('hidden');
  el.panelSingle.classList.add('hidden');
});

el.tabSingle.addEventListener('click', () => {
  el.tabSingle.classList.add('active');
  el.tabBoard.classList.remove('active');
  el.panelSingle.classList.remove('hidden');
  el.panelBoard.classList.add('hidden');
});

el.boardGrayscale.addEventListener('change', () => {
  boardState.grayscale = el.boardGrayscale.checked;
  renderBoardGrid();
});

function setCaptureMode(active) {
  document.body.classList.toggle('capture-mode', active);
  if (active) {
    boardState.selectedSlot = null;
    syncSlotEditor();
    renderBoardGrid();
  }
}

el.captureModeBtn.addEventListener('click', () => setCaptureMode(true));
el.captureExitBtn.addEventListener('click', () => setCaptureMode(false));
document.addEventListener('keydown', (event) => {
  if (event.key === 'Escape' && document.body.classList.contains('capture-mode')) {
    setCaptureMode(false);
  }
});

el.boardScenarioBtn.addEventListener('click', () => applyBoardScenario(el.boardScenarioSelect.value));
el.boardRevarBtn.addEventListener('click', revariateBoard);

el.boardApplySlotBtn.addEventListener('click', () => {
  if (boardState.selectedSlot === null) return;
  const rng = createRng(Date.now() + boardState.selectedSlot);
  boardState.slots[boardState.selectedSlot] = randomParams(el.boardClassSelect.value, rng);
  boardState.scenarioId = 'personalizado';
  boardState.scenarioLabel = 'Tablero personalizado';
  syncSlotEditor();
  renderBoard();
});

el.boardVariateSlotBtn.addEventListener('click', () => {
  if (boardState.selectedSlot === null) return;
  const idx = boardState.selectedSlot;
  const rng = createRng(Date.now() ^ (idx * 7919));
  boardState.slots[idx] = randomParams(boardState.slots[idx].classId, rng);
  renderBoard();
});

el.boardDownloadPairBtn.addEventListener('click', downloadBoardPair);
el.boardPngBtn.addEventListener('click', downloadBoardPngOnly);
el.boardJsonBtn.addEventListener('click', downloadBoardJsonOnly);
el.boardZipBtn.addEventListener('click', downloadBoardBatchZip);

el.classSelect.addEventListener('change', () => { singleState.classId = el.classSelect.value; renderSinglePreview(); });
el.splitSelect.addEventListener('change', () => { singleState.split = el.splitSelect.value; });
el.posXRange.addEventListener('input', () => { singleState.offsetX = Number(el.posXRange.value); el.posXVal.textContent = `${singleState.offsetX} px`; renderSinglePreview(); });
el.posYRange.addEventListener('input', () => { singleState.offsetY = Number(el.posYRange.value); el.posYVal.textContent = `${singleState.offsetY} px`; renderSinglePreview(); });
el.scaleRange.addEventListener('input', () => { singleState.scale = Number(el.scaleRange.value) / 100; el.scaleVal.textContent = `${el.scaleRange.value}%`; renderSinglePreview(); });
el.angleRange.addEventListener('input', () => { singleState.angle = Number(el.angleRange.value); el.angleVal.textContent = `${singleState.angle}°`; renderSinglePreview(); });
el.variantSelect.addEventListener('change', () => { singleState.variant = Number(el.variantSelect.value); renderSinglePreview(); });
el.bgSelect.addEventListener('change', () => { singleState.bgIndex = Number(el.bgSelect.value); renderSinglePreview(); });
el.flipCheck.addEventListener('change', () => { singleState.flip = el.flipCheck.checked; renderSinglePreview(); });
el.grayscalePreview.addEventListener('change', () => { singleState.grayscale = el.grayscalePreview.checked; renderSinglePreview(); });
el.randomizeOneBtn.addEventListener('click', randomizeSingle);
el.downloadOneBtn.addEventListener('click', downloadCurrentPng);

applyBoardScenario('equilibrado');
syncSingleControlsFromState();
renderSinglePreview();
