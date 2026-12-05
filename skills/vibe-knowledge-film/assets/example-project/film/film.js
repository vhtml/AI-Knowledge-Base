// film.js —— 画面是时间的纯函数：给定 t，画出那一帧应有的全部像素。
//
// 三条铁律：
//   1. render(ctx, t) 里不读上一帧、不读累加计数器、不读墙上时钟；
//   2. 不确定性必须被种子固定（星点用 seeded，不用 Math.random）；
//   3. 常驻元素画在最外层，场景只画自己那段，字幕永远在最上面。
//
// SUBS 与 SCENES 必须写成合法 JSON 字面量：检查器要拿它们和 plan/ 里的
// 施工图逐字比对。

const CONFIG = { W: 1920, H: 1080, FPS: 30, DUR: 26.5, WORLD: 'C', SUB_BOTTOM: 0.88 };

const WORLD = {
  bg: '#080c18', bgLift: '#0f1730',
  ink: '#e9e4d6', dim: '#5b6480',
  gold: '#e6c07b', rose: '#e07a8c', cyan: '#7fb4c9'
};

const FONT = '"PingFang SC", "Hiragino Sans GB", "Heiti SC", "Microsoft YaHei", sans-serif';

const SUBS = [
  { "t": 1.5, "kind": "title", "text": "一条线，怎么对折", "hold": 3.0 },
  { "t": 4.6, "kind": "line", "text": "先有一条线，从左边一直画到右边", "hold": 3.1 },
  { "t": 7.7, "kind": "line", "text": "从正中间{金色}对折，右边这段翻到左边", "hold": 3.4 },
  { "t": 11.1, "kind": "line", "text": "折完之后，这条线整整短了一半", "hold": 3.0 },
  { "t": 14.1, "kind": "line", "text": "原来的一整条，现在只剩下{青色}一半长", "hold": 3.4, "note": "0.5 + 0.5 = 1" },
  { "t": 19.9, "kind": "line", "text": "摊开来看，两段正好是原来那一整条", "hold": 3.6 },
  { "t": 23.5, "kind": "closing", "text": "一条线，怎么对折", "hold": 3.0, "note": "一条线 · 自制教学演示" }
];

const SCENES = [
  { "t0": 0.0, "t1": 4.6, "name": "片名·线起", "fn": "drawTitleScene" },
  { "t0": 4.6, "t1": 7.7, "name": "线长到头", "fn": "drawGrowScene" },
  { "t0": 7.7, "t1": 11.1, "name": "中间对折", "fn": "drawFoldScene" },
  { "t0": 11.1, "t1": 14.1, "name": "短了一半", "fn": "drawShortScene" },
  { "t0": 14.1, "t1": 19.9, "name": "标注长度", "fn": "drawMeasureScene" },
  { "t0": 19.9, "t1": 23.5, "name": "摊开回来", "fn": "drawUnfoldScene" },
  { "t0": 23.5, "t1": 26.5, "name": "结尾卡", "fn": "drawClosingScene" }
];

// 确定性伪随机：星点在初始化时算一次就固定，第 800 帧和第 1 帧是同一批。
function seeded(i) {
  const x = Math.sin(i * 12.9898 + 78.233) * 43758.5453;
  return x - Math.floor(x);
}

const STARS = Array.from({ length: 160 }, (_, i) => ({
  x: seeded(i * 3 + 1),
  y: seeded(i * 3 + 2),
  r: 0.6 + seeded(i * 3 + 3) * 1.4
}));

// 染色标记染它前面那一段：从上一个句读起到标记为止的那段被染色。
function parseSegments(text) {
  const COLORS = { '金色': WORLD.gold, '玫红': WORLD.rose, '青色': WORLD.cyan };
  const re = /\{([^}]*)\}/g;
  const parts = [];
  let last = 0;
  let m;
  while ((m = re.exec(text)) !== null) {
    const token = m[1] || '';
    if (token in COLORS) {
      parts.push({ text: text.slice(last, m.index), color: COLORS[token] });
      last = m.index + m[0].length;
    } else {
      parts.push({ text: m[0], color: null });
    }
  }
  parts.push({ text: text.slice(last), color: null });

  const out = [];
  for (const part of parts) {
    if (!part.color) { out.push(part); continue; }
    const clauses = part.text.split(/(?<=[，。、；：！？!?;])/);
    clauses.forEach((c, i) => out.push({
      text: c, color: i === clauses.length - 1 ? part.color : null
    }));
  }
  return out.filter((s) => s.text.length);
}

function activeCue(t, kind) {
  for (const cue of SUBS) {
    const k = cue.kind || 'line';
    if (k !== kind) continue;
    if (t >= cue.t && t < cue.t + cue.hold) return cue;
  }
  return null;
}

function drawBackground(ctx, t) {
  const grad = ctx.createLinearGradient(0, 0, 0, CONFIG.H);
  grad.addColorStop(0, WORLD.bg);
  grad.addColorStop(1, WORLD.bgLift);
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, CONFIG.W, CONFIG.H);

  ctx.fillStyle = '#ffffff';
  for (let i = 0; i < STARS.length; i++) {
    const s = STARS[i];
    const twinkle = 0.35 + 0.25 * Math.sin(t * 0.8 + i);
    ctx.globalAlpha = twinkle;
    ctx.beginPath();
    ctx.arc(s.x * CONFIG.W, s.y * CONFIG.H * 0.75, s.r, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.globalAlpha = 1;
}

function drawVignette(ctx) {
  const g = ctx.createRadialGradient(
    CONFIG.W / 2, CONFIG.H / 2, CONFIG.H * 0.32,
    CONFIG.W / 2, CONFIG.H / 2, CONFIG.H * 0.78
  );
  g.addColorStop(0, 'rgba(0,0,0,0)');
  g.addColorStop(1, 'rgba(0,0,0,0.55)');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, CONFIG.W, CONFIG.H);
}

function drawTitleCard(ctx, t) {
  const cue = activeCue(t, 'title');
  if (!cue) return;
  const p = (t - cue.t) / cue.hold;
  const alpha = Math.min(1, p / 0.2) * Math.min(1, (1 - p) / 0.2);
  ctx.save();
  ctx.globalAlpha = alpha;
  ctx.fillStyle = WORLD.ink;
  ctx.font = '300 92px ' + FONT;
  ctx.textAlign = 'center';
  ctx.fillText(cue.text, CONFIG.W / 2, CONFIG.H * 0.46);
  ctx.restore();
}

function drawClosingCard(ctx, t) {
  const cue = activeCue(t, 'closing');
  if (!cue) return;
  const p = (t - cue.t) / cue.hold;
  const alpha = Math.min(1, p / 0.2) * Math.min(1, (1 - p) / 0.25);
  ctx.save();
  ctx.globalAlpha = alpha;
  ctx.fillStyle = WORLD.ink;
  ctx.font = '300 76px ' + FONT;
  ctx.textAlign = 'center';
  ctx.fillText(cue.text, CONFIG.W / 2, CONFIG.H * 0.44);
  if (cue.note) {
    ctx.fillStyle = WORLD.dim;
    ctx.font = '400 32px ' + FONT;
    ctx.fillText(cue.note, CONFIG.W / 2, CONFIG.H * 0.52);
  }
  ctx.restore();
}

function drawSubtitle(ctx, t) {
  const cue = activeCue(t, 'line');
  if (!cue) return;
  const segments = parseSegments(cue.text);
  ctx.save();
  ctx.font = '500 54px ' + FONT;
  ctx.textBaseline = 'alphabetic';

  let total = 0;
  for (const s of segments) total += ctx.measureText(s.text).width;

  const baseY = CONFIG.H * CONFIG.SUB_BOTTOM;
  let x = CONFIG.W / 2 - total / 2;
  ctx.textAlign = 'left';
  for (const s of segments) {
    ctx.fillStyle = s.color || WORLD.ink;
    ctx.fillText(s.text, x, baseY);
    x += ctx.measureText(s.text).width;
  }

  // 小字：除结尾卡外，副信息走这条通道；位置在字幕上方，避开字幕区。
  if (cue.note) {
    ctx.fillStyle = WORLD.dim;
    ctx.font = '400 30px ' + FONT;
    ctx.textAlign = 'center';
    ctx.fillText(cue.note, CONFIG.W / 2, baseY - 74);
  }
  ctx.restore();
}

function render(ctx, t) {
  ctx.clearRect(0, 0, CONFIG.W, CONFIG.H);
  drawBackground(ctx, t);

  let scene = null;
  for (const s of SCENES) {
    if (t >= s.t0 && t < s.t1) { scene = s; break; }
  }
  if (!scene) scene = SCENES[SCENES.length - 1];
  const fn = window[scene.fn];
  if (fn) fn(ctx, t, scene.t0, scene.t1);

  drawTitleCard(ctx, t);
  drawClosingCard(ctx, t);
  drawVignette(ctx);
  drawSubtitle(ctx, t);
}

function seek(ctx, t) { render(ctx, t); }
