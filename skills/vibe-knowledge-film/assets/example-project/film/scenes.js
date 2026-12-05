// scenes.js —— 一镜一个场景函数，只画自己那段。
// 每个函数拿到 (ctx, t, t0, t1)：t 是全局时刻，t0/t1 是自己这一镜的区间。
// 进度由自己算，函数之间不共享累加变量——跨帧状态是逐帧渲染的头号杀手。

const GEOM = { X0: 200, X1: 1720, CX: 960, Y: 520, WIDTH: 9 };
const HALF = (GEOM.X1 - GEOM.X0) / 2;   // 760 px = 0.5 单位

function ease(p) {
  if (p <= 0) return 0;
  if (p >= 1) return 1;
  return p * p * (3 - 2 * p);
}

function prog(t, t0, t1) {
  return Math.min(1, Math.max(0, (t - t0) / (t1 - t0)));
}

function drawSegment(ctx, x1, y1, x2, y2, color, alpha, width) {
  ctx.save();
  ctx.globalAlpha = alpha;
  ctx.strokeStyle = color;
  ctx.lineWidth = width || GEOM.WIDTH;
  ctx.lineCap = 'round';
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x2, y2);
  ctx.stroke();
  ctx.restore();
}

function drawBracket(ctx, x1, x2, y, label, alpha) {
  ctx.save();
  ctx.globalAlpha = alpha;
  ctx.strokeStyle = WORLD.cyan;
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.moveTo(x1, y);
  ctx.lineTo(x1, y + 16);
  ctx.lineTo(x2, y + 16);
  ctx.lineTo(x2, y);
  ctx.stroke();
  ctx.fillStyle = WORLD.cyan;
  ctx.font = '500 38px ' + FONT;
  ctx.textAlign = 'center';
  ctx.fillText(label, (x1 + x2) / 2, y + 66);
  ctx.restore();
}

function drawGhost(ctx, x1, x2, y, alpha) {
  ctx.save();
  ctx.globalAlpha = alpha;
  ctx.strokeStyle = WORLD.dim;
  ctx.lineWidth = 2;
  ctx.setLineDash([12, 12]);
  ctx.beginPath();
  ctx.moveTo(x1, y);
  ctx.lineTo(x2, y);
  ctx.stroke();
  ctx.restore();
}

// 镜 1：片名压在上面，线从左端开始长出来。
function drawTitleScene(ctx, t, t0, t1) {
  const p = ease(prog(t, t0, t0 + 3.0));
  drawSegment(ctx, GEOM.X0, GEOM.Y, GEOM.X0 + (GEOM.X1 - GEOM.X0) * 0.25 * p, GEOM.Y, WORLD.ink, 0.9);
}

// 镜 2：线一路长到头。
function drawGrowScene(ctx, t, t0, t1) {
  const p = ease(prog(t, t0, t1));
  const len = (GEOM.X1 - GEOM.X0) * (0.25 + 0.75 * p);
  drawSegment(ctx, GEOM.X0, GEOM.Y, GEOM.X0 + len, GEOM.Y, WORLD.ink, 0.9);
}

// 镜 3：右半段绕中点翻到左边。转角用 cos 走 x，用 sin 走弧线高度——像在桌面上翻过去。
function drawFoldScene(ctx, t, t0, t1) {
  const p = ease(prog(t, t0, t1));
  const theta = Math.PI * p;
  drawSegment(ctx, GEOM.X0, GEOM.Y, GEOM.CX, GEOM.Y, WORLD.ink, 0.9);
  const xEnd = GEOM.CX + HALF * Math.cos(theta);
  const yEnd = GEOM.Y - 96 * Math.sin(theta) - 10 * (theta / Math.PI);
  drawSegment(ctx, GEOM.CX, GEOM.Y, xEnd, yEnd, WORLD.dim, 0.95);
}

// 镜 4：折好的两层面板，长度只有原来一半。
function drawShortScene(ctx, t, t0, t1) {
  const p = prog(t, t0, t1);
  drawSegment(ctx, GEOM.X0, GEOM.Y, GEOM.CX, GEOM.Y, WORLD.ink, 0.9);
  drawSegment(ctx, GEOM.X0, GEOM.Y - 10, GEOM.CX, GEOM.Y - 10, WORLD.dim, 0.95);
  const alpha = Math.min(1, Math.max(0, (p - 0.3) / 0.4));
  drawBracket(ctx, GEOM.X0, GEOM.CX, GEOM.Y + 80, '0.5', alpha);
}

// 镜 5：标出 0.5 与原来的 1；后半段是纯画面，留给观众读数字。
function drawMeasureScene(ctx, t, t0, t1) {
  const p = prog(t, t0, t1);
  drawSegment(ctx, GEOM.X0, GEOM.Y, GEOM.CX, GEOM.Y, WORLD.ink, 0.9);
  drawSegment(ctx, GEOM.X0, GEOM.Y - 10, GEOM.CX, GEOM.Y - 10, WORLD.dim, 0.95);
  const alpha = Math.min(1, Math.max(0, p / 0.3));
  drawBracket(ctx, GEOM.X0, GEOM.CX, GEOM.Y + 80, '0.5', alpha);
  const ghostAlpha = Math.min(1, Math.max(0, (p - 0.25) / 0.35));
  drawGhost(ctx, GEOM.X0, GEOM.X1, GEOM.Y + 190, ghostAlpha * 0.8);
  drawBracket(ctx, GEOM.X0, GEOM.X1, GEOM.Y + 190, '1', ghostAlpha);
}

// 镜 6：摊开来看，两段接回原来那一整条。
function drawUnfoldScene(ctx, t, t0, t1) {
  const p = ease(prog(t, t0, t1));
  const theta = Math.PI * (1 - p);
  drawSegment(ctx, GEOM.X0, GEOM.Y, GEOM.CX, GEOM.Y, WORLD.ink, 0.9);
  const xEnd = GEOM.CX + HALF * Math.cos(theta);
  const yEnd = GEOM.Y - 96 * Math.sin(theta) - 10 * (theta / Math.PI);
  drawSegment(ctx, GEOM.CX, GEOM.Y, xEnd, yEnd, WORLD.dim, 0.95);
}

// 镜 7：回到完整那条线，画面变淡，结尾卡浮上来。
function drawClosingScene(ctx, t, t0, t1) {
  drawSegment(ctx, GEOM.X0, GEOM.Y, GEOM.X1, GEOM.Y, WORLD.dim, 0.6);
}
