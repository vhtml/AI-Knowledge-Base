// 画面读取已经执行过的状态，跳到任一帧都不必从头再算一遍。
function drawLesson(ctx, t, start) {
  const shot = SCENES.findIndex(s => s.t0 === start);
  if (shot === 0 || shot === 6) return;
  const code = ['total = 0', 'for value in values:', '    total += value', 'return total'];
  const active = shot === 1 ? 0 : shot === 5 ? 3 : 2;
  ctx.save();
  ctx.font = '48px monospace';
  code.forEach((line, i) => {
    ctx.fillStyle = active === i ? WORLD.gold : WORLD.dim;
    ctx.fillText(line, 250, 300 + i*95);
  });
  const step = lesson.steps[Math.max(0, Math.min(2, shot-2))];
  ctx.font = '46px ' + FONT;
  ctx.fillStyle = WORLD.ink;
  ctx.fillText('输入   [ ' + lesson.values.join(', ') + ' ]', 1110, 330);
  ctx.fillText(shot === 1 ? 'total = 0' : shot === 5 ? '返回   ' + step.after :
    step.before + ' + ' + step.value + ' → ' + step.after, 1110, 530);
  ctx.restore();
}
