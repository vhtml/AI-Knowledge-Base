// 固定纵轴，确保换期以后相同的数仍对应相同的柱高。
function drawLesson(ctx, t, start) {
  const shot = SCENES.findIndex(s => s.t0 === start);
  if (shot === 0 || shot === 6) return;
  ctx.save();
  ctx.font = '36px ' + FONT;
  ctx.fillStyle = WORLD.ink;
  ctx.fillText(lesson.period + '  /  门店收入（万元）', 350, 180);
  for (let tick = 0; tick <= 200; tick += 50) {
    const y = 690 - tick * 2;
    ctx.fillStyle = WORLD.dim;
    ctx.fillRect(390, y, 1100, 2);
    ctx.fillText(String(tick), 300, y + 10);
  }
  const progress = Math.min(1, Math.max(0, t - start));
  [lesson.previous, lesson.current].forEach((value, i) => {
    const x = 630 + i * 490;
    const height = value * 2 * (shot < i+2 ? 0 : shot === i+2 ? progress : 1);
    ctx.fillStyle = i ? WORLD.gold : WORLD.cyan;
    ctx.fillRect(x, 690-height, 200, height);
    if (height || shot >= i+2) ctx.fillText(String(value), x+75, 665-height);
    ctx.fillStyle = WORLD.ink;
    ctx.fillText(i ? '本期' : '上期', x+55, 745);
  });
  if (shot >= 4) {
    const difference = lesson.current - lesson.previous;
    ctx.fillText('差额  ' + (difference > 0 ? '+' : '') + difference + ' 万元', 1080, 180);
  }
  ctx.restore();
}
