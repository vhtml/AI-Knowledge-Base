// 第三镜独立预览，横向十毫秒内显示相同采样时刻的三条分量。
const CONFIG = { W: 1920, H: 1080, FPS: 30, DUR: 3.2 };
const parts = [[220, 1], [550, 0.5], [1210, 0.25]];
const colors = ['#ead49e', '#80cbcd', '#ed94a6'];
const ctx = document.querySelector('canvas').getContext('2d');
function seek(t) {
  const split = Math.max(0, Math.min(1, t / 3.2));
  ctx.fillStyle = '#101725';
  ctx.fillRect(0, 0, CONFIG.W, CONFIG.H);
  ctx.fillStyle = '#eef1ef';
  ctx.font = '54px sans-serif';
  ctx.fillText('把同一条波形拆成三条正弦分量', 140, 130);
  parts.forEach(([hz, amplitude], i) => {
    const center = 530 + (i - 1) * 185 * split;
    ctx.beginPath();
    for (let x = 0; x <= 1250; x++) {
      const phase = 2 * Math.PI * 0.01 * x / 1250;
      const mix = parts.reduce((sum, [f, a]) => sum + a*Math.sin(f*phase), 0);
      const y = center - 76*((1-split)*mix + split*amplitude*Math.sin(hz*phase));
      if (x === 0) ctx.moveTo(150+x, y);
      else ctx.lineTo(150+x, y);
    }
    ctx.strokeStyle = split ? colors[i] : '#eef1ef';
    ctx.lineWidth = 5;
    ctx.stroke();
    if (split > 0.55) {
      ctx.fillStyle = colors[i];
      ctx.font = '34px sans-serif';
      ctx.fillText(hz + ' Hz  × ' + amplitude, 1450, center + 10);
    }
  });
  ctx.fillStyle = '#eef1ef';
  ctx.font = '36px sans-serif';
  ctx.fillText('横轴  0–10 ms     •     共用振幅刻度', 150, 935);
}
const slider = document.querySelector('input');
function show(t) {
  slider.value = t;
  document.querySelector('output').textContent = Number(slider.value).toFixed(2) + ' 秒';
  seek(Number(slider.value));
}
slider.oninput = () => show(slider.value);
show(Number(new URLSearchParams(location.search).get('t')) || 0);
