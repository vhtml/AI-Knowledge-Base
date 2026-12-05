# 附录-B · 模板库

直接复制就能用的模板。每条都标了它对应教程里的哪一条规矩。

---

## B1 · 分镜表模板

```markdown
| 镜 | 字幕 | 画法 | 屏上是什么 | 它在干什么 | 小字 | 观众明白了什么 | 声音 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 |  |  |  |  |  |  |  |
```

八列的顺序不要改。第三列（画法）只能是六种之一或"不画"；
第七列写观众学会什么。第八列登记事件音，例如分离两条曲线时填 split，提问镜保留空单元格。

---

## B2 · 事实表模板

```markdown
| 事实 | 上屏的值 | 类型 | 出处 | 上屏？ |
| --- | --- | --- | --- | --- |
| 参考著作出版年 | 1822 | 史实 | Fourier, *Théorie analytique de la chaleur*, 1822 | 是 |
| 最低音示例 | 220 | 示意 | 标准钢琴 A4 为 440 Hz，取其下方八度 | 是 |
```

出处要精确到别人能自己查。示意值必须写清楚为什么是示意。

---

## B3 · 字幕稿模板

```json
{
  "cues": [
    { "t": 0.6,  "text": "这是一段乱糟糟的声音", "hold": 3.0 },
    { "t": 3.9,  "text": "放大这段合成波，看看起伏是怎么来的", "hold": 3.2 },
    { "t": 7.8,  "text": "把它拆开{金色}，里面全是简单的波", "hold": 3.2 }
  ]
}
```

- 每句 ≤ 24 字，停留 3–5 秒
- 染色标记染**它前面那一段**：`把它拆开{金色}` → 「把它拆开」是金色
- 一句最多染一处
- 最后一条是片名卡，停留可以更长（不短于 3 秒）

---

## B4 · 渲染页模板

```html
<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>短片 · 渲染页</title>
<style>
  html, body { margin: 0; padding: 0; background: #080c18; overflow: hidden; }
  canvas { display: block; width: 100vw; height: auto; }
</style>
</head>
<body>
<canvas id="stage"></canvas>
<script src="film.js"></script>
<script>
  (function () {
    const params = new URLSearchParams(location.search);
    const t = parseFloat(params.get('t') || '0');
    const canvas = document.getElementById('stage');
    canvas.width = CONFIG.W;
    canvas.height = CONFIG.H;
    seek(canvas.getContext('2d'), t);
  })();
</script>
</body>
</html>
```

渲染页只做一件事：把 URL 上的 `t` 交给 `seek(t)`。

---

## B5 · film.js 骨架

```javascript
const CONFIG = { W: 1920, H: 1080, FPS: 30, DUR: 30, WORLD: 'C', SUB_BOTTOM: 0.88 };
const WORLD  = { bg: '#080c18', bgLift: '#0f1730', ink: '#e9e4d6',
                  dim: '#5b6480', gold: '#e6c07b', rose: '#e07a8c', cyan: '#7fb4c9' };
const SUBS   = [ /* 一句一行 */ ];
const SCENES = [ { t0: 0.0, t1: 7.8, name: '乱线', draw: drawNoise } ];

function seeded(i) {                    // 确定性伪随机：星点靠它
  const x = Math.sin(i * 12.9898 + 78.233) * 43758.5453;
  return x - Math.floor(x);
}

function render(ctx, t) {               // 纯函数：只有 t
  ctx.clearRect(0, 0, CONFIG.W, CONFIG.H);
  drawBackground(ctx, t);
  for (const s of SCENES) {
    if (t >= s.t0 && t < s.t1) { s.draw(ctx, t); break; }
  }
  drawVignette(ctx);
  drawSubtitle(ctx, t);
}
function seek(ctx, t) { render(ctx, t); }
```

铁律：`render` 里不许有 `Math.random` / `Date.now`；场景只画自己那段；
字幕和常驻元素在最外层。

---

## B6 · 字幕染色模板

```javascript
function parseSegments(text) {
  const COLORS = { '金色': WORLD.gold, '玫红': WORLD.rose, '青色': WORLD.cyan };
  const re = /\{([^}]*)\}/g;               // 标记统一用 {颜色}
  const parts = []; let last = 0; let m;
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
      text: c, color: i === clauses.length - 1 ? part.color : null,
    }));
  }
  return out.filter((s) => s.text.length);
}
```

---

## B7 · 渲染器接口速查

技能包附有[可运行的渲染器](../../skills/vibe-knowledge-film/scripts/render_film.py)。
读者可用以下参数逐项验证——
它们对应第 10、11 章要过的门槛；
[附录-E 实战作业单](附录-E-实战作业单.md)第 9 步按这个接口走一遍，
每个动作对应一个你要抓的问题：

```bash
# 联络表：几个时刻各截一帧拼一张
python -m <你的渲染器> <工程> --sheet 3 8 15 22

# 均匀 16 帧的联络表
python -m <你的渲染器> <工程> --sheet 16

# 原尺寸静帧
python -m <你的渲染器> <工程> --stills 5.9 18.1

# 转场检查图
python -m <你的渲染器> <工程> --motion 8.2 10.6

# 确定性检查（必须先过）
python -m <你的渲染器> <工程> --det

# 渲片段
python -m <你的渲染器> <工程> --clip 0 30

# 渲全片
python -m <你的渲染器> <工程> --jobs 4

# 浏览器预览
python -m <你的渲染器> <工程> --serve
```

---

## B8 · 事件音合成模板

```bash
ffmpeg -y \
  -f lavfi -i "sine=frequency=520:duration=0.14" \
  -f lavfi -i "sine=frequency=760:duration=0.12" \
  -filter_complex "[0:a]adelay=7800|7800,volume=0.35[a0];\
                   [1:a]adelay=14700|14700,volume=0.35[a1];\
                   [a0][a1]amix=inputs=2:duration=longest:normalize=0[out]" \
  -map "[out]" -ac 1 -ar 44100 events.wav
```

四个事件名（`split` / `rise` / `merge` / `noise`）各自的固定配方见
[09-声音](09-声音.md) 第 4 节；随机噪声那一条的种子必须钉死。

混 BGM：

```bash
ffmpeg -y -i film.mp4 -i bgm.mp3 \
  -filter_complex "[1:a]volume=-8dB[a1];[0:a][a1]amix=inputs=2:duration=first:normalize=0[out]" \
  -map 0:v -map "[out]" -c:v copy -c:a aac -b:a 192k -movflags +faststart final.mp4
```

带旁白时多一条轨，层次是**人声 > 事件音 > BGM**——
有人声在场，事件音与 BGM 各压 6dB 让位：

```bash
ffmpeg -y -i film.mp4 -i voice.wav -i events.wav -i bgm.mp3 \
  -filter_complex "[1:a]volume=0dB[v];\
                   [2:a]volume=-6dB[e];\
                   [3:a]volume=-14dB[b];\
                   [v][e][b]amix=inputs=3:duration=longest:normalize=0[out]" \
  -map 0:v -map "[out]" -c:v copy -c:a aac -b:a 192k -ar 48000 -movflags +faststart final.mp4
```

> **响度别用单遍 `loudnorm` 了。** 它对 TTS 人声实测只落到 -18.7 LUFS
> （目标 -14），**比目标低 4 dB，而且不报任何错**——TTS 人声是峰值归一化的，
> 峰值比积分响度高 19 dB，抬到 -14 就会把峰值推到 +5 dBTP，
> loudnorm 为了不削波只能少给增益。
>
> 可靠做法（`scripts/mix.py` 就是这么做的）：
> **补静音到画面全长 → 量 → 给静态增益 → 限幅 → 再量 → 再修正**，
> 迭代到误差 0.3 dB 内；每轮都从同一份源素材重新加增益。
> 限幅天花板取 -2 dBFS（真峰比样本峰还高约 1 dB，留 0.5 dB 余量）。
> 详见 [09-声音](09-声音.md) 第 10.5 节。

> **贴音轨时先补静音。** 音轨比画面短时，`-shortest` 会把画面一起截短，
> 而且**不报任何错**——渲出来少一截尾巴很难看出来。
> 用 `apad` 补到画面全长，再核对成片与底版等长。

---

## B9 · 终检清单（可直接贴进项目 README）

作业单第 10 步用这张清单交片，勾完再写"未验事项"——
见[附录-E 实战作业单](附录-E-实战作业单.md)。

```markdown
## 终检

- [ ] 讲解：字幕↔分镜一致；抽五镜过三问；没有只是配图的画面
- [ ] 画与不画：提问/命名/结论没硬配图；没有连着几句画面不变
- [ ] 结构：片名卡在片长 5%–30%；结尾回到开头；最后一屏是片名 + 文献
- [ ] 字幕：每句 ≤ 24 字；停留 3–5 秒；一句最多染一处
- [ ] 画面：字幕区没有别的东西；一镜只有一条小字；颜色含义一致（人看）
- [ ] 节奏：没有硬切；每 20–30 秒一段无字幕纯画面
- [ ] 事实：屏上每个数字和事实表一致；示意的地方写明了
- [ ] 技术：--det 通过；1920×1080 @30fps；没有水印和署名

人工确认项：
- [ ] 静音遮字幕看了一遍
- [ ] 只读字幕读了一遍
- [ ] 颜色语义全片一致（人看）
- [ ] 手机上完整看过一遍

未验事项：
-
```

---

## B10 · 选题候选表模板

```markdown
| 候选 | 标题 | 硬核模型 | 反直觉结论 | 核心画面 | 外观 | 评注 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 |  |  |  |  | C |  |
```

六个候选起步。**核心画面**那一列填不出来的直接淘汰——
填不出来说明还没找到形象。

另外两列也各有一票否决权：**硬核模型**填不出来（只有题目没有道理）、
**反直觉结论**填不出来（观众不会「咦」），都不该开工。

选题的通用方法在[自媒体教程第 4 章](../../Business/Self-Media/04-选题：找到一百个能写的题.md)；
这套教程只多一条 Vibe 知识特有的门槛：**这个概念能不能当场演出来**（第 6 章据此定外观）。
