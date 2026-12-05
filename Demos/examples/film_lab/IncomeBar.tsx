// 在 Remotion 的项目入口注册 Root，再以 IncomeBar 为 composition ID 取帧。
import {AbsoluteFill, Composition, Sequence, interpolate, useCurrentFrame} from 'remotion';

const Bars = ({previous, current}: {previous: number; current: number}) => {
  const frame = useCurrentFrame();
  const growth = interpolate(frame, [0, 30], [0, 1], {extrapolateLeft: 'clamp', extrapolateRight: 'clamp'});
  return <svg viewBox="0 0 1920 1080" aria-label="相邻两期收入，单位万元">
    <g fill="#b5c7d0" fontSize={42} fontFamily="sans-serif">
      <text x={280} y={190}>门店收入 · 万元</text>
      {[0, 50, 100, 150, 200].map(tick => <g key={tick}>
        <text x={260} y={700-tick*2}>{tick}</text>
        <path d={`M390 ${690-tick*2}h1100`} stroke="#596578" />
      </g>)}
      {[previous, current].map((value, i) => {
        const height = 2*value*(i ? growth : 1);
        const x = 630 + 490*i;
        return <g key={i}>
          <rect x={x} y={690-height} width={200} height={height} fill={i ? '#e6c07b' : '#7fb4c9'} />
          <text x={x+50} y={745}>{i ? '本期' : '上期'}</text>
          <text x={x+50} y={670-height}>{value}</text>
        </g>;
      })}
    </g>
  </svg>;
};

const Scene = () => <AbsoluteFill style={{backgroundColor:'#101725'}}>
  <Sequence from={15} durationInFrames={60}><Bars previous={80} current={100} /></Sequence>
</AbsoluteFill>;

export const Root = () => <Composition id="IncomeBar" component={Scene}
  durationInFrames={75} fps={30} width={1920} height={1080} />;
