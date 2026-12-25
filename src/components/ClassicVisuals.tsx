import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { formatNumber } from '@/lib/format'
import type { ClassicResult, ClassicTreeNode } from '@/types'

const CLASSIC_COLORS = ['#ef6a4c', '#1f8a70', '#e6ad32', '#5271c4', '#b25f9f', '#3c9aaf', '#8b6f47', '#d4516c']
const tooltipStyle = { background: '#fbfcf9', border: '1px solid #dce3dc', borderRadius: 8, color: '#203c35', fontSize: 12 }

export function NumericScene({ result }: { result: ClassicResult }) {
  const points = result.points
  if (!points.length) return null
  const W = 720
  const H = 430
  const M = { left: 58, right: 24, top: 26, bottom: 50 }
  const xs = points.map((point) => point[0])
  const ys = points.map((point) => point[1])
  if (result.query) { xs.push(result.query.point[0]); ys.push(result.query.point[1]) }
  const xMin0 = Math.min(...xs)
  const xMax0 = Math.max(...xs)
  const yMin0 = Math.min(...ys)
  const yMax0 = Math.max(...ys)
  const xPad = Math.max((xMax0 - xMin0) * 0.07, 0.5)
  const yPad = Math.max((yMax0 - yMin0) * 0.07, 0.5)
  const xMin = xMin0 - xPad
  const xMax = xMax0 + xPad
  const yMin = yMin0 - yPad
  const yMax = yMax0 + yPad
  const sx = (value: number) => M.left + ((value - xMin) / (xMax - xMin || 1)) * (W - M.left - M.right)
  const sy = (value: number) => H - M.bottom - ((value - yMin) / (yMax - yMin || 1)) * (H - M.top - M.bottom)
  const ticks = Array.from({ length: 5 }, (_, index) => index / 4)
  const labels = result.labels
  const neighborIndices = new Set(result.neighbors?.map((neighbor) => neighbor.index) ?? [])
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="h-auto min-h-[300px] w-full" role="img" aria-label={`${result.algorithm} 实验样本与预测结果`}>
      <rect x={M.left} y={M.top} width={W - M.left - M.right} height={H - M.top - M.bottom} fill="#fbfcf9" />
      {result.boundary && result.boundary.labels.map((row, r) => row.map((label, c) => {
        const x0 = c === 0 ? M.left : sx((result.boundary!.x[c - 1] + result.boundary!.x[c]) / 2)
        const x1 = c === row.length - 1 ? W - M.right : sx((result.boundary!.x[c] + result.boundary!.x[c + 1]) / 2)
        // The backend stores y from low to high, while SVG y grows downwards.
        const y0 = r === result.boundary!.labels.length - 1 ? M.top : sy((result.boundary!.y[r] + result.boundary!.y[r + 1]) / 2)
        const y1 = r === 0 ? H - M.bottom : sy((result.boundary!.y[r - 1] + result.boundary!.y[r]) / 2)
        return <rect key={`${r}-${c}`} x={x0} y={y0} width={Math.max(x1 - x0, 0)} height={Math.max(y1 - y0, 0)} fill={CLASSIC_COLORS[label % CLASSIC_COLORS.length]} fillOpacity={0.105} />
      }))}
      {ticks.map((ratio) => <g key={ratio}>
        <line x1={M.left} x2={W - M.right} y1={M.top + ratio * (H - M.top - M.bottom)} y2={M.top + ratio * (H - M.top - M.bottom)} stroke="#e2e7df" strokeDasharray="3 5" />
        <line x1={M.left + ratio * (W - M.left - M.right)} x2={M.left + ratio * (W - M.left - M.right)} y1={M.top} y2={H - M.bottom} stroke="#e2e7df" strokeDasharray="3 5" />
        <text x={M.left + ratio * (W - M.left - M.right)} y={H - M.bottom + 23} textAnchor="middle" fill="#65736b" fontSize={11}>{formatNumber(xMin + ratio * (xMax - xMin), 1)}</text>
        <text x={M.left - 10} y={H - M.bottom - ratio * (H - M.top - M.bottom) + 4} textAnchor="end" fill="#65736b" fontSize={11}>{formatNumber(yMin + ratio * (yMax - yMin), 1)}</text>
      </g>)}
      {result.query && result.neighbors?.map((neighbor) => <line key={`neighbor-line-${neighbor.index}`} x1={sx(result.query!.point[0])} y1={sy(result.query!.point[1])} x2={sx(points[neighbor.index][0])} y2={sy(points[neighbor.index][1])} stroke="#5271c4" strokeOpacity={0.38} strokeDasharray="4 4" />)}
      {points.map((point, index) => {
        const label = labels[index] ?? 0
        const isTest = result.test_mask?.[index] ?? true
        const noise = label < 0
        const core = result.core_mask?.[index]
        const weight = result.sample_weights?.[index] ?? 0
        const radius = result.sample_weights ? 3 + Math.min(5, Math.sqrt(weight * points.length) * 1.8) : core === false ? 3.2 : isTest ? 5 : 3.6
        const fill = noise ? '#7b8981' : CLASSIC_COLORS[label % CLASSIC_COLORS.length]
        const opacity = result.kind === 'classification' ? isTest ? 0.88 : 0.28 : noise ? 0.45 : 0.78
        if (noise) return <g key={index} transform={`translate(${sx(point[0])} ${sy(point[1])})`} opacity={0.65}><path d="M-4-4L4 4M-4 4L4-4" stroke="#7b8981" strokeWidth={1.5} /><title>样本 {index + 1} · 噪声</title></g>
        return <g key={index}>
          <circle cx={sx(point[0])} cy={sy(point[1])} r={radius + (neighborIndices.has(index) ? 2.5 : 0)} fill={fill} fillOpacity={opacity} stroke={neighborIndices.has(index) ? '#5271c4' : isTest ? '#fbfcf9' : 'none'} strokeWidth={neighborIndices.has(index) ? 2 : 1.2} />
          <title>样本 {index + 1} · {result.kind === 'classification' ? `真实类别 ${result.true_labels?.[index]} · 预测类别 ${label}` : `簇 ${label + 1}`}{result.test_mask ? isTest ? ' · 测试集' : ' · 训练集' : ''}</title>
        </g>
      })}
      {result.centers?.map((center, index) => <g key={`center-${index}`} transform={`translate(${sx(center[0])} ${sy(center[1])})`} pointerEvents="none"><circle r={8} fill="#fbfcf9" stroke={CLASSIC_COLORS[index % CLASSIC_COLORS.length]} strokeWidth={2} /><path d="M-4 0H4M0-4V4" stroke={CLASSIC_COLORS[index % CLASSIC_COLORS.length]} strokeWidth={1.8} /><text x={11} y={-9} fill="#203c35" fontSize={11} fontWeight={700}>C{index + 1}</text></g>)}
      {result.query && <g transform={`translate(${sx(result.query.point[0])} ${sy(result.query.point[1])})`}><circle r={9} fill="#fbfcf9" stroke="#203c35" strokeWidth={1.6} /><path d="M-5 0H5M0-5V5" stroke="#203c35" strokeWidth={2} /><text x={12} y={-11} fill="#203c35" fontSize={12} fontWeight={700}>查询点 · 类别 {result.query.prediction}</text></g>}
      <line x1={M.left} x2={W - M.right} y1={H - M.bottom} y2={H - M.bottom} stroke="#7b8981" />
      <line x1={M.left} x2={M.left} y1={M.top} y2={H - M.bottom} stroke="#7b8981" />
      <text x={W / 2} y={H - 7} textAnchor="middle" fill="#42554c" fontSize={12}>{result.features[0]}</text>
      <text x={16} y={H / 2} textAnchor="middle" fill="#42554c" fontSize={12} transform={`rotate(-90 16 ${H / 2})`}>{result.features[1]}</text>
    </svg>
  )
}

function SingleHistory({ data, dataKey, label, color }: { data: Array<Record<string, number>>; dataKey: string; label: string; color: string }) {
  return <div className="min-w-0"><h3 className="mb-2 text-xs font-medium text-ink-soft">{label}</h3><div className="h-52"><ResponsiveContainer width="100%" height="100%"><LineChart data={data} margin={{ top: 10, right: 12, left: 0, bottom: 0 }}><CartesianGrid stroke="#e2e7df" strokeDasharray="3 5" /><XAxis dataKey="iteration" tick={{ fontSize: 10, fill: '#65736b' }} /><YAxis domain={['auto', 'auto']} tick={{ fontSize: 10, fill: '#65736b' }} width={52} tickFormatter={(value) => formatNumber(Number(value), 2)} /><Tooltip contentStyle={tooltipStyle} formatter={(value) => [formatNumber(Number(value), 5), label]} /><Line isAnimationActive={false} type="monotone" dataKey={dataKey} stroke={color} strokeWidth={2.2} dot={data.length < 35 ? { r: 2, fill: color } : false} /></LineChart></ResponsiveContainer></div></div>
}

export function HistoryPanel({ result }: { result: ClassicResult }) {
  if (!result.history?.length) return null
  const data = result.history
  let series: Array<{ key: string; label: string; color: string }> = []
  if (result.algorithm === 'bp') series = [{ key: 'loss', label: '训练损失', color: '#d9795b' }, { key: 'accuracy', label: '测试准确率', color: '#1f8a70' }]
  else if (result.algorithm === 'adaboost') series = [{ key: 'weighted_error', label: '弱分类器加权错误率', color: '#d9795b' }, { key: 'accuracy', label: '训练准确率', color: '#1f8a70' }]
  else if (result.algorithm === 'k-medoids') series = [{ key: 'sse', label: '中心点目标函数（总距离）', color: '#5271c4' }]
  else if (result.algorithm === 'hierarchical') series = [{ key: 'height', label: result.config.variant === 'diana' ? '每轮分裂的簇直径' : '每轮合并距离', color: '#5271c4' }]
  if (!series.length) return null
  return <div className={`grid gap-5 ${series.length > 1 ? 'lg:grid-cols-2' : ''}`}>{series.map((item) => <SingleHistory key={item.key} data={data} dataKey={item.key} label={item.label} color={item.color} />)}</div>
}

export function ConfusionMatrix({ matrix }: { matrix: number[][] }) {
  return <div className="overflow-x-auto rounded-lg border border-line"><table className="w-full min-w-max border-collapse text-center text-xs"><thead><tr className="bg-mist text-ink-muted"><th className="px-3 py-2 text-left font-medium">真实 ↓ 预测 →</th>{matrix.map((_, index) => <th key={index} className="px-3 py-2 font-medium">类别 {index}</th>)}</tr></thead><tbody>{matrix.map((row, r) => <tr key={r} className="border-t border-line"><th className="bg-mist/60 px-3 py-2 text-left font-medium">类别 {r}</th>{row.map((value, c) => <td key={c} className="px-3 py-2 font-mono" style={{ background: `rgba(79,124,107,${Math.min(0.58, value / Math.max(...row, 1) * 0.58)})`, color: r === c ? '#203c35' : '#9b4f36', fontWeight: r === c ? 700 : 500 }}>{value}</td>)}</tr>)}</tbody></table></div>
}

function DecisionBranch({ node, features, depth = 0 }: { node: ClassicTreeNode; features: string[]; depth?: number }) {
  if (node.leaf) return <li className="list-none py-1.5"><span className="inline-flex rounded-md bg-teal-light px-2.5 py-1 text-xs text-teal-dark">类别 {node.prediction}<span className="ml-2 font-mono opacity-75">n={node.samples}</span></span></li>
  const threshold = node.raw_threshold ?? node.threshold ?? 0
  return <li className="list-none">
    <details open={depth < 2} className="py-1">
      <summary className="cursor-pointer rounded-md px-2 py-1 text-xs text-ink hover:bg-mist"><span className="font-medium">{features[node.feature ?? 0]} ≤ {formatNumber(threshold, 3)}</span><span className="ml-2 text-ink-muted">样本 {node.samples} · 增益 {formatNumber(node.gain, 3)}</span></summary>
      <div className="ml-3 border-l border-line pl-3">
        <p className="mt-1 text-[11px] text-teal">是，进入左分支</p>{node.left && <DecisionBranch node={node.left} features={features} depth={depth + 1} />}
        <p className="mt-1 text-[11px] text-orange-dark">否，进入右分支</p>{node.right && <DecisionBranch node={node.right} features={features} depth={depth + 1} />}
      </div>
    </details>
  </li>
}

export function DecisionTree({ node, features }: { node: ClassicTreeNode; features: string[] }) {
  return <div className="max-h-[430px] overflow-auto rounded-lg bg-mist/45 p-3"><ul className="m-0 p-0"><DecisionBranch node={node} features={features} /></ul><p className="mt-2 border-t border-line pt-2 text-[11px] leading-5 text-ink-muted">阈值显示在当前预处理尺度下；点击节点可折叠或展开子树。</p></div>
}

export function FPTreeView({ node, depth = 0 }: { node: ClassicTreeNode; depth?: number }) {
  return <li className="list-none py-1"><div className="inline-flex rounded-md bg-mist px-2.5 py-1 text-xs"><span className="font-medium text-ink">{node.name}</span><span className="ml-2 font-mono text-teal-dark">{node.count}</span></div>{node.children && node.children.length > 0 && <ul className="ml-4 border-l border-line pl-3">{node.children.map((child, index) => <FPTreeView key={`${child.name}-${index}`} node={child} depth={depth + 1} />)}</ul>}</li>
}
