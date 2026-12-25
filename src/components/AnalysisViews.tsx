import { useMemo, useState } from 'react'
import type { KeyboardEvent } from 'react'
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { formatNumber } from '@/lib/format'
import type { EMFrame } from '@/types'

const tooltipStyle = { background: '#fbfcf9', border: '1px solid #dce3dc', borderRadius: 8, color: '#203c35', fontSize: 12 }

export function ConvergenceView({ frames, frame }: { frames: EMFrame[]; frame: EMFrame | null }) {
  const data = frames.map((item) => ({ iteration: item.iteration, ll: item.log_likelihood, confidence: item.mean_confidence }))
  const current = frame ?? frames.at(-1) ?? null
  return (
    <div className="grid gap-5 p-5 lg:grid-cols-2">
      <div className="min-w-0">
        <div className="mb-2"><h3 className="text-sm font-semibold text-ink">平均对数似然</h3><p className="mt-1 text-xs text-ink-muted">标准 EM 中应单调不减，曲线变平表示逐渐收敛。</p></div>
        <div className="h-64"><ResponsiveContainer width="100%" height="100%"><LineChart data={data} margin={{ top: 12, right: 12, left: 2, bottom: 2 }}><CartesianGrid stroke="#e2e7df" strokeDasharray="3 5" /><XAxis dataKey="iteration" tick={{ fontSize: 11, fill: '#65736b' }} label={{ value: '迭代次数', position: 'insideBottomRight', offset: -2, fontSize: 11 }} /><YAxis domain={['auto', 'auto']} tick={{ fontSize: 11, fill: '#65736b' }} tickFormatter={(value) => Number(value).toFixed(5)} width={68} /><Tooltip contentStyle={tooltipStyle} formatter={(value) => [formatNumber(Number(value), 5), 'log L']} /><Line isAnimationActive={false} type="monotone" dataKey="ll" stroke="#1f6f5c" strokeWidth={2.4} dot={{ r: 2.5, fill: '#1f6f5c' }} /></LineChart></ResponsiveContainer></div>
      </div>
      <div className="min-w-0">
        <div className="mb-2"><h3 className="text-sm font-semibold text-ink">平均最大责任度</h3><p className="mt-1 text-xs text-ink-muted">越接近 1，样本的硬归属越明确。</p></div>
        <div className="h-64"><ResponsiveContainer width="100%" height="100%"><LineChart data={data} margin={{ top: 12, right: 12, left: 2, bottom: 2 }}><CartesianGrid stroke="#e2e7df" strokeDasharray="3 5" /><XAxis dataKey="iteration" tick={{ fontSize: 11, fill: '#65736b' }} label={{ value: '迭代次数', position: 'insideBottomRight', offset: -2, fontSize: 11 }} /><YAxis domain={['auto', 1]} tick={{ fontSize: 11, fill: '#65736b' }} tickFormatter={(value) => Number(value).toFixed(2)} width={48} /><Tooltip contentStyle={tooltipStyle} formatter={(value) => [formatNumber(Number(value), 4), '平均 max γ']} /><Line isAnimationActive={false} type="monotone" dataKey="confidence" stroke="#5271c4" strokeWidth={2.2} dot={{ r: 2.5, fill: '#5271c4' }} connectNulls /></LineChart></ResponsiveContainer></div>
      </div>
      <div className="flex flex-wrap items-center gap-x-3 gap-y-2 rounded-lg bg-mist px-4 py-3 text-sm text-ink-soft lg:col-span-2"><span className={`rounded px-2 py-1 text-xs font-semibold ${current?.converged ? 'bg-teal-light text-teal-dark' : 'bg-paper text-ink-muted'}`}>{current?.converged ? '已收敛' : '尚未收敛'}</span><span>{current?.stop_reason ?? '等待迭代'}</span><span>第 <strong className="text-ink">{current?.iteration ?? 0}</strong> 次迭代</span><span>似然增量 <strong className="font-mono text-ink">{formatNumber(current?.delta, 6)}</strong></span><span>平均最大责任度 <strong className="font-mono text-ink">{formatNumber(current?.mean_confidence, 3)}</strong></span></div>
    </div>
  )
}

function truthLabel(index: number, trueLabels: number[] | null, labelNames: string[] | null) {
  const label = trueLabels?.[index]
  if (label === undefined) return null
  return labelNames?.[label] ?? String(label)
}

export function AssignmentView({ frame, points, colors, features, trueLabels, labelNames, onSelectPoint }: { frame: EMFrame; points: number[][]; colors: string[]; features: string[]; trueLabels: number[] | null; labelNames: string[] | null; onSelectPoint: (index: number) => void }) {
  const [clusterFilter, setClusterFilter] = useState<number | 'all'>('all')
  const [truthFilter, setTruthFilter] = useState<'all' | 'correct' | 'incorrect'>('all')
  const [query, setQuery] = useState('')
  const [page, setPage] = useState(0)
  const pageSize = 50
  const counts = frame.weights.map((_, k) => frame.labels.filter((label) => label === k).length)
  const hasTruth = trueLabels !== null && frame.correct_mask !== null
  const correctCount = frame.correct_mask?.filter(Boolean).length ?? 0
  const incorrectCount = hasTruth ? points.length - correctCount : 0
  const rows = useMemo(() => {
    const keyword = query.trim().toLowerCase()
    return points.map((_, index) => index).filter((index) => {
      if (clusterFilter !== 'all' && frame.labels[index] !== clusterFilter) return false
      if (truthFilter === 'correct' && !frame.correct_mask?.[index]) return false
      if (truthFilter === 'incorrect' && frame.correct_mask?.[index] !== false) return false
      if (!keyword) return true
      const actual = truthLabel(index, trueLabels, labelNames) ?? ''
      const correctness = frame.correct_mask?.[index] === undefined ? '' : frame.correct_mask[index] ? '一致 正确' : '不一致 错误'
      const searchable = [index + 1, `#${String(index + 1).padStart(3, '0')}`, `c${frame.labels[index] + 1}`, actual, correctness, ...points[index], ...points[index].map((value) => formatNumber(value, 4)), ...features].join(' ').toLowerCase()
      return searchable.includes(keyword)
    })
  }, [clusterFilter, features, frame.correct_mask, frame.labels, labelNames, points, query, trueLabels, truthFilter])
  const pageCount = Math.max(1, Math.ceil(rows.length / pageSize))
  const safePage = Math.min(page, pageCount - 1)
  const visibleRows = rows.slice(safePage * pageSize, safePage * pageSize + pageSize)
  const activate = (event: KeyboardEvent<HTMLTableRowElement>, index: number) => {
    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault()
      onSelectPoint(index)
    }
  }
  return (
    <div className="min-w-0 p-4 md:p-5">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div><h3 className="text-sm font-semibold text-ink">{hasTruth ? '真实值与预测簇对照' : '全部样本的聚类明细'}</h3><p className="mt-1 text-xs leading-5 text-ink-muted">共 {points.length} 条；点击一行可在散点图中定位。</p></div>
        <label className="w-full sm:w-64"><span className="sr-only">搜索聚类明细</span><input value={query} onChange={(event) => { setQuery(event.target.value); setPage(0) }} placeholder="搜索编号、观测值或类别" className="min-h-11 w-full rounded-lg border border-line bg-paper px-3 text-sm text-ink outline-none placeholder:text-ink-muted focus:border-teal focus:ring-2 focus:ring-teal/15" /></label>
      </div>
      <div className="mt-4 flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap gap-1.5" aria-label="按预测簇筛选">
          <button type="button" aria-pressed={clusterFilter === 'all'} onClick={() => { setClusterFilter('all'); setPage(0) }} className={`min-h-11 cursor-pointer rounded-lg px-3 text-xs transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal/25 ${clusterFilter === 'all' ? 'bg-teal-light font-medium text-teal-dark' : 'text-ink-muted hover:bg-mist'}`}>全部 · {points.length}</button>
          {frame.weights.map((_, k) => <button key={k} type="button" aria-pressed={clusterFilter === k} onClick={() => { setClusterFilter(k); setPage(0) }} className={`flex min-h-11 cursor-pointer items-center gap-1.5 rounded-lg px-3 text-xs transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal/25 ${clusterFilter === k ? 'bg-teal-light font-medium text-teal-dark' : 'text-ink-muted hover:bg-mist'}`}><i className="h-2 w-2 rounded-full" style={{ background: colors[k] }} />C{k + 1} · {counts[k]}</button>)}
        </div>
        {hasTruth && <label><span className="sr-only">筛选真实值对照结果</span><select aria-label="筛选真实值对照结果" value={truthFilter} onChange={(event) => { setTruthFilter(event.target.value as 'all' | 'correct' | 'incorrect'); setPage(0) }} className="min-h-11 cursor-pointer rounded-lg border border-line bg-paper px-3 text-xs text-ink-soft outline-none focus:border-teal focus:ring-2 focus:ring-teal/15"><option value="all">全部对照 · {points.length}</option><option value="correct">一致 · {correctCount}</option><option value="incorrect">不一致 · {incorrectCount}</option></select></label>}
      </div>
      <p className="mt-3 text-xs leading-5 text-ink-muted">{hasTruth ? '真实值只用于事后对照，不参与 EM 建模；一致／不一致按真实标签与预测簇的最佳整体对应关系计算。' : '这份数据没有真实值，无法判断预测对错。请上传带类别列的 CSV，或使用上传窗口中的带标签 Iris 示例。'}</p>
      <div className="mt-4 max-w-full overflow-x-auto rounded-lg border border-line">
        <table className="w-full min-w-max border-collapse text-sm">
          <thead><tr className="bg-mist text-left text-xs text-ink-muted"><th className="px-3 py-2.5 font-medium">样本</th>{features.map((feature) => <th key={feature} className="px-3 py-2.5 text-right font-medium">{feature}</th>)}{hasTruth && <th className="px-3 py-2.5 font-medium">真实值</th>}<th className="px-3 py-2.5 font-medium">预测值（簇）</th>{hasTruth && <th className="px-3 py-2.5 font-medium">对照结果</th>}<th className="px-3 py-2.5 text-right font-medium">最大责任度</th></tr></thead>
          <tbody>{visibleRows.map((index) => {
            const responsibilities = frame.responsibilities?.[index]
            const correct = frame.correct_mask?.[index]
            return <tr key={index} onClick={() => onSelectPoint(index)} onKeyDown={(event) => activate(event, index)} tabIndex={0} aria-label={`在散点图中定位样本 ${index + 1}`} className={`cursor-pointer border-t border-line outline-none transition hover:bg-mist focus-visible:bg-mist ${correct === false ? 'bg-orange-light/35' : ''}`}><td className="px-3 py-2.5 font-mono text-xs">#{String(index + 1).padStart(3, '0')}</td>{points[index].map((value, j) => <td key={features[j] ?? j} className="px-3 py-2.5 text-right font-mono text-xs text-ink-soft">{formatNumber(value, 3)}</td>)}{hasTruth && <td className="px-3 py-2.5 text-xs font-medium text-ink">{truthLabel(index, trueLabels, labelNames)}</td>}<td className="px-3 py-2.5"><span className="inline-flex rounded px-2 py-0.5 text-xs font-semibold" style={{ background: `${colors[frame.labels[index]]}18`, color: colors[frame.labels[index]] }}>C{frame.labels[index] + 1}</span></td>{hasTruth && <td className="px-3 py-2.5"><span className={`inline-flex min-w-16 justify-center rounded px-2 py-1 text-xs font-semibold ${correct ? 'bg-teal-light text-teal-dark' : 'bg-orange-light text-orange-dark'}`}>{correct ? '一致' : '不一致'}</span></td>}<td className="px-3 py-2.5 text-right font-mono text-xs text-ink" title={responsibilities ? undefined : '历史帧未保存完整责任度'}>{responsibilities ? formatNumber(Math.max(...responsibilities), 4) : '—'}</td></tr>
          })}</tbody>
        </table>
        {visibleRows.length === 0 && <p className="border-t border-line px-4 py-8 text-center text-sm text-ink-muted">没有匹配的样本，换个关键词或筛选条件试试。</p>}
      </div>
      <div className="mt-4 flex flex-wrap items-center justify-between gap-3">
        <span className="text-xs text-ink-muted">筛选后 {rows.length} 条 · 每页 {pageSize} 条{!frame.responsibilities && ' · 历史帧不显示责任度数值'}</span>
        <div className="flex items-center gap-2"><button type="button" disabled={safePage === 0} onClick={() => setPage(safePage - 1)} className="min-h-11 cursor-pointer rounded-lg border border-line px-3 text-xs text-ink-soft transition hover:bg-mist disabled:cursor-not-allowed disabled:opacity-40">上一页</button><span className="min-w-16 text-center font-mono text-xs text-ink-muted">{safePage + 1} / {pageCount}</span><button type="button" disabled={safePage >= pageCount - 1} onClick={() => setPage(safePage + 1)} className="min-h-11 cursor-pointer rounded-lg border border-line px-3 text-xs text-ink-soft transition hover:bg-mist disabled:cursor-not-allowed disabled:opacity-40">下一页</button></div>
      </div>
    </div>
  )
}
