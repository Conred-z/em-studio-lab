import { useEffect, useRef, useState } from 'react'
import { Database, Download, FileUp, FlaskConical, GitBranch, LoaderCircle, Play, RotateCcw, Settings2 } from 'lucide-react'
import { toast } from 'sonner'
import { algorithmDefinition } from '@/algorithms'
import type { ClassicAlgorithmId } from '@/algorithms'
import { api } from '@/lib/api'
import { downloadBlob, formatNumber } from '@/lib/format'
import type { ClassicConfig, ClassicResult, Dataset, Preset } from '@/types'
import { DataDialog } from './DataDialog'
import { Field, RangeField, SectionTitle, inputClass } from './Controls'
import { ConfusionMatrix, DecisionTree, FPTreeView, HistoryPanel, NumericScene } from './ClassicVisuals'

interface Props {
  algorithm: ClassicAlgorithmId
  presets: Preset[]
}

const SAMPLE_TRANSACTIONS = `牛奶,面包,黄油
牛奶,面包
牛奶,尿布,啤酒
牛奶,黄油
面包,黄油
牛奶,面包,啤酒
牛奶,面包
尿布,啤酒
牛奶,尿布,啤酒,面包
面包,黄油
牛奶,面包,尿布
牛奶,面包`

function defaults(algorithm: ClassicAlgorithmId): ClassicConfig {
  const common = { preprocess: 'zscore', test_ratio: 0.25, seed: 42 }
  if (algorithm === 'apriori' || algorithm === 'fp-tree') return { min_support: 0.25, min_confidence: 0.6, min_lift: 1, max_len: 4 }
  if (algorithm === 'tree') return { ...common, preprocess: 'none', variant: 'id3', max_depth: 4, min_samples: 4, max_thresholds: 16 }
  if (algorithm === 'cart') return { ...common, preprocess: 'none', max_depth: 4, min_samples: 4, max_thresholds: 16 }
  if (algorithm === 'knn') return { ...common, k: 5, metric: 'euclidean', weights: 'distance', query: [0, 0] }
  if (algorithm === 'bp') return { ...common, hidden: 6, learning_rate: 0.1, epochs: 180, l2: 0.0001, activation: 'tanh' }
  if (algorithm === 'adaboost') return { ...common, n_estimators: 25, learning_rate: 0.5 }
  if (algorithm === 'k-medoids') return { preprocess: 'zscore', variant: 'pam', k: 3, max_iter: 40, seed: 42, metric: 'euclidean', max_neighbor: 60, num_local: 3 }
  if (algorithm === 'hierarchical') return { preprocess: 'zscore', variant: 'agnes', k: 3, linkage: 'average', metric: 'euclidean' }
  return { preprocess: 'zscore', eps: 0.45, min_samples: 5, metric: 'euclidean' }
}

function numeric(value: unknown) {
  return typeof value === 'number' && Number.isFinite(value) ? value : null
}

export function ClassicLabView({ algorithm, presets }: Props) {
  const definition = algorithmDefinition(algorithm)
  const association = algorithm === 'apriori' || algorithm === 'fp-tree'
  const supervised = ['tree', 'cart', 'knn', 'bp', 'adaboost'].includes(algorithm)
  const binaryOnly = algorithm === 'bp' || algorithm === 'adaboost'
  const [config, setConfig] = useState<ClassicConfig>(() => defaults(algorithm))
  const [dataset, setDataset] = useState<Dataset | null>(null)
  const [dataOpen, setDataOpen] = useState(false)
  const [loadingData, setLoadingData] = useState(!association)
  const [transactions, setTransactions] = useState(SAMPLE_TRANSACTIONS)
  const [result, setResult] = useState<ClassicResult | null>(null)
  const [busy, setBusy] = useState(false)
  const [dirty, setDirty] = useState(false)
  const [error, setError] = useState('')
  const fileRef = useRef<HTMLInputElement>(null)

  useEffect(() => {
    if (association) return
    let active = true
    setLoadingData(true)
    void api.generate({ preset: binaryOnly ? 'overlap' : 'three_blobs', samples: 240, seed: 42, separation: 1, noise: 1 })
      .then((data) => { if (active) setDataset(data) })
      .catch((reason) => { if (active) setError(reason instanceof Error ? reason.message : '数据载入失败') })
      .finally(() => { if (active) setLoadingData(false) })
    return () => { active = false }
  }, [algorithm, association, binaryOnly])

  const update = (name: string, value: string | number | number[]) => {
    setConfig((current) => ({ ...current, [name]: value }))
    setDirty(true)
  }
  const select = (label: string, name: string, options: Array<{ value: string; label: string }>) => <Field label={label}><select className={inputClass} value={String(config[name])} onChange={(event) => update(name, event.target.value)}>{options.map((option) => <option key={option.value} value={option.value}>{option.label}</option>)}</select></Field>
  const number = (label: string, name: string, min: number, max: number, step = 1) => <Field label={label}><input className={inputClass} type="number" min={min} max={max} step={step} value={Number(config[name])} onChange={(event) => update(name, Number(event.target.value))} /></Field>
  const splitFields = () => <><RangeField label="测试集比例" value={Number(config.test_ratio)} onChange={(value) => update('test_ratio', value)} min={0.1} max={0.5} step={0.05} />{number('模型随机种子', 'seed', 0, 999999)}</>

  const run = async () => {
    setBusy(true)
    setError('')
    try {
      const response = association
        ? await api.classicRun({ algorithm, transactions: transactions.split(/\r?\n/).filter((line) => line.trim()).map((line) => line.split(/[,，;；]/).map((item) => item.trim()).filter(Boolean)), config })
        : await api.classicRun({ algorithm, dataset_id: dataset?.id, features: dataset?.columns.slice(0, 2), config })
      setResult(response)
      setDirty(false)
      toast.success(`${definition.name} 实验已完成`)
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : '实验运行失败')
    } finally { setBusy(false) }
  }

  const loadTransactions = async (file?: File) => {
    if (!file) return
    if (file.size > 1024 * 1024) { setError('事务文件请控制在 1 MB 以内。'); return }
    try { setTransactions(await file.text()); setResult(null); setDirty(true) }
    catch { setError('无法读取该文件，请使用 UTF-8 编码的 CSV 或 TXT。') }
  }

  const classCount = dataset?.true_labels ? new Set(dataset.true_labels).size : 0
  const incompatible = !association && (dataset?.columns.length === 1 || (supervised && classCount < 2) || (binaryOnly && classCount !== 2))
  const canRun = !busy && (association ? transactions.trim().length > 0 : !!dataset && !loadingData && !incompatible)

  const parameterFields = () => {
    if (association) return <div className="space-y-5"><RangeField label="最小支持度" value={Number(config.min_support)} onChange={(value) => update('min_support', value)} min={0.05} max={0.8} step={0.05} /><RangeField label="最小置信度" value={Number(config.min_confidence)} onChange={(value) => update('min_confidence', value)} min={0.1} max={1} step={0.05} /><RangeField label="最小提升度" value={Number(config.min_lift)} onChange={(value) => update('min_lift', value)} min={0} max={3} step={0.1} /><RangeField label="最大项集长度" value={Number(config.max_len)} onChange={(value) => update('max_len', value)} min={2} max={6} /></div>
    if (algorithm === 'tree' || algorithm === 'cart') return <div className="space-y-5">{algorithm === 'tree' && select('分裂准则', 'variant', [{ value: 'id3', label: 'ID3 · 信息增益' }, { value: 'c45', label: 'C4.5 · 增益率' }])}<RangeField label="最大树深" value={Number(config.max_depth)} onChange={(value) => update('max_depth', value)} min={1} max={8} /><RangeField label="最小叶节点样本" value={Number(config.min_samples)} onChange={(value) => update('min_samples', value)} min={2} max={20} /><RangeField label="候选阈值数" value={Number(config.max_thresholds)} onChange={(value) => update('max_thresholds', value)} min={6} max={30} />{splitFields()}</div>
    if (algorithm === 'knn') { const query = Array.isArray(config.query) ? config.query : [0, 0]; return <div className="space-y-5"><RangeField label="邻居数 K" value={Number(config.k)} onChange={(value) => update('k', value)} min={1} max={25} />{select('距离度量', 'metric', [{ value: 'euclidean', label: '欧氏距离' }, { value: 'manhattan', label: '曼哈顿距离' }])}{select('投票权重', 'weights', [{ value: 'distance', label: '距离反比加权' }, { value: 'uniform', label: '等权投票' }])}{splitFields()}<div><span className="mb-2 block text-[13px] font-medium text-ink-soft">单点预测坐标</span><div className="grid grid-cols-2 gap-2">{query.slice(0, 2).map((value, index) => <input key={index} aria-label={`查询点坐标 ${index + 1}`} className={inputClass} type="number" step={0.1} value={value} onChange={(event) => { const next = [...query]; next[index] = Number(event.target.value); update('query', next) }} />)}</div></div></div> }
    if (algorithm === 'bp') return <div className="space-y-5"><RangeField label="隐藏层神经元" value={Number(config.hidden)} onChange={(value) => update('hidden', value)} min={2} max={16} />{select('隐藏层激活函数', 'activation', [{ value: 'tanh', label: 'Tanh' }, { value: 'sigmoid', label: 'Sigmoid' }])}{number('学习率', 'learning_rate', 0.005, 0.8, 0.005)}<RangeField label="训练轮数" value={Number(config.epochs)} onChange={(value) => update('epochs', value)} min={20} max={500} step={20} />{number('L2 正则化', 'l2', 0, 0.1, 0.0001)}{splitFields()}</div>
    if (algorithm === 'adaboost') return <div className="space-y-5"><RangeField label="弱分类器数量" value={Number(config.n_estimators)} onChange={(value) => update('n_estimators', value)} min={1} max={80} />{number('学习率', 'learning_rate', 0.05, 1.5, 0.05)}{splitFields()}<p className="rounded-lg bg-mist p-3 text-xs leading-5 text-ink-muted">基学习器为决策树桩；点的大小映射训练结束时的样本权重。</p></div>
    if (algorithm === 'k-medoids') return <div className="space-y-5">{select('算法变体', 'variant', [{ value: 'pam', label: 'PAM · 最优交换' }, { value: 'clarans', label: 'CLARANS · 随机搜索' }])}<RangeField label="中心点数 K" value={Number(config.k)} onChange={(value) => update('k', value)} min={1} max={8} />{select('距离度量', 'metric', [{ value: 'euclidean', label: '欧氏距离' }, { value: 'manhattan', label: '曼哈顿距离' }])}{config.variant === 'pam' ? <RangeField label="最大交换轮数" value={Number(config.max_iter)} onChange={(value) => update('max_iter', value)} min={1} max={80} /> : <><RangeField label="每轮随机邻居数" value={Number(config.max_neighbor)} onChange={(value) => update('max_neighbor', value)} min={10} max={200} step={10} /><RangeField label="局部搜索次数" value={Number(config.num_local)} onChange={(value) => update('num_local', value)} min={1} max={8} /></>}{number('随机种子', 'seed', 0, 999999)}</div>
    if (algorithm === 'hierarchical') return <div className="space-y-5">{select('算法变体', 'variant', [{ value: 'agnes', label: 'AGNES · 凝聚合并' }, { value: 'diana', label: 'DIANA · 分裂聚类' }])}<RangeField label="目标簇数 K" value={Number(config.k)} onChange={(value) => update('k', value)} min={1} max={8} />{config.variant === 'agnes' && select('簇间距离', 'linkage', [{ value: 'single', label: 'Single · 最短距离' }, { value: 'complete', label: 'Complete · 最长距离' }, { value: 'average', label: 'Average · 平均距离' }])}{select('样本距离', 'metric', [{ value: 'euclidean', label: '欧氏距离' }, { value: 'manhattan', label: '曼哈顿距离' }])}<p className="rounded-lg bg-mist p-3 text-xs leading-5 text-ink-muted">为保持课堂交互流畅，超过 240 条记录时使用固定种子抽样。</p></div>
    return <div className="space-y-5"><RangeField label="邻域半径 ε" value={Number(config.eps)} onChange={(value) => update('eps', value)} min={0.05} max={1.5} step={0.05} /><RangeField label="最小邻域样本 MinPts" value={Number(config.min_samples)} onChange={(value) => update('min_samples', value)} min={2} max={30} />{select('距离度量', 'metric', [{ value: 'euclidean', label: '欧氏距离' }, { value: 'manhattan', label: '曼哈顿距离' }])}<p className="rounded-lg bg-mist p-3 text-xs leading-5 text-ink-muted">灰色叉号为噪声；较小的实心点表示非核心点。</p></div>
  }

  const exportResult = () => {
    if (!result) return
    downloadBlob(JSON.stringify({ system: '数据挖掘基础算法实验室', algorithm: definition.name, exported_at: new Date().toISOString(), result }, null, 2), `${definition.english.replaceAll(' ', '_')}_实验.json`, 'application/json;charset=utf-8')
    toast.success('实验参数与完整结果已导出')
  }

  const metricCards = () => {
    if (!result) return []
    const value = (key: string) => numeric(result.metrics[key])
    const percent = (key: string) => value(key) === null ? '—' : `${formatNumber(value(key)! * 100, 1)}%`
    const count = (key: string) => value(key) === null ? '—' : String(value(key))
    const runtime = `${formatNumber(value('runtime_ms'), 2)} ms`
    if (result.kind === 'association') return [
      ['事务数', count('transactions')], ['不同项目', count('unique_items')], ['频繁项集', count('itemset_count')], ['关联规则', count('rule_count')], ['运行耗时', runtime],
    ]
    if (result.kind === 'classification') return [
      ['测试准确率', percent('accuracy')], ['训练准确率', percent('train_accuracy')], ['测试正确数', `${count('correct_count')} / ${(value('correct_count') ?? 0) + (value('incorrect_count') ?? 0)}`], ['运行耗时', runtime],
    ]
    const third: [string, string] = algorithm === 'dbscan' ? ['噪声样本', count('noise_count')] : algorithm === 'k-medoids' ? ['总距离', formatNumber(value('total_distance'), 2)] : ['合并／分裂轮数', count('iterations')]
    return [['识别簇数', count('clusters')], ['轮廓系数', formatNumber(value('silhouette'), 3)], third, ['运行耗时', runtime]]
  }

  return <>
    <div className="grid grid-cols-1 xl:grid-cols-[292px_minmax(0,1fr)] 2xl:grid-cols-[308px_minmax(0,1fr)]">
      <aside className="parameter-panel border-line bg-paper xl:border-r">
        <div className="space-y-6 p-5">
          <div className="flex items-center gap-3 border-b border-line pb-5"><span className="grid h-10 w-10 place-items-center rounded-xl bg-teal-light text-teal"><Settings2 size={19} /></span><div><h1 className="text-base font-semibold text-ink">{definition.name} 设置</h1><p className="mt-0.5 text-xs text-ink-muted">{definition.english}</p></div></div>
          {association ? <section><SectionTitle>事务数据</SectionTitle><textarea aria-label="事务数据" value={transactions} onChange={(event) => { setTransactions(event.target.value); setDirty(true) }} spellCheck={false} className="min-h-64 w-full resize-y rounded-xl border border-line bg-paper p-3 font-mono text-xs leading-6 text-ink outline-none focus:border-teal focus:ring-2 focus:ring-teal/10" /><p className="mt-2 text-xs leading-5 text-ink-muted">每行一条交易，使用中英文逗号或分号分隔项目。</p><div className="mt-3 flex gap-2"><input ref={fileRef} type="file" accept=".csv,.txt,text/csv,text/plain" className="sr-only" onChange={(event) => void loadTransactions(event.target.files?.[0])} /><button type="button" onClick={() => fileRef.current?.click()} className="action-button flex-1"><FileUp size={14} />读取文件</button><button type="button" title="恢复内置购物篮示例" onClick={() => { setTransactions(SAMPLE_TRANSACTIONS); setDirty(true) }} className="action-button"><RotateCcw size={14} />示例</button></div></section> : <section><SectionTitle>数据与预处理</SectionTitle><button type="button" onClick={() => setDataOpen(true)} className="dataset-picker group"><span className="flex items-start gap-3"><Database size={18} className="mt-0.5 text-teal" /><span className="min-w-0 flex-1"><strong className="block truncate text-sm text-ink">{loadingData ? '正在生成数据…' : dataset?.name ?? '选择实验数据'}</strong><span className="mt-1 block text-xs text-ink-muted">{dataset ? `${dataset.rows} 条 · ${dataset.columns.length} 个数值字段 · ${classCount || '无'} 类标签` : '内置生成器或上传 CSV'}</span></span></span></button><div className="mt-4">{select('数据预处理', 'preprocess', [{ value: 'none', label: '保持原始尺度' }, { value: 'zscore', label: 'Z-score 标准化' }, { value: 'minmax', label: 'Min-Max 缩放' }])}</div>{dataset && <p className="mt-3 text-xs leading-5 text-ink-muted">建模与坐标轴使用前两个字段：{dataset.columns.slice(0, 2).join('、')}。</p>}{incompatible && <p role="alert" className="mt-3 rounded-lg bg-orange-light p-3 text-xs leading-5 text-orange-dark">{dataset?.columns.length === 1 ? '当前页面需要两个数值字段，请重新选择数据。' : binaryOnly ? 'BP 与 AdaBoost 当前需要二分类数据，请选择“重叠双峰”。' : '分类实验需要真实标签，请使用内置带标签数据。'}</p>}</section>}
          <section className="border-t border-line pt-5"><SectionTitle>算法参数</SectionTitle>{parameterFields()}</section>
          <button type="button" disabled={!canRun} onClick={() => void run()} className="initialize-button">{busy ? <LoaderCircle size={17} className="animate-spin" /> : <Play size={17} />}{busy ? '正在运行实验…' : association ? '开始挖掘规则' : '运行当前实验'}</button>
          <p className="text-center text-xs text-ink-muted">Flask + NumPy · 显式算法实现</p>
        </div>
      </aside>

      <main className="workspace-main min-w-0 p-4 md:p-6">
        <div className="flex flex-wrap items-start justify-between gap-4"><div><div className="flex items-center gap-2 text-xs font-medium text-teal"><FlaskConical size={14} />{definition.category} · {definition.english}</div><h1 className="mt-1.5 text-2xl font-semibold text-ink">{definition.name} 实验</h1><p className="mt-2 max-w-3xl text-sm leading-6 text-ink-muted">{definition.description}</p></div>{result && <button type="button" onClick={exportResult} className="action-button"><Download size={15} />导出结果</button>}</div>
        {error && <div role="alert" className="mt-5 rounded-lg border border-orange/30 bg-orange-light px-4 py-3 text-sm text-orange-dark">{error}</div>}
        {dirty && result && <div role="status" className="mt-5 rounded-lg bg-orange-light/70 px-4 py-2.5 text-xs text-orange-dark">参数或数据已修改，右侧仍是上一轮结果；点击“运行当前实验”更新。</div>}
        {!result ? <div className="mt-6 grid min-h-[430px] place-items-center rounded-xl border border-dashed border-line bg-paper p-8 text-center"><div><span className="mx-auto grid h-14 w-14 place-items-center rounded-2xl bg-teal-light text-teal">{busy || loadingData ? <LoaderCircle size={26} className="animate-spin" /> : <GitBranch size={26} />}</span><h2 className="mt-4 text-base font-semibold text-ink">{busy ? '正在执行真实算法计算' : loadingData ? '正在准备默认数据' : '调整左侧参数，开始这次实验'}</h2><p className="mx-auto mt-2 max-w-md text-sm leading-6 text-ink-muted">{association ? '结果会列出频繁项集、支持度、置信度、提升度与完整规则。' : '默认数据已经可复现；也可以从左侧重新生成数据或选择 CSV 文件。'}</p></div></div> : <>
          <div className={`mt-6 grid grid-cols-2 gap-px overflow-hidden rounded-xl border border-line bg-line ${result.kind === 'association' ? 'md:grid-cols-5' : 'md:grid-cols-4'}`}>{metricCards().map(([label, value]) => <div key={label} className="bg-paper px-4 py-3.5"><span className="block text-xs text-ink-muted">{label}</span><strong className="mt-1 block font-mono text-xl font-medium text-ink">{value}</strong></div>)}</div>
          {result.sampled_from && result.sampled_from > result.points.length && <p className="mt-3 text-xs text-ink-muted">为控制计算量，本次从 {result.sampled_from} 条记录中固定抽样 {result.points.length} 条。</p>}

          {result.kind === 'association' ? <div className="mt-5 space-y-5">
            <section className="visual-card rounded-xl border border-line bg-paper p-5"><h2 className="section-heading">各长度频繁项集数量</h2><div className="mt-4 space-y-3">{result.levels?.map((level) => <div key={level.level} className="flex items-center gap-3 text-xs"><span className="w-14 text-ink-muted">L{level.level}</span><div className="h-2 flex-1 overflow-hidden rounded-full bg-mist"><div className="h-full rounded-full bg-teal transition-[width]" style={{ width: `${level.count / Math.max(...(result.levels?.map((item) => item.count) ?? [1]), 1) * 100}%` }} /></div><strong className="w-8 text-right font-mono">{level.count}</strong></div>)}</div></section>
            <div className="grid gap-5 2xl:grid-cols-2">
              <section className="visual-card min-w-0 rounded-xl border border-line bg-paper p-5"><h2 className="section-heading">频繁项集</h2><div className="mt-4 max-h-[430px] overflow-auto rounded-lg border border-line"><table className="w-full min-w-max text-xs"><thead className="sticky top-0 bg-mist text-left text-ink-muted"><tr><th className="px-3 py-2 font-medium">项目集合</th><th className="px-3 py-2 font-medium">次数</th><th className="px-3 py-2 font-medium">支持度</th></tr></thead><tbody>{result.itemsets?.map((row, index) => <tr key={index} className="border-t border-line"><td className="px-3 py-2">{row.items.join('、')}</td><td className="px-3 py-2 font-mono">{row.count}</td><td className="px-3 py-2 font-mono">{formatNumber(row.support * 100, 1)}%</td></tr>)}</tbody></table></div></section>
              <section className="visual-card min-w-0 rounded-xl border border-line bg-paper p-5"><h2 className="section-heading">关联规则</h2>{result.rules?.length ? <div className="mt-4 max-h-[430px] overflow-auto rounded-lg border border-line"><table className="w-full min-w-max text-xs"><thead className="sticky top-0 bg-mist text-left text-ink-muted"><tr><th className="px-3 py-2 font-medium">前件 → 后件</th><th className="px-3 py-2 font-medium">支持度</th><th className="px-3 py-2 font-medium">置信度</th><th className="px-3 py-2 font-medium">提升度</th></tr></thead><tbody>{result.rules.map((rule, index) => <tr key={index} className="border-t border-line"><td className="px-3 py-2">{rule.antecedent.join('、')} → {rule.consequent.join('、')}</td><td className="px-3 py-2 font-mono">{formatNumber(rule.support, 2)}</td><td className="px-3 py-2 font-mono">{formatNumber(rule.confidence, 2)}</td><td className="px-3 py-2 font-mono text-teal-dark">{formatNumber(rule.lift, 2)}</td></tr>)}</tbody></table></div> : <p className="mt-4 rounded-lg bg-mist p-4 text-sm text-ink-muted">没有满足当前阈值的规则，可适当降低支持度、置信度或提升度。</p>}</section>
            </div>
            {result.tree && <section className="visual-card rounded-xl border border-line bg-paper p-5"><h2 className="section-heading">FP 树结构</h2><p className="mt-1 text-xs text-ink-muted">节点旁数字为路径计数；根节点 ∅ 不计为频繁项目。</p><div className="mt-4 max-h-[480px] overflow-auto"><ul className="m-0 p-0"><FPTreeView node={result.tree} /></ul></div></section>}
          </div> : <div className="mt-5 space-y-5">
            <section className="visual-card overflow-hidden rounded-xl border border-line bg-paper"><div className="flex flex-wrap items-center justify-between gap-2 border-b border-line px-4 py-3"><h2 className="text-sm font-semibold text-ink">{result.kind === 'classification' ? '预测结果与决策区域' : '样本与聚类结果'}</h2><span className="text-xs text-ink-muted">{result.kind === 'classification' ? '浅色小点为训练集 · 描边大点为测试集' : '十字为簇中心 · 灰色叉号为噪声'}</span></div><div className="p-2 md:p-4"><NumericScene result={result} /></div>{result.kind === 'clustering' && result.metrics.accuracy !== null && <p className="border-t border-line px-4 py-3 text-xs text-ink-muted">真实标签仅用于事后评估：最佳一一对应后的正确 {String(result.metrics.correct_count)} 条，错误 {String(result.metrics.incorrect_count)} 条，准确率 {formatNumber(Number(result.metrics.accuracy) * 100, 1)}%。</p>}</section>
            {result.history && <section className="visual-card rounded-xl border border-line bg-paper p-5"><HistoryPanel result={result} /></section>}
            <div className="grid gap-5 2xl:grid-cols-2">
              {result.confusion && <section className="visual-card min-w-0 rounded-xl border border-line bg-paper p-5"><h2 className="section-heading">测试集混淆矩阵</h2><div className="mt-4"><ConfusionMatrix matrix={result.confusion} /></div></section>}
              {result.tree && <section className="visual-card min-w-0 rounded-xl border border-line bg-paper p-5"><h2 className="section-heading">决策树结构</h2><div className="mt-4"><DecisionTree node={result.tree} features={result.features} /></div></section>}
              {result.neighbors && <section className="visual-card min-w-0 rounded-xl border border-line bg-paper p-5"><h2 className="section-heading">查询点的最近邻</h2><p className="mt-1 text-xs text-ink-muted">预测类别 {result.query?.prediction} · 按距离从近到远排列</p><div className="mt-4 overflow-x-auto rounded-lg border border-line"><table className="w-full min-w-max text-xs"><thead className="bg-mist text-left"><tr><th className="px-3 py-2 font-medium">样本</th><th className="px-3 py-2 font-medium">真实类别</th><th className="px-3 py-2 font-medium">距离</th></tr></thead><tbody>{result.neighbors.map((neighbor) => <tr key={neighbor.index} className="border-t border-line"><td className="px-3 py-2 font-mono">#{neighbor.index + 1}</td><td className="px-3 py-2">类别 {neighbor.label}</td><td className="px-3 py-2 font-mono">{formatNumber(neighbor.distance, 4)}</td></tr>)}</tbody></table></div></section>}
              {result.estimators && <section className="visual-card min-w-0 rounded-xl border border-line bg-paper p-5"><h2 className="section-heading">弱分类器与贡献</h2><div className="mt-4 max-h-[360px] overflow-auto rounded-lg border border-line"><table className="w-full min-w-max text-xs"><thead className="sticky top-0 bg-mist text-left"><tr><th className="px-3 py-2 font-medium">轮次</th><th className="px-3 py-2 font-medium">划分规则</th><th className="px-3 py-2 font-medium">α</th><th className="px-3 py-2 font-medium">加权错误</th></tr></thead><tbody>{result.estimators.map((estimator, index) => <tr key={index} className="border-t border-line"><td className="px-3 py-2 font-mono">{index + 1}</td><td className="px-3 py-2">{result.features[estimator.feature]} ≤ {formatNumber(estimator.raw_threshold, 2)}{estimator.polarity < 0 ? '（反向）' : ''}</td><td className="px-3 py-2 font-mono">{formatNumber(estimator.alpha, 3)}</td><td className="px-3 py-2 font-mono">{formatNumber(estimator.weighted_error, 3)}</td></tr>)}</tbody></table></div></section>}
              {result.medoids && <section className="visual-card min-w-0 rounded-xl border border-line bg-paper p-5"><h2 className="section-heading">实际中心样本</h2><div className="mt-4 space-y-2">{result.medoids.map((index, cluster) => <div key={index} className="flex items-center justify-between rounded-lg bg-mist px-3 py-2.5 text-xs"><span className="font-medium text-ink">C{cluster + 1} · 样本 #{index + 1}</span><span className="font-mono text-ink-muted">[{result.points[index].map((value) => formatNumber(value, 2)).join(', ')}]</span></div>)}</div></section>}
              {result.merges && <section className="visual-card min-w-0 rounded-xl border border-line bg-paper p-5"><h2 className="section-heading">层次过程记录</h2><div className="mt-4 overflow-x-auto rounded-lg border border-line"><table className="w-full min-w-max text-xs"><thead className="bg-mist text-left"><tr><th className="px-3 py-2 font-medium">轮次</th><th className="px-3 py-2 font-medium">距离／直径</th><th className="px-3 py-2 font-medium">涉及样本</th></tr></thead><tbody>{result.merges.slice(-15).map((merge) => <tr key={merge.iteration} className="border-t border-line"><td className="px-3 py-2 font-mono">{merge.iteration}</td><td className="px-3 py-2 font-mono">{formatNumber(merge.height, 4)}</td><td className="px-3 py-2 font-mono">{merge.size}</td></tr>)}</tbody></table></div>{result.merges.length > 15 && <p className="mt-2 text-xs text-ink-muted">仅显示最后 15 轮，完整过程已包含在导出 JSON 中。</p>}</section>}
              {result.network && <section className="visual-card rounded-xl border border-line bg-paper p-5"><h2 className="section-heading">网络结构</h2><div className="mt-4 flex items-center justify-between gap-2 rounded-lg bg-mist p-4 text-center text-xs"><span>{result.network.input} 个输入</span><span className="text-teal">→</span><span>{result.network.hidden} 个隐藏神经元<br /><small className="text-ink-muted">{result.network.activation}</small></span><span className="text-teal">→</span><span>Sigmoid 输出</span></div><p className="mt-3 text-xs text-ink-muted">共 {result.network.parameters} 个可训练权重与偏置，采用全批量反向传播。</p></section>}
            </div>
          </div>}
        </>}
      </main>
    </div>
    {!association && <DataDialog open={dataOpen} onOpenChange={setDataOpen} presets={presets} onLoad={(data) => { setDataset(data); setResult(null); setDirty(false); setError('') }} />}
  </>
}
