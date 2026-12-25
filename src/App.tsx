import { useEffect, useRef, useState } from 'react'
import { BookOpen, Check, CircleStop, Database, FastForward, FlaskConical, History, LoaderCircle, Pause, Play, StepForward } from 'lucide-react'
import { Toaster, toast } from 'sonner'
import { api } from '@/lib/api'
import { covarianceNames, formatNumber, initNames } from '@/lib/format'
import { MAX_EXPERIMENT_RECORDS, readRecords, writeRecords } from '@/lib/records'
import type { Dataset, EMConfig, EMFrame, ExperimentRecord, Metrics, Preset, RunResponse } from '@/types'
import { DataDialog } from '@/components/DataDialog'
import { ParameterPanel } from '@/components/ParameterPanel'
import { ScatterPlot } from '@/components/ScatterPlot'
import { AssignmentView, ConvergenceView } from '@/components/AnalysisViews'
import { Inspector } from '@/components/Inspector'
import { TheoryView } from '@/components/TheoryView'
import { HistoryView } from '@/components/HistoryView'
import { BrandMark } from '@/components/Visuals'
import type { AlgorithmId } from '@/algorithms'
import { AlgorithmSwitcher } from '@/components/AlgorithmSwitcher'
import { ExternalPlatformView } from '@/components/ExternalPlatformView'
import { ClassicLabView } from '@/components/ClassicLabView'

const PREPROCESS = 'none'
const DEMO_CONFIG: EMConfig = {
  k: 3, covariance_type: 'full', init_method: 'random_resp', max_iter: 100,
  tol: 1e-3, reg_covar: 1e-2, seed: 11, n_init: 1, init_iter: 5,
  criterion: 'absolute', empty_action: 'reinit', initial_means: null,
}

function basicConfig(config: EMConfig): EMConfig {
  return {
    ...config,
    init_method: config.init_method === 'kmeans' ? 'kmeans' : 'random_resp',
    reg_covar: 1e-2,
    n_init: 1,
    init_iter: 5,
    criterion: 'absolute',
    empty_action: 'reinit',
    initial_means: null,
  }
}

const DEFAULT_COLORS = ['#ef6a4c', '#1f8a70', '#e6ad32', '#5271c4', '#b25f9f', '#3c9aaf', '#8b6f47', '#d4516c']
const vizTabs = [
  { id: 'cluster', label: '聚类空间' },
  { id: 'convergence', label: '收敛过程' },
  { id: 'assignments', label: '聚类明细' },
] as const

type VizTab = typeof vizTabs[number]['id']
type Page = 'experiment' | 'theory' | 'history'

export default function App() {
  const [page, setPage] = useState<Page>('experiment')
  const [algorithm, setAlgorithm] = useState<AlgorithmId>('em')
  const [presets, setPresets] = useState<Preset[]>([])
  const [dataset, setDataset] = useState<Dataset | null>(null)
  const [config, setConfig] = useState<EMConfig>(DEMO_CONFIG)
  const [features, setFeatures] = useState<string[]>([])
  const [modelFeatures, setModelFeatures] = useState<string[]>([])
  const [dataOpen, setDataOpen] = useState(false)
  const [healthy, setHealthy] = useState<boolean | null>(null)
  const [busy, setBusy] = useState<string | null>(null)
  const [dirty, setDirty] = useState(false)
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(450)
  const [sessionId, setSessionId] = useState('')
  const [points, setPoints] = useState<number[][]>([])
  const [frames, setFrames] = useState<EMFrame[]>([])
  const [currentIndex, setCurrentIndex] = useState(0)
  const [metrics, setMetrics] = useState<Metrics | null>(null)
  const [colors, setColors] = useState(DEFAULT_COLORS)
  const [vizTab, setVizTab] = useState<VizTab>('cluster')
  const [showEllipses, setShowEllipses] = useState(true)
  const [colorByTruth, setColorByTruth] = useState(false)
  const [projection, setProjection] = useState<[number, number]>([0, 1])
  const [selectedPoint, setSelectedPoint] = useState<number | null>(null)
  const [records, setRecords] = useState<ExperimentRecord[]>(readRecords)
  const booted = useRef(false)
  const stepRef = useRef<() => Promise<void>>(async () => {})

  const frame = frames[currentIndex] ?? null
  const previous = currentIndex > 0 ? frames[currentIndex - 1] : null
  const currentCorrectCount = frame?.correct_mask?.reduce((total, value) => total + (value ? 1 : 0), 0) ?? null
  const displayMetrics = metrics && currentCorrectCount !== null && frame?.correct_mask ? {
    ...metrics,
    correct_count: currentCorrectCount,
    incorrect_count: frame.correct_mask.length - currentCorrectCount,
    accuracy: frame.correct_mask.length ? currentCorrectCount / frame.correct_mask.length : null,
  } : metrics

  const updateRecords = (next: ExperimentRecord[]): boolean => {
    try {
      writeRecords(next)
      setRecords(next)
      return true
    } catch {
      toast.error('实验记录未能保存。请检查浏览器存储权限或空间，并使用“导出记录”备份。')
      return false
    }
  }

  const applyResponse = (response: RunResponse, fullRun: boolean) => {
    setSessionId(response.session_id)
    setPoints(response.points)
    setModelFeatures(response.features)
    setColors(response.colors)
    setMetrics(response.metrics)
    const nextFrames = fullRun ? [...response.frames.slice(0, -1), response.frame] : [response.frame]
    setFrames(nextFrames)
    setCurrentIndex(fullRun ? nextFrames.length - 1 : 0)
    setProjection([0, 1])
    setSelectedPoint(null)
    setDirty(false)
  }

  const initializeFor = async (targetDataset: Dataset, targetFeatures: string[], targetConfig: EMConfig, quiet = false) => {
    setBusy('init')
    setPlaying(false)
    try {
      const response = await api.init(targetDataset.id, targetFeatures, PREPROCESS, targetConfig)
      applyResponse(response, false)
      if (!quiet) toast.success('已回到第 0 次迭代，可以开始演示')
    } catch (reason) {
      toast.error(reason instanceof Error ? reason.message : '初始化失败')
    } finally { setBusy(null) }
  }

  const loadDataset = (nextDataset: Dataset, override?: Partial<EMConfig>, quiet = false) => {
    const nextFeatures = nextDataset.columns.slice(0, Math.min(2, nextDataset.columns.length))
    const naturalK = nextDataset.true_labels ? Math.max(...nextDataset.true_labels) + 1 : config.k
    const nextConfig = basicConfig({ ...config, k: naturalK, ...override })
    setDataset(nextDataset)
    setFeatures(nextFeatures)
    setConfig(nextConfig)
    setColorByTruth(false)
    void initializeFor(nextDataset, nextFeatures, nextConfig, quiet)
  }

  useEffect(() => {
    if (booted.current) return
    booted.current = true
    void Promise.all([api.health(), api.presets(), api.generate({ preset: 'three_blobs', samples: 360, seed: 42, separation: 1, noise: 1 })])
      .then(([health, presetList, generated]) => {
        setHealthy(health.status === 'ok')
        setPresets(presetList)
        loadDataset(generated, undefined, true)
      })
      .catch((reason) => { setHealthy(false); toast.error(reason instanceof Error ? reason.message : '无法连接计算服务') })
    // Initial data bootstrap is intentionally run once.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const saveRecord = (id: string, finalFrame: EMFrame, finalMetrics: Metrics): boolean => {
    if (!dataset) return false
    const recordId = `${id}:${finalFrame.iteration}`
    if (records.some((record) => record.id === recordId)) return true
    const record: ExperimentRecord = {
      id: recordId,
      createdAt: new Date().toISOString(),
      datasetName: dataset.name,
      datasetId: dataset.id,
      config,
      features: [...features],
      preprocess: PREPROCESS,
      iterations: finalFrame.iteration,
      logLikelihood: finalFrame.log_likelihood,
      bic: finalMetrics.bic,
      silhouette: finalMetrics.silhouette,
      converged: finalFrame.converged,
      stopReason: finalFrame.stop_reason,
      saveMode: 'auto',
      runtimeMs: finalMetrics.runtime_ms,
      correctCount: finalMetrics.correct_count,
      incorrectCount: finalMetrics.incorrect_count,
      accuracy: finalMetrics.accuracy,
    }
    return updateRecords([record, ...records].slice(0, MAX_EXPERIMENT_RECORDS))
  }

  const stepOnce = async () => {
    if (busy || !frame) return
    if (dirty) { setPlaying(false); toast.warning('请先点击“应用并重新开始”'); return }
    if (currentIndex < frames.length - 1) { setCurrentIndex((index) => index + 1); return }
    if (frame.converged) { setPlaying(false); return }
    setBusy('step')
    try {
      const response = await api.step(sessionId)
      setFrames([...frames, response.frame])
      setCurrentIndex(frames.length)
      setMetrics(response.metrics)
      if (response.frame.converged) {
        setPlaying(false)
        saveRecord(sessionId, response.frame, response.metrics)
        toast.success(response.frame.stop_reason)
      }
    } catch (reason) {
      setPlaying(false)
      toast.error(reason instanceof Error ? reason.message : '迭代失败')
    } finally { setBusy(null) }
  }
  useEffect(() => { stepRef.current = stepOnce })

  useEffect(() => {
    if (!playing || busy || page !== 'experiment') return
    const timer = window.setTimeout(() => { void stepRef.current() }, speed)
    return () => window.clearTimeout(timer)
  }, [playing, busy, currentIndex, speed, page])

  const togglePlay = () => {
    if (playing) { setPlaying(false); return }
    if (dirty) { toast.warning('请先点击“应用并重新开始”'); return }
    if (frame?.converged && frames.length > 1) setCurrentIndex(0)
    setPlaying(true)
  }

  const runToConvergence = async () => {
    if (!dataset || busy) return
    if (dirty) { toast.warning('请先点击“应用并重新开始”'); return }
    setBusy('run')
    setPlaying(false)
    try {
      const response = await api.run(dataset.id, features, PREPROCESS, config)
      applyResponse(response, true)
      saveRecord(response.session_id, response.frame, response.metrics)
      toast.success(`${response.frame.stop_reason}，共 ${response.frame.iteration} 次迭代`)
    } catch (reason) { toast.error(reason instanceof Error ? reason.message : '运行失败') }
    finally { setBusy(null) }
  }

  const loadRecord = async (record: ExperimentRecord) => {
    if (busy) { toast.warning('请等待当前计算完成后再载入记录'); return }
    const nextConfig = basicConfig(record.config)
    const validFeatures = !!dataset && record.features.length > 0
      && record.features.every((feature) => dataset.columns.includes(feature))
    const sameDataset = !!dataset && (record.datasetId
      ? dataset.id === record.datasetId
      : dataset.name === record.datasetName)

    setConfig(nextConfig)
    if (validFeatures) setFeatures([...record.features])
    setPlaying(false)
    setPage('experiment')
    setVizTab('cluster')

    if (!dataset || !validFeatures || !sameDataset) {
      setDirty(true)
      toast.warning(`参数已载入，请先选择记录对应的数据：${record.datasetName}`)
      return
    }

    setDirty(false)
    setBusy('run')
    try {
      const response = await api.run(dataset.id, record.features, PREPROCESS, nextConfig)
      applyResponse(response, true)
      toast.success(`已按记录重新计算，直接显示第 ${response.frame.iteration} 次迭代结果`)
    } catch (reason) {
      toast.error(reason instanceof Error ? reason.message : '记录重新计算失败')
    } finally { setBusy(null) }
  }

  const updateConfig = (next: EMConfig) => { setConfig(basicConfig(next)); setDirty(true); setPlaying(false) }
  const updateFeatures = (next: string[]) => { setFeatures(next); setDirty(true); setPlaying(false); setSelectedPoint(null) }

  const loadDemo = async (kind: 'covariance' | 'local' | 'soft') => {
    setPage('experiment')
    const preset = kind === 'covariance' ? 'anisotropic' : 'overlap'
    const override: Partial<EMConfig> = kind === 'covariance' ? { k: 3, covariance_type: 'full', init_method: 'kmeans' } : kind === 'local' ? { k: 2, init_method: 'random_resp', seed: 7 } : { k: 2, covariance_type: 'full', init_method: 'kmeans' }
    setBusy('data')
    try {
      loadDataset(await api.generate({ preset, samples: 360, seed: 42, separation: 1, noise: 1 }), override, true)
      setVizTab('cluster')
    } catch (reason) { toast.error(reason instanceof Error ? reason.message : '演示载入失败'); setBusy(null) }
  }

  const selectPoint = (index: number) => { setSelectedPoint(index); if (vizTab === 'assignments') setVizTab('cluster') }
  const selectAlgorithm = (next: AlgorithmId) => { setAlgorithm(next); setPage('experiment'); setPlaying(false) }

  return (
    <div className="app-shell min-h-dvh bg-canvas text-ink">
      <header className="sticky top-0 z-20 border-b border-line bg-paper/95 backdrop-blur-md">
        <div className="flex min-h-[68px] flex-col md:flex-row md:items-center">
          <div className="flex min-h-[68px] items-center justify-between px-5 md:w-[304px] md:shrink-0 md:border-r md:border-line xl:w-[292px] 2xl:w-[308px]">
            <button type="button" onClick={() => setPage('experiment')} className="flex cursor-pointer items-center gap-3 rounded-lg text-left focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal/30"><BrandMark /><span><strong className="block whitespace-nowrap text-[15px] font-semibold tracking-normal text-ink">数据挖掘基础算法实验室</strong><span className="mt-0.5 block whitespace-nowrap text-[11px] text-ink-muted">13 组基础算法，逐一动手试试看</span></span></button>
            <span className="hidden items-center gap-1.5 text-xs text-ink-muted min-[360px]:flex md:hidden"><i className={`h-1.5 w-1.5 rounded-full ${healthy === false ? 'bg-orange' : 'bg-teal'}`} />{healthy === false ? '服务离线' : '计算就绪'}</span>
          </div>
          <nav className="flex flex-1 items-center gap-1 px-2 pb-2 md:px-5 md:pb-0" aria-label="主导航">
            {([{ id: 'experiment', label: '实验台', icon: FlaskConical }, ...(algorithm === 'em' ? [{ id: 'theory', label: '算法讲解', icon: BookOpen }, { id: 'history', label: '实验记录', icon: History }] : [])] as const).map((item) => <button key={item.id} type="button" onClick={() => { setPage(item.id as Page); setPlaying(false) }} className={`flex min-h-11 flex-1 cursor-pointer items-center justify-center gap-1.5 whitespace-nowrap rounded-lg px-2 text-sm transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal/25 sm:gap-2 sm:px-4 md:flex-none ${page === item.id ? 'bg-teal-light font-medium text-teal-dark' : 'font-normal text-ink-muted hover:bg-mist hover:text-ink'}`}><item.icon size={16} />{item.label}</button>)}
          </nav>
          <div className="hidden items-center gap-2 px-6 text-xs text-ink-muted md:flex"><span className={`h-2 w-2 rounded-full ${healthy === false ? 'bg-orange' : 'bg-teal'}`} />{healthy === null ? '正在连接' : healthy ? 'NumPy 计算服务' : '计算服务未连接'}</div>
        </div>
      </header>
      <AlgorithmSwitcher value={algorithm} onChange={selectAlgorithm} />

      {algorithm === 'em' && page === 'theory' && <TheoryView onDemo={(kind) => { void loadDemo(kind) }} />}
      {algorithm === 'em' && page === 'history' && (
        <HistoryView
          records={records}
          onLoad={(record) => { void loadRecord(record) }}
          onDelete={(id) => { updateRecords(records.filter((item) => item.id !== id)) }}
          onClear={() => {
            if (window.confirm('确定清空当前浏览器中的全部实验记录吗？')) updateRecords([])
          }}
        />
      )}

      {algorithm === 'em' && page === 'experiment' && <div className="grid grid-cols-1 xl:grid-cols-[292px_minmax(0,1fr)_310px] 2xl:grid-cols-[308px_minmax(0,1fr)_330px]">
        <ParameterPanel dataset={dataset} config={config} features={features} dirty={dirty} busy={busy !== null} onOpenData={() => setDataOpen(true)} onConfigChange={updateConfig} onFeaturesChange={updateFeatures} onInitialize={() => dataset && void initializeFor(dataset, features, config)} />

        <main className="workspace-main min-w-0 p-4 md:p-6">
          <div>
            <h1 className="text-2xl font-semibold tracking-normal text-ink">{dataset?.name ?? '正在准备实验'}</h1>
            <p className="mt-1.5 text-sm text-ink-muted">高斯混合模型 <span className="mx-1.5 text-line">·</span> K = {frame?.weights.length ?? config.k} <span className="mx-1.5 text-line">·</span> {modelFeatures.length || features.length} 维</p>
            <p className="mt-2 text-xs leading-5 text-ink-muted">{covarianceNames[config.covariance_type]} · {initNames[config.init_method]} · 随机种子 {config.seed}</p>
          </div>
          <div className="mt-5 flex flex-wrap items-center justify-between gap-3">
            <span className="flex items-center gap-2 text-xs text-ink-muted"><i className={`h-1.5 w-1.5 rounded-full ${playing ? 'bg-orange' : 'bg-teal'}`} />{busy ? '正在计算' : playing ? '正在逐步更新' : frame?.converged ? '本次实验已完成' : '从第 0 次迭代开始'}</span>
            <div className="flex flex-wrap gap-2">
              <button type="button" onClick={() => { void stepOnce() }} disabled={!frame || busy !== null || !!frame?.converged} className="action-button"><StepForward size={15} />单步</button>
              <button type="button" onClick={togglePlay} disabled={!frame || busy !== null} className="action-button">{playing ? <Pause size={15} /> : <Play size={15} />}{playing ? '暂停' : '连续'}</button>
              <button type="button" onClick={() => { void runToConvergence() }} disabled={!dataset || busy !== null} className="primary-action">{busy === 'run' ? <LoaderCircle size={15} className="animate-spin" /> : <FastForward size={15} />}运行至收敛</button>
            </div>
          </div>

          {dirty && <div role="status" className="mt-4 rounded-lg bg-orange-light/70 px-4 py-2.5 text-xs text-orange-dark">参数已修改，请先点击左侧“应用并重新开始”。</div>}

          <div className="mt-6 grid grid-cols-2 rounded-xl border border-line bg-paper md:grid-cols-4">
            <div className="metric-cell"><span>当前迭代</span><strong key={`iteration-${frame?.iteration ?? 0}-${config.max_iter}`} className="metric-refresh">{String(frame?.iteration ?? 0).padStart(2, '0')}<small> / {config.max_iter}</small></strong></div>
            <div className="metric-cell"><span>平均对数似然</span><strong key={frame?.log_likelihood ?? 'none'} className="metric-refresh">{formatNumber(frame?.log_likelihood, 4)}</strong></div>
            <div className="metric-cell" title="只统计 EM 的实际计算时间，不含操作间隔"><span>运行耗时</span><strong key={metrics?.runtime_ms ?? 'none'} className="metric-refresh">{metrics ? formatNumber(metrics.runtime_ms, 1) : '—'}<small> ms</small></strong></div>
            <div className="metric-cell" title="真实标签只用于事后评估，不代表监督分类准确率"><span>标签一致率</span><strong key={displayMetrics?.accuracy ?? 'none'} className="metric-refresh">{displayMetrics?.accuracy != null ? `${formatNumber(displayMetrics.accuracy * 100, 1)}%` : '未评估'}{displayMetrics?.accuracy != null && <small> {displayMetrics.correct_count} / {(displayMetrics.correct_count ?? 0) + (displayMetrics.incorrect_count ?? 0)}</small>}</strong></div>
          </div>

          <section className="visual-card mt-5 overflow-hidden rounded-xl border border-line bg-paper">
            <div className="border-b border-line px-3 py-2.5">
              <div className="flex flex-wrap gap-1" role="tablist" aria-label="可视化视图">{vizTabs.map((tab) => <button key={tab.id} type="button" role="tab" aria-selected={vizTab === tab.id} onClick={() => setVizTab(tab.id)} className={`min-h-10 cursor-pointer rounded-lg px-3 text-[13px] transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal/25 ${vizTab === tab.id ? 'bg-teal-light font-medium text-teal-dark' : 'font-normal text-ink-muted hover:bg-mist hover:text-ink'}`}>{tab.label}</button>)}</div>
            </div>

            <div key={vizTab} className="view-settle min-h-[360px]">
              {busy === 'init' && !frame ? <div className="flex h-[360px] items-center justify-center text-sm text-ink-muted"><LoaderCircle size={20} className="mr-2 animate-spin text-teal" />正在构建初始模型…</div> : vizTab === 'cluster' ? <div className="h-[360px] p-2 md:h-[480px] md:p-4"><ScatterPlot points={points} frame={frame} features={modelFeatures} colors={colors} trueLabels={dataset?.true_labels ?? null} showEllipses={showEllipses} colorByTruth={colorByTruth} showCorrectness={false} projection={projection} selectedPoint={selectedPoint} onSelectPoint={setSelectedPoint} /></div> : vizTab === 'convergence' ? <ConvergenceView frames={frames} frame={frame} /> : vizTab === 'assignments' && frame ? <AssignmentView key={sessionId} frame={frame} points={points} colors={colors} features={modelFeatures} trueLabels={dataset?.true_labels ?? null} labelNames={dataset?.label_names ?? null} onSelectPoint={selectPoint} /> : null}
            </div>

            <div className="border-t border-line px-4 py-3.5">
              <div className="flex flex-wrap items-center gap-x-4 gap-y-3">
                <span className="whitespace-nowrap font-mono text-xs text-ink-muted">第 <strong className="font-medium text-ink">{currentIndex}</strong> / {Math.max(frames.length - 1, 0)} 步</span>
                <input aria-label="迭代时间轴" className="em-range min-w-28 flex-1" type="range" min={0} max={Math.max(frames.length - 1, 0)} value={currentIndex} onChange={(event) => { setPlaying(false); setCurrentIndex(Number(event.target.value)); setSelectedPoint(null) }} disabled={frames.length < 2} />
                <select aria-label="播放速度" value={speed} onChange={(event) => setSpeed(Number(event.target.value))} className="h-9 rounded-lg border-line bg-paper px-2 font-mono text-xs text-ink outline-none focus:border-teal"><option value={800}>0.5×</option><option value={450}>1×</option><option value={180}>2×</option><option value={60}>4×</option></select>
              </div>
              {vizTab === 'cluster' && <div className="mt-3 flex flex-wrap items-center gap-x-4 gap-y-2 border-t border-line/70 pt-3 text-xs text-ink-muted">
                {modelFeatures.length > 2 && <div className="flex flex-wrap items-center gap-2"><label className="flex items-center gap-2">X 轴<select aria-label="横轴特征" value={projection[0]} onChange={(event) => setProjection([Number(event.target.value), projection[1]])} className="min-h-11 cursor-pointer rounded-lg border border-line bg-paper px-2 text-xs text-ink outline-none focus:border-teal">{modelFeatures.map((feature, index) => <option key={feature} value={index} disabled={index === projection[1]}>{feature}</option>)}</select></label><label className="flex items-center gap-2">Y 轴<select aria-label="纵轴特征" value={projection[1]} onChange={(event) => setProjection([projection[0], Number(event.target.value)])} className="min-h-11 cursor-pointer rounded-lg border border-line bg-paper px-2 text-xs text-ink outline-none focus:border-teal">{modelFeatures.map((feature, index) => <option key={feature} value={index} disabled={index === projection[0]}>{feature}</option>)}</select></label></div>}
                {modelFeatures.length > 1 && <label className="flex min-h-11 cursor-pointer items-center gap-2"><input type="checkbox" className="h-4 w-4 accent-teal" checked={showEllipses} onChange={(event) => setShowEllipses(event.target.checked)} />显示椭圆</label>}
                {dataset?.true_labels && <label className="flex min-h-11 cursor-pointer items-center gap-2"><input type="checkbox" className="h-4 w-4 accent-teal" checked={colorByTruth} onChange={(event) => setColorByTruth(event.target.checked)} />按真实类别着色</label>}
              </div>}
            </div>
          </section>
          <p className="mt-3 text-xs leading-5 text-ink-muted">{vizTab === 'cluster' && modelFeatures.length > 2 ? `当前是 ${modelFeatures.length} 维模型在 ${modelFeatures[projection[0]]} × ${modelFeatures[projection[1]]} 上的二维投影；切换坐标只改变观察角度，不改变模型。` : colorByTruth ? '点的颜色表示真实类别，仅用于事后对照。' : '点的深浅表示归属置信度，十字是均值；点击点可查看责任度。'}</p>
        </main>

        <Inspector frame={frame} previous={previous} colors={colors} points={points} features={modelFeatures} selectedPoint={selectedPoint} playing={playing} />
      </div>}
      {page === 'experiment' && algorithm === 'naive-bayes' && <ExternalPlatformView key="naive-bayes" algorithm="naive-bayes" />}
      {page === 'experiment' && algorithm === 'kmeans' && <ExternalPlatformView key="kmeans" algorithm="kmeans" />}
      {page === 'experiment' && algorithm !== 'em' && algorithm !== 'naive-bayes' && algorithm !== 'kmeans' && <ClassicLabView key={algorithm} algorithm={algorithm} presets={presets} />}

      <DataDialog open={dataOpen} onOpenChange={setDataOpen} presets={presets} onLoad={(data) => loadDataset(data)} />
      <Toaster position="bottom-right" richColors closeButton toastOptions={{ className: 'font-sans' }} />
      {busy === 'data' && <div role="status" className="fixed bottom-4 left-1/2 z-40 flex -translate-x-1/2 items-center gap-3 rounded-lg bg-paper px-5 py-4 text-sm text-ink shadow-xl"><CircleStop size={18} className="animate-pulse text-teal" />正在准备课堂演示…</div>}
      {healthy === false && page === 'experiment' && !dataset && <div className="fixed inset-x-4 bottom-4 z-30 mx-auto max-w-xl rounded-lg border border-orange/30 bg-paper p-4 text-sm text-orange-dark shadow-lg"><Database size={18} className="mr-2 inline" />计算服务未连接，请使用 npm run dev 启动本地服务。<Check size={16} className="ml-2 inline" /></div>}
    </div>
  )
}
