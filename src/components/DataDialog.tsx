import { useRef, useState } from 'react'
import { CheckCircle2, Database, FileUp, LoaderCircle, Sparkles } from 'lucide-react'
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { api } from '@/lib/api'
import type { Dataset, Preset } from '@/types'
import { Field, RangeField, inputClass } from './Controls'

interface Props {
  open: boolean
  onOpenChange: (open: boolean) => void
  presets: Preset[]
  onLoad: (dataset: Dataset) => void
}

export function DataDialog({ open, onOpenChange, presets, onLoad }: Props) {
  const [tab, setTab] = useState<'generate' | 'upload'>('generate')
  const [preset, setPreset] = useState('three_blobs')
  const [samples, setSamples] = useState(360)
  const [seed, setSeed] = useState(42)
  const [separation, setSeparation] = useState(1)
  const [noise, setNoise] = useState(1)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [fileName, setFileName] = useState('')
  const [uploadFile, setUploadFile] = useState<File | null>(null)
  const [preview, setPreview] = useState<Dataset | null>(null)
  const [labelChoice, setLabelChoice] = useState('')
  const fileRef = useRef<HTMLInputElement>(null)

  const load = async (loader: () => Promise<Dataset>) => {
    setBusy(true)
    setError('')
    try {
      onLoad(await loader())
      onOpenChange(false)
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : '数据载入失败')
    } finally {
      setBusy(false)
    }
  }

  const parseUpload = async (file: File, labelColumn?: string) => {
    setBusy(true)
    setError('')
    try {
      const parsed = await api.upload(file, labelColumn)
      setPreview(parsed)
      setLabelChoice(parsed.label_column ?? '')
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : '数据载入失败')
    } finally {
      setBusy(false)
    }
  }

  const upload = (file?: File) => {
    if (!file) return
    setFileName(file.name)
    setUploadFile(file)
    setPreview(null)
    void parseUpload(file)
  }

  const loadLabeledIris = async () => {
    setError('')
    try {
      const response = await fetch(`${import.meta.env.BASE_URL}examples/iris-labeled.csv`)
      if (!response.ok) throw new Error('带标签 Iris 示例读取失败')
      const file = new File([await response.blob()], 'iris-labeled.csv', { type: 'text/csv' })
      setFileName(file.name)
      setUploadFile(file)
      setPreview(null)
      await parseUpload(file)
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : '示例数据载入失败')
    }
  }

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-h-[90dvh] overflow-y-auto border-line bg-paper p-0 sm:max-w-2xl" aria-describedby="data-dialog-description">
        <DialogHeader className="border-b border-line px-6 pb-5 pt-6">
          <DialogTitle className="flex items-center gap-2 text-xl text-ink"><Database size={21} className="text-teal" />选择实验数据</DialogTitle>
          <DialogDescription id="data-dialog-description" className="text-ink-muted">生成可控样本，或上传 CSV 后选择数值特征与真实标签。</DialogDescription>
        </DialogHeader>
        <div className="px-6">
          <div className="grid grid-cols-2 rounded-lg bg-mist p-1" role="tablist" aria-label="数据来源">
            <button type="button" role="tab" aria-selected={tab === 'generate'} onClick={() => { setTab('generate'); setError('') }} className={`min-h-11 cursor-pointer rounded-md text-sm font-medium transition ${tab === 'generate' ? 'bg-paper text-ink shadow-sm' : 'text-ink-muted hover:text-ink'}`}><Sparkles size={15} className="mr-2 inline" />内置数据生成器</button>
            <button type="button" role="tab" aria-selected={tab === 'upload'} onClick={() => { setTab('upload'); setError('') }} className={`min-h-11 cursor-pointer rounded-md text-sm font-medium transition ${tab === 'upload' ? 'bg-paper text-ink shadow-sm' : 'text-ink-muted hover:text-ink'}`}><FileUp size={15} className="mr-2 inline" />上传 CSV 文件</button>
          </div>
        </div>
        {tab === 'generate' ? (
          <div className="space-y-5 px-6 pb-6">
            <div className="grid gap-2 sm:grid-cols-2">
              {presets.map((item) => (
                <button key={item.id} type="button" onClick={() => { setPreset(item.id); if (item.id === 'one_dimensional') setSamples(300) }} className={`min-h-20 cursor-pointer rounded-lg border p-3 text-left transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal ${preset === item.id ? 'border-teal bg-teal-light' : 'border-line bg-paper hover:border-ink-muted'}`}>
                  <span className="flex items-center justify-between gap-2 text-sm font-semibold text-ink">{item.name}<span className="font-mono text-xs font-normal text-ink-muted">{item.dimensions}D / {item.clusters} 簇</span></span>
                  <span className="mt-1 block text-xs leading-5 text-ink-muted">{item.description}</span>
                </button>
              ))}
            </div>
            <div className="grid gap-5 sm:grid-cols-2">
              <RangeField label="样本数量" value={samples} onChange={setSamples} min={30} max={1500} step={30} />
              <RangeField label="簇间距离倍数" value={separation} onChange={setSeparation} min={0.6} max={2} step={0.1} unit="×" />
              <RangeField label="噪声标准差倍数" value={noise} onChange={setNoise} min={0.4} max={2} step={0.1} unit="×" />
              <Field label="数据随机种子"><input className={inputClass} type="number" min={0} max={99999} value={seed} onChange={(event) => setSeed(Number(event.target.value))} /></Field>
            </div>
            <button type="button" disabled={busy} onClick={() => void load(() => api.generate({ preset, samples, seed, separation, noise }))} className="flex min-h-11 w-full cursor-pointer items-center justify-center gap-2 rounded-md bg-teal px-4 text-sm font-semibold text-paper transition hover:bg-teal-dark disabled:opacity-60">
              {busy ? <LoaderCircle size={17} className="animate-spin" /> : <Sparkles size={17} />}生成并初始化实验
            </button>
          </div>
        ) : (
          <div className="space-y-5 px-6 pb-6">
            <input ref={fileRef} className="sr-only" type="file" accept=".csv,text/csv" onChange={(event) => upload(event.target.files?.[0])} />
            <button type="button" disabled={busy} onClick={() => fileRef.current?.click()} onDragOver={(event) => event.preventDefault()} onDrop={(event) => { event.preventDefault(); upload(event.dataTransfer.files[0]) }} className={`flex ${preview ? 'min-h-32' : 'min-h-52'} w-full cursor-pointer flex-col items-center justify-center rounded-lg border border-dashed border-teal bg-teal-light/45 px-6 text-center transition hover:bg-teal-light focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal disabled:opacity-60`}>
              {busy ? <LoaderCircle size={28} className="mb-3 animate-spin text-teal" /> : <FileUp size={26} className="mb-3 text-teal" />}
              <span className="text-base font-semibold text-ink">{busy ? '正在解析并识别字段…' : preview ? '更换 CSV 文件' : '点击选择或拖入 CSV 文件'}</span>
              <span className="mt-2 max-w-md text-sm leading-6 text-ink-muted">首行须为字段名；自动识别常见标签名，也可稍后手动选择。支持 UTF-8 / GB18030，最大 6 MB。</span>
              {fileName && <span className="mt-3 rounded bg-paper px-3 py-1 font-mono text-xs text-teal-dark">{fileName}</span>}
            </button>
            <button type="button" disabled={busy} onClick={() => { void loadLabeledIris() }} className="flex min-h-11 w-full cursor-pointer items-center justify-center gap-2 rounded-lg border border-line bg-paper px-3 text-sm text-teal-dark transition hover:bg-teal-light focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal/25 disabled:opacity-50"><Database size={16} />没有真实标签？载入带标签的 Iris 示例</button>

            {preview && <section className="space-y-4 rounded-lg border border-line bg-mist/35 p-4" aria-label="上传数据预览">
              <div className="flex items-start gap-2.5"><CheckCircle2 size={18} className="mt-0.5 shrink-0 text-teal" /><div><h3 className="text-sm font-semibold text-ink">解析完成：{preview.rows} 条记录，{preview.columns.length} 个数值特征</h3><p className="mt-1 text-xs leading-5 text-ink-muted">先确认标签，再进入实验。标签只用于事后评估，不参与 EM 参数估计。</p></div></div>
              <Field label="真实标签列（可选）">
                <select aria-label="选择真实标签列" className={inputClass} value={labelChoice} disabled={busy} onChange={(event) => { if (uploadFile) void parseUpload(uploadFile, event.target.value) }}>
                  <option value="">无真实标签，仅进行聚类</option>
                  {preview.label_columns.map((column) => <option key={column} value={column}>{column}</option>)}
                </select>
              </Field>
              {preview.label_column && preview.label_names ? (
                <p className="rounded-lg bg-teal-light/60 px-3 py-2.5 text-xs leading-5 text-teal-dark">已识别 {preview.label_names.length} 个类别：{preview.label_names.join('、')}。进入实验后可查看真实类别与预测簇的对照。</p>
              ) : (
                <p className="rounded-lg bg-mist px-3 py-2.5 text-xs leading-5 text-ink-muted">当前不评估标签一致率。聚类、责任度、AIC 和 BIC 仍可正常使用；若文件另有类别列，可在上方选择。</p>
              )}
              <div><span className="text-xs font-medium text-ink-muted">参与建模的候选数值字段</span><div className="mt-2 flex flex-wrap gap-1.5">{preview.columns.map((column) => <span key={column} className="rounded-md border border-line bg-paper px-2 py-1 font-mono text-xs text-ink-soft">{column}</span>)}</div></div>
              <button type="button" disabled={busy} onClick={() => { onLoad(preview); onOpenChange(false) }} className="flex min-h-11 w-full cursor-pointer items-center justify-center rounded-md bg-teal px-4 text-sm font-semibold text-paper transition hover:bg-teal-dark disabled:opacity-60">使用这份数据并初始化实验</button>
            </section>}

            <div className="rounded-lg border border-line p-4 text-sm leading-6 text-ink-soft">
              <strong className="text-ink">数据隐私：</strong>文件仅发送到当前计算服务并保存在内存中，不会写入数据库；服务重启或休眠后需重新上传。超过 1,500 条记录会固定随机抽样，标签与样本会按相同顺序保留。
            </div>
          </div>
        )}
        {error && <div role="alert" className="mx-6 mb-6 rounded-md border border-orange/30 bg-orange-light px-4 py-3 text-sm text-orange-dark">{error}</div>}
      </DialogContent>
    </Dialog>
  )
}
