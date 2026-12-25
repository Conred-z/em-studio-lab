import { ChevronRight, Database, FileUp, FlaskConical, SlidersHorizontal } from 'lucide-react'
import type { Dataset, EMConfig } from '@/types'
import { Field, LogSlider, RangeField, SectionTitle, inputClass } from './Controls'

interface Props {
  dataset: Dataset | null
  config: EMConfig
  features: string[]
  dirty: boolean
  busy: boolean
  onOpenData: () => void
  onConfigChange: (config: EMConfig) => void
  onFeaturesChange: (features: string[]) => void
  onInitialize: () => void
}

export function ParameterPanel({ dataset, config, features, dirty, busy, onOpenData, onConfigChange, onFeaturesChange, onInitialize }: Props) {
  const update = (patch: Partial<EMConfig>) => onConfigChange({ ...config, ...patch, initial_means: null })
  const toggleFeature = (feature: string) => {
    if (features.includes(feature)) {
      if (features.length > 1) onFeaturesChange(features.filter((item) => item !== feature))
    } else if (features.length < 8) onFeaturesChange([...features, feature])
  }

  return (
    <aside className="parameter-panel border-line bg-paper xl:border-r">
      <div className="p-5">
        <div className="mb-6 flex items-center gap-3 border-b border-line pb-5">
          <span className="grid h-10 w-10 place-items-center rounded-xl bg-teal-light text-teal"><SlidersHorizontal size={19} /></span>
          <div><h1 className="text-base font-semibold text-ink">实验设置</h1><p className="mt-0.5 text-xs text-ink-muted">选数据，调参数，开始演示</p></div>
        </div>

        <div className="space-y-6">
          <section>
            <SectionTitle>数据与特征</SectionTitle>
            <button type="button" onClick={onOpenData} className="dataset-picker group">
              <span className="flex items-start gap-3"><span className="dataset-icon"><Database size={19} /></span><span className="min-w-0 flex-1"><strong className="block truncate text-sm text-ink">{dataset?.name ?? '正在载入…'}</strong><span className="mt-1 block text-xs text-ink-muted">{dataset ? `${dataset.rows} 条记录 · ${dataset.columns.length} 个数值字段` : '连接计算服务中'}</span></span><FileUp size={15} className="mt-1 text-ink-muted transition group-hover:-translate-y-0.5 group-hover:text-teal" /></span>
            </button>
            {dataset && dataset.dropped_rows > 0 && <p className="mt-2 text-xs leading-5 text-orange-dark">已剔除或抽样处理 {dataset.dropped_rows} 条原始记录。</p>}
            <div className="mt-4">
              <Field label="建模特征" hint={`${features.length} / 8`}>
                <div className="flex flex-wrap gap-2">
                  {dataset?.columns.map((column) => {
                    const active = features.includes(column)
                    return <button key={column} type="button" aria-pressed={active} onClick={() => toggleFeature(column)} className={`feature-chip ${active ? 'feature-chip-active' : ''}`}>{column}</button>
                  })}
                </div>
              </Field>
              <p className="mt-2 text-xs leading-5 text-ink-muted">至少选择一个；高维模型可切换散点图的 X／Y 展示特征。</p>
            </div>
          </section>

          <section className="space-y-5 border-t border-line pt-5">
            <SectionTitle>基础参数</SectionTitle>
            <RangeField label="混合分量数 K" value={config.k} onChange={(k) => update({ k })} min={1} max={8} />
            <Field label="协方差结构"><select className={inputClass} value={config.covariance_type} onChange={(event) => update({ covariance_type: event.target.value as EMConfig['covariance_type'] })}><option value="full">完整 full · 每簇独立椭圆</option><option value="tied">共享 tied · 同形同向</option><option value="diag">对角 diag · 轴对齐椭圆</option><option value="spherical">球形 spherical · 各向同性</option></select></Field>
            <Field label="初始化策略"><select className={inputClass} value={config.init_method} onChange={(event) => update({ init_method: event.target.value as EMConfig['init_method'] })}><option value="random_resp">随机责任度 · 便于观察迭代</option><option value="kmeans">K-means++ · 通常更稳定</option></select></Field>
            <RangeField label="最大迭代次数" value={config.max_iter} onChange={(max_iter) => update({ max_iter })} min={1} max={300} />
            <LogSlider label="收敛阈值 ε" value={config.tol} onChange={(tol) => update({ tol })} min={-8} max={-1} />
            <Field label="随机种子"><input className={inputClass} type="number" min={0} max={999999} value={config.seed} onChange={(event) => update({ seed: Number(event.target.value) })} /></Field>
          </section>

          <button type="button" onClick={onInitialize} disabled={!dataset || busy} className={`initialize-button ${dirty ? 'initialize-button-dirty' : ''}`}><FlaskConical size={17} /><span>{busy ? '正在计算…' : dirty ? '应用并重新开始' : '重新开始实验'}</span><ChevronRight size={16} className="ml-auto" /></button>
        </div>
      </div>
    </aside>
  )
}
