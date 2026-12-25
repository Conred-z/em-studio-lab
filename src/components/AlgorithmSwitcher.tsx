import { ChevronLeft, ChevronRight, ExternalLink, FlaskConical } from 'lucide-react'
import { ALGORITHMS, algorithmDefinition } from '@/algorithms'
import type { AlgorithmCategory, AlgorithmId } from '@/algorithms'
import { inputClass } from './Controls'

interface Props {
  value: AlgorithmId
  onChange: (algorithm: AlgorithmId) => void
}

const categories: AlgorithmCategory[] = ['关联规则', '分类', '聚类']

export function AlgorithmSwitcher({ value, onChange }: Props) {
  const current = algorithmDefinition(value)
  const index = ALGORITHMS.findIndex((algorithm) => algorithm.id === value)
  const move = (direction: number) => onChange(ALGORITHMS[(index + direction + ALGORITHMS.length) % ALGORITHMS.length].id)
  return (
    <section className="border-b border-line bg-paper" aria-label="算法切换">
      <div className="flex flex-col gap-3 px-4 py-3 lg:flex-row lg:items-center lg:px-6">
        <div className="flex min-w-0 flex-wrap items-center gap-2.5">
          <span className="flex items-center gap-2 text-xs font-medium text-ink-muted"><FlaskConical size={15} className="text-teal" />当前算法</span>
          <div className="flex items-center gap-1">
            <button type="button" onClick={() => move(-1)} className="grid h-10 w-8 cursor-pointer place-items-center rounded-lg text-ink-muted transition hover:bg-mist hover:text-ink" aria-label="上一个算法" title="上一个算法"><ChevronLeft size={17} /></button>
            <select aria-label="切换实验算法" value={value} onChange={(event) => onChange(event.target.value as AlgorithmId)} className={`${inputClass} h-10 min-h-10 w-56 py-0 font-medium`}>
              {categories.map((category) => <optgroup key={category} label={category}>{ALGORITHMS.filter((algorithm) => algorithm.category === category).map((algorithm) => <option key={algorithm.id} value={algorithm.id}>{algorithm.name} · {algorithm.english}</option>)}</optgroup>)}
            </select>
            <button type="button" onClick={() => move(1)} className="grid h-10 w-8 cursor-pointer place-items-center rounded-lg text-ink-muted transition hover:bg-mist hover:text-ink" aria-label="下一个算法" title="下一个算法"><ChevronRight size={17} /></button>
          </div>
          <span className={`inline-flex items-center gap-1 rounded-full px-2.5 py-1 text-[11px] ${current.mode === 'external' ? 'bg-orange-light text-orange-dark' : 'bg-teal-light text-teal-dark'}`}>
            {current.mode === 'external' ? <ExternalLink size={11} /> : <FlaskConical size={11} />}{current.mode === 'external' ? '指定外部平台' : '本地真实计算'}
          </span>
          <span className="font-mono text-[11px] text-ink-muted">{String(index + 1).padStart(2, '0')} / 13</span>
        </div>
        <p className="min-w-0 flex-1 text-xs leading-5 text-ink-muted lg:text-right">{current.description}</p>
      </div>
    </section>
  )
}
