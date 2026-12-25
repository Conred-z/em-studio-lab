import { ExternalLink, Globe2, RefreshCw } from 'lucide-react'
import { useState } from 'react'
import { EXTERNAL_URLS, algorithmDefinition } from '@/algorithms'
import type { AlgorithmId } from '@/algorithms'

interface Props {
  algorithm: 'naive-bayes' | 'kmeans'
}

export function ExternalPlatformView({ algorithm }: Props) {
  const [loaded, setLoaded] = useState(false)
  const [revision, setRevision] = useState(0)
  const definition = algorithmDefinition(algorithm as AlgorithmId)
  const url = EXTERNAL_URLS[algorithm]
  return (
    <main className="external-platform p-4 md:p-6">
      <div className="mx-auto max-w-[1600px] overflow-hidden rounded-xl border border-line bg-paper shadow-sm">
        <div className="flex flex-col gap-3 border-b border-line px-4 py-3.5 md:flex-row md:items-center md:justify-between md:px-5">
          <div className="flex items-start gap-3">
            <span className="mt-0.5 grid h-9 w-9 shrink-0 place-items-center rounded-lg bg-teal-light text-teal"><Globe2 size={18} /></span>
            <div><h1 className="text-base font-semibold text-ink">{definition.name} · 指定实验平台</h1><p className="mt-1 text-xs leading-5 text-ink-muted">第三方页面独立运行，数据与记录由其自身管理；若嵌入受限，请在新窗口打开。</p></div>
          </div>
          <div className="flex shrink-0 gap-2">
            <button type="button" onClick={() => { setLoaded(false); setRevision((value) => value + 1) }} className="action-button !min-h-10"><RefreshCw size={14} />重新加载</button>
            <a href={url} target="_blank" rel="noreferrer noopener" className="primary-action !min-h-10 no-underline"><ExternalLink size={14} />新窗口打开</a>
          </div>
        </div>
        <div className="relative h-[calc(100dvh-238px)] min-h-[560px] bg-mist/45">
          {!loaded && <div role="status" className="absolute inset-0 z-10 grid place-items-center bg-paper text-sm text-ink-muted"><span className="flex items-center gap-2"><RefreshCw size={17} className="animate-spin text-teal" />正在连接{definition.name}实验平台…</span></div>}
          <iframe key={`${algorithm}-${revision}`} src={url} title={`${definition.name}实验平台`} className="h-full w-full border-0" onLoad={() => setLoaded(true)} loading="eager" referrerPolicy="strict-origin-when-cross-origin" allow="clipboard-read; clipboard-write; downloads" />
        </div>
      </div>
    </main>
  )
}
