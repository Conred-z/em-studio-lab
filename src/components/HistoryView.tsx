import { CheckCircle2, Clock3, Download, History, RotateCcw, Trash2 } from 'lucide-react'
import type { ExperimentRecord } from '@/types'
import { covarianceNames, downloadBlob, formatNumber, initNames } from '@/lib/format'
import { MAX_EXPERIMENT_RECORDS } from '@/lib/records'

interface Props {
  records: ExperimentRecord[]
  onLoad: (record: ExperimentRecord) => void
  onDelete: (id: string) => void
  onClear: () => void
}

export function HistoryView({ records, onLoad, onDelete, onClear }: Props) {
  const exportHistory = () => downloadBlob(
    JSON.stringify(records, null, 2),
    `EM实验记录_${new Date().toISOString().slice(0, 10)}.json`,
    'application/json;charset=utf-8',
  )

  return (
    <main className="mx-auto w-full max-w-6xl px-5 py-8 md:px-8">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <div className="mb-2 flex items-center gap-2 text-sm font-semibold text-teal">
            <History size={18} />本地实验档案
            <span className="font-mono text-xs font-normal text-ink-muted">{records.length} / {MAX_EXPERIMENT_RECORDS}</span>
          </div>
          <h1 className="text-3xl font-bold text-ink">实验记录</h1>
          <p className="mt-3 max-w-2xl text-sm leading-7 text-ink-muted">运行至收敛会自动保存。记录不包含上传的数据文件；当前数据匹配时，载入记录会自动重算并直接显示最终结果。</p>
        </div>
        {records.length > 0 && (
          <div className="flex gap-2">
            <button type="button" onClick={exportHistory} className="flex min-h-11 cursor-pointer items-center gap-2 rounded-md border border-line bg-paper px-4 text-sm text-ink transition hover:border-teal focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal/25"><Download size={16} />导出记录</button>
            <button type="button" onClick={onClear} className="flex min-h-11 cursor-pointer items-center gap-2 rounded-md border border-line bg-paper px-4 text-sm text-orange-dark transition hover:border-orange focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-orange/25"><Trash2 size={16} />清空</button>
          </div>
        )}
      </div>

      {records.length === 0 ? (
        <div className="mt-10 flex min-h-72 flex-col items-center justify-center rounded-lg border border-dashed border-line bg-paper p-8 text-center">
          <History size={32} className="mb-4 text-ink-muted" />
          <h2 className="text-lg font-semibold text-ink">还没有保存的实验</h2>
          <p className="mt-2 max-w-md text-sm leading-6 text-ink-muted">返回实验台，运行至收敛即可自动保存实验记录。</p>
        </div>
      ) : (
        <div className="mt-8 overflow-hidden rounded-lg border border-line bg-paper">
          <div className="overflow-x-auto">
            <table className="w-full min-w-max border-collapse text-sm">
              <thead>
                <tr className="bg-mist text-left text-xs text-ink-muted">
                  <th className="px-4 py-3 font-medium">时间 / 数据</th>
                  <th className="px-4 py-3 font-medium">保存状态</th>
                  <th className="px-4 py-3 font-medium">模型配置</th>
                  <th className="px-4 py-3 text-right font-medium">迭代</th>
                  <th className="px-4 py-3 text-right font-medium">log L</th>
                  <th className="px-4 py-3 text-right font-medium">BIC</th>
                  <th className="px-4 py-3 text-right font-medium">Silhouette</th>
                  <th className="px-4 py-3 text-right font-medium">操作</th>
                </tr>
              </thead>
              <tbody>
                {records.map((record) => {
                  const converged = record.converged ?? true
                  return (
                    <tr key={record.id} className="border-t border-line align-top">
                      <td className="px-4 py-4">
                        <div className="font-medium text-ink">{record.datasetName}</div>
                        <div className="mt-1 font-mono text-xs text-ink-muted">{new Date(record.createdAt).toLocaleString('zh-CN', { hour12: false })}</div>
                      </td>
                      <td className="px-4 py-4">
                        <div className={`flex items-center gap-1.5 text-xs font-medium ${converged ? 'text-teal' : 'text-orange-dark'}`}>
                          {converged ? <CheckCircle2 size={14} /> : <Clock3 size={14} />}
                          {converged ? '已收敛' : '进行中'}
                        </div>
                        <div className="mt-1 text-xs text-ink-muted">{record.saveMode === 'manual' ? '手动保存' : '自动保存'}</div>
                      </td>
                      <td className="px-4 py-4">
                        <div className="font-semibold text-ink">K = {record.config.k} · {covarianceNames[record.config.covariance_type]}</div>
                        <div className="mt-1 text-xs text-ink-muted">{initNames[record.config.init_method]} · seed {record.config.seed} · {record.preprocess}</div>
                      </td>
                      <td className="px-4 py-4 text-right font-mono">{record.iterations}</td>
                      <td className="px-4 py-4 text-right font-mono">{formatNumber(record.logLikelihood, 3)}</td>
                      <td className="px-4 py-4 text-right font-mono">{formatNumber(record.bic, 2)}</td>
                      <td className="px-4 py-4 text-right font-mono">{formatNumber(record.silhouette, 3)}</td>
                      <td className="px-4 py-4">
                        <div className="flex justify-end gap-1">
                          <button type="button" title="数据匹配时自动重新计算并显示最终结果" onClick={() => onLoad(record)} className="flex min-h-10 cursor-pointer items-center gap-1 whitespace-nowrap rounded px-2 text-xs font-medium text-teal transition hover:bg-teal-light focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal/25"><RotateCcw size={14} />载入并显示结果</button>
                          <button type="button" title="删除此记录" aria-label={`删除 ${record.datasetName} 的实验记录`} onClick={() => onDelete(record.id)} className="flex min-h-10 w-10 cursor-pointer items-center justify-center rounded text-ink-muted transition hover:bg-orange-light hover:text-orange-dark focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-orange/25"><Trash2 size={15} /></button>
                        </div>
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}
      <p className="mt-4 text-xs leading-5 text-ink-muted">最多保留最近 {MAX_EXPERIMENT_RECORDS} 条。清除浏览器数据会删除这些记录，需要长期备份时请使用“导出记录”。</p>
    </main>
  )
}
