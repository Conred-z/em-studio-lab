import type { ExperimentRecord } from '@/types'

export const RECORDS_STORAGE_KEY = 'em-studio-records'
export const MAX_EXPERIMENT_RECORDS = 40

function isExperimentRecord(value: unknown): value is ExperimentRecord {
  if (!value || typeof value !== 'object') return false
  const record = value as Partial<ExperimentRecord>
  return typeof record.id === 'string'
    && typeof record.createdAt === 'string'
    && typeof record.datasetName === 'string'
    && Array.isArray(record.features)
    && record.features.every((feature) => typeof feature === 'string')
    && typeof record.preprocess === 'string'
    && typeof record.iterations === 'number'
    && typeof record.logLikelihood === 'number'
    && typeof record.bic === 'number'
    && (typeof record.silhouette === 'number' || record.silhouette === null)
    && typeof record.config === 'object'
    && record.config !== null
    && typeof record.config.k === 'number'
    && typeof record.config.covariance_type === 'string'
    && typeof record.config.init_method === 'string'
}

export function readRecords(): ExperimentRecord[] {
  try {
    const parsed: unknown = JSON.parse(localStorage.getItem(RECORDS_STORAGE_KEY) ?? '[]')
    return Array.isArray(parsed) ? parsed.filter(isExperimentRecord).slice(0, MAX_EXPERIMENT_RECORDS) : []
  } catch {
    return []
  }
}

export function writeRecords(records: ExperimentRecord[]): void {
  localStorage.setItem(RECORDS_STORAGE_KEY, JSON.stringify(records))
}
