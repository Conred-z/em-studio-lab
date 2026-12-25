export type CovarianceType = 'full' | 'tied' | 'diag' | 'spherical'
export type InitMethod = 'kmeans' | 'random' | 'random_resp' | 'manual'

export interface EMConfig {
  k: number
  covariance_type: CovarianceType
  init_method: InitMethod
  max_iter: number
  tol: number
  reg_covar: number
  seed: number
  n_init: number
  init_iter: number
  criterion: 'absolute' | 'relative'
  empty_action: 'reinit' | 'preserve'
  initial_means: number[][] | null
}

export interface DatasetStats {
  name: string
  mean: number
  std: number
  min: number
  max: number
}

export interface Dataset {
  id: string
  name: string
  source: 'built-in' | 'upload'
  columns: string[]
  points: number[][]
  rows: number
  dropped_rows: number
  true_labels: number[] | null
  label_column: string | null
  label_names: string[] | null
  label_columns: string[]
  preview: number[][]
  stats: DatasetStats[]
}

export interface Preset {
  id: string
  name: string
  description: string
  dimensions: number
  clusters: number
}

export interface EMFrame {
  iteration: number
  log_likelihood: number
  delta: number | null
  weights: number[]
  means: number[][]
  covariances: number[][][]
  labels: number[]
  correct_mask: boolean[] | null
  mean_confidence: number
  mean_entropy: number
  responsibilities?: number[][]
  converged: boolean
  stop_reason: string
}

export interface Metrics {
  aic: number
  bic: number
  icl: number
  entropy: number
  silhouette: number | null
  parameters: number
  runtime_ms: number
  correct_count: number | null
  incorrect_count: number | null
  accuracy: number | null
}

export interface RunResponse {
  session_id: string
  config: EMConfig
  features: string[]
  points: number[][]
  colors: string[]
  frames: EMFrame[]
  frame: EMFrame
  metrics: Metrics
  restarts: number
  selected_restart: number
  selected_seed: number
  preprocess: string
}

export interface SweepItem {
  k: number
  log_likelihood: number
  aic: number
  bic: number
  iterations: number
}

export interface ExperimentRecord {
  id: string
  createdAt: string
  datasetName: string
  datasetId?: string
  config: EMConfig
  features: string[]
  preprocess: string
  iterations: number
  logLikelihood: number
  bic: number
  silhouette: number | null
  converged?: boolean
  stopReason?: string
  saveMode?: 'auto' | 'manual'
  runtimeMs?: number
  correctCount?: number | null
  incorrectCount?: number | null
  accuracy?: number | null
}

export type ClassicConfig = Record<string, string | number | number[]>

export interface ClassicTreeNode {
  leaf?: boolean
  name?: string
  count?: number
  children?: ClassicTreeNode[]
  samples?: number
  prediction?: number
  distribution?: number[]
  impurity?: number
  depth?: number
  feature?: number
  threshold?: number
  raw_threshold?: number
  gain?: number
  left?: ClassicTreeNode
  right?: ClassicTreeNode
}

export interface ClassicResult {
  kind: 'classification' | 'clustering' | 'association'
  algorithm: string
  features: string[]
  config: ClassicConfig
  points: number[][]
  true_labels: number[] | null
  labels: number[]
  test_mask?: boolean[]
  confusion?: number[][]
  metrics: Record<string, number | string | null>
  boundary?: { x: number[]; y: number[]; labels: number[][] } | null
  history?: Array<Record<string, number>>
  tree?: ClassicTreeNode
  query?: { point: number[]; prediction: number; probabilities: number[] }
  neighbors?: Array<{ index: number; distance: number; label: number; point: number[] }>
  estimators?: Array<{ feature: number; threshold: number; raw_threshold: number; polarity: number; alpha: number; weighted_error: number }>
  sample_weights?: number[]
  medoids?: number[]
  centers?: number[][]
  merges?: Array<Record<string, number>>
  core_mask?: boolean[]
  network?: { input: number; hidden: number; output: number; activation: string; parameters: number }
  transactions?: string[][]
  itemsets?: Array<{ items: string[]; count: number; support: number; length: number }>
  rules?: Array<{ antecedent: string[]; consequent: string[]; support: number; confidence: number; lift: number }>
  levels?: Array<{ level: number; count: number }>
  sampled_from?: number
}
