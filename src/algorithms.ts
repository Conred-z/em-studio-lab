export type AlgorithmId =
  | 'apriori' | 'fp-tree' | 'tree' | 'cart' | 'knn' | 'naive-bayes' | 'bp'
  | 'adaboost' | 'kmeans' | 'k-medoids' | 'hierarchical' | 'dbscan' | 'em'

export type ClassicAlgorithmId = Exclude<AlgorithmId, 'naive-bayes' | 'kmeans' | 'em'>
export type AlgorithmCategory = '关联规则' | '分类' | '聚类'

export interface AlgorithmDefinition {
  id: AlgorithmId
  name: string
  english: string
  category: AlgorithmCategory
  description: string
  mode: 'local' | 'external'
}

export const ALGORITHMS: AlgorithmDefinition[] = [
  { id: 'apriori', name: 'Apriori', english: 'Apriori', category: '关联规则', mode: 'local', description: '逐层扩展候选项集，用支持度剪枝并生成关联规则。' },
  { id: 'fp-tree', name: 'FP-Tree', english: 'FP-growth', category: '关联规则', mode: 'local', description: '压缩事务到频繁模式树，通过条件模式基挖掘规则。' },
  { id: 'tree', name: 'ID3 / C4.5', english: 'Decision Tree', category: '分类', mode: 'local', description: '对比信息增益与增益率，观察连续特征如何递归划分。' },
  { id: 'cart', name: 'CART', english: 'Classification Tree', category: '分类', mode: 'local', description: '以基尼指数选择二叉划分，查看树结构和决策区域。' },
  { id: 'knn', name: 'kNN', english: 'k-Nearest Neighbors', category: '分类', mode: 'local', description: '调节邻居数、距离与投票权重，逐个检查最近邻样本。' },
  { id: 'naive-bayes', name: '朴素贝叶斯', english: 'Naive Bayes', category: '分类', mode: 'external', description: '复用指定实验平台，完成训练、评估、预测与报告。' },
  { id: 'bp', name: 'BP 神经网络', english: 'Backpropagation', category: '分类', mode: 'local', description: '显式执行前向传播与反向传播，观察损失和决策边界。' },
  { id: 'adaboost', name: 'AdaBoost', english: 'Adaptive Boosting', category: '分类', mode: 'local', description: '逐轮加入决策树桩，观察样本权重和弱分类器贡献。' },
  { id: 'kmeans', name: 'K-means', english: 'K-means', category: '聚类', mode: 'external', description: '复用指定实验平台，逐步观察簇中心与 SSE 收敛。' },
  { id: 'k-medoids', name: 'K-中心点', english: 'PAM / CLARANS', category: '聚类', mode: 'local', description: '以真实样本为中心，对比 PAM 穷举交换与 CLARANS 随机搜索。' },
  { id: 'hierarchical', name: '层次聚类', english: 'AGNES / DIANA', category: '聚类', mode: 'local', description: '对照自底向上合并与自顶向下分裂的完整过程。' },
  { id: 'dbscan', name: 'DBSCAN', english: 'Density Clustering', category: '聚类', mode: 'local', description: '调节邻域密度，识别核心点、边界点与噪声。' },
  { id: 'em', name: 'EM', english: 'Gaussian Mixture', category: '聚类', mode: 'local', description: '完整的高斯混合软聚类实验，逐步追踪责任度与参数更新。' },
]

export const EXTERNAL_URLS = {
  'naive-bayes': 'https://dkfile.istester.com/jpiter/pusubeiyesishiyanpingtai.html',
  kmeans: 'https://kmeans.yangshi.space/',
} as const

export function algorithmDefinition(id: AlgorithmId) {
  return ALGORITHMS.find((algorithm) => algorithm.id === id) ?? ALGORITHMS.at(-1)!
}
