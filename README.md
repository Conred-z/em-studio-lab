# 数据挖掘基础算法实验室 · EM Studio

面向“数据挖掘与算法应用”翻转课堂的 B/S 参数调节与可视化系统，现已整合 **13 组基础算法实验**。本地算法由 **Python / NumPy 显式实现**，不调用现成的聚类器或分类器代替算法过程；React 负责调参、交互与可视化，Flask 负责数据、实验会话与计算接口。朴素贝叶斯与 K-means 按课程要求接入指定第三方实验平台。

项目仓库：[github.com/Conred-z/em-studio-lab](https://github.com/Conred-z/em-studio-lab)

在线系统：[em-studio-lab.onrender.com](https://em-studio-lab.onrender.com)

## 本地启动

在当前工作区中，已有上级目录 `.venv`（Flask + NumPy）时：

```bash
npm install
npm run build
npm run dev
```

浏览器打开 `http://localhost:7100/`。可通过以下方式改变监听地址和端口：

```bash
npm run dev -- --host 127.0.0.1 --port 7100
```

在新环境中，先安装 Node.js 22+ 与 Python 3.12+，再准备依赖：

```bash
npm install
python3 -m pip install -r requirements.txt
npm run build
npm run dev
```

启动器会优先使用 `../.venv/bin/python`，否则使用 `python3`；也可用环境变量 `EM_PYTHON` 指定解释器。`npm run dev` 启动 Flask，由同一端口提供前端静态文件与 `/api` 计算接口。

## 部署到 Render

仓库根目录包含完整的生产部署配置：

- `Dockerfile`：先在 Node.js 阶段执行 `npm ci` 与前端构建，再在 Python 阶段安装 Flask、NumPy 和 Gunicorn。
- `render.yaml`：Render Blueprint，声明免费 Web Service、新加坡区域、健康检查和 GitHub 自动部署。
- Gunicorn 使用 **1 个进程、8 个线程**。EM 会话保存在进程内存中，不能通过增加 Worker 数来扩容，否则逐步请求可能落到没有对应会话的进程。

### 首次部署

1. 登录 Render，选择 **New → Blueprint Instance**。
2. 连接 GitHub 并选择 `Conred-z/em-studio-lab`。
3. Render 会自动识别根目录的 `render.yaml`，确认服务名为 `em-studio-lab`，然后应用配置。
4. 等待镜像构建和服务启动。健康检查地址为 `/api/health`，网页由同一个 `onrender.com` 地址提供。

也可以通过以下入口按 Blueprint 创建服务：

[Deploy to Render](https://render.com/deploy?repo=https://github.com/Conred-z/em-studio-lab)

### 更新与免费版限制

- `render.yaml` 中设置了 `autoDeployTrigger: commit`。向连接的 `main` 分支推送代码后，Render 会自动重新构建和部署。
- 免费服务连续 15 分钟没有访问会休眠，下次访问通常需要约 1 分钟唤醒；课堂演示前建议先打开一次。
- 休眠、重启或重新部署会清空服务端内存中的数据集和 EM 会话，重新选择数据并初始化即可。
- 最近 40 次实验摘要保存在访问者自己的浏览器 `localStorage` 中，不依赖服务端内存；上传的 CSV 不会写入数据库。

## 已实现功能

### 13 组算法切换

顶部按“关联规则 / 分类 / 聚类”分组选择算法，也可用左右箭头顺序切换。每个本地算法都有独立参数、运行结果和可视化；切回 EM 时保留原来的数据、迭代轨迹和实验记录。

| 分组 | 算法页面 | 可调内容与结果 |
| --- | --- | --- |
| 关联规则 | Apriori | 支持度、置信度、提升度、最大项集长度；候选项集与完整规则 |
| 关联规则 | FP-Tree（FP-growth） | 同上，另展示 FP 树结构；可与 Apriori 对照项集和规则 |
| 分类 | ID3 / C4.5 | 信息增益 / 增益率、树深、叶节点样本、候选阈值；树结构与决策区域 |
| 分类 | CART | 基尼指数、树深、叶节点样本、候选阈值；树结构与混淆矩阵 |
| 分类 | kNN | K、欧氏 / 曼哈顿距离、等权 / 距离加权；单点预测与最近邻连线 |
| 分类 | 朴素贝叶斯 | 嵌入课程指定平台，支持刷新和新窗口打开 |
| 分类 | BP 神经网络 | 隐藏神经元、激活函数、学习率、轮数、L2；损失曲线与决策区域 |
| 分类 | AdaBoost | 决策树桩数量、学习率；样本权重、弱分类器贡献与训练曲线 |
| 聚类 | K-means | 嵌入课程指定平台，支持刷新和新窗口打开 |
| 聚类 | K-中心点 | PAM / CLARANS、K、距离、交换或随机搜索参数；实际中心样本 |
| 聚类 | AGNES / DIANA | 凝聚 / 分裂、目标簇数、簇间距离与样本距离；合并 / 分裂过程 |
| 聚类 | DBSCAN | ε、MinPts、距离度量；核心点、边界点、噪声与簇数 |
| 聚类 | EM | 完整 GMM-EM 调参与逐步迭代实验，详见下文 |

本地经典数值算法复用内置数据生成器或 CSV 上传，并固定使用前两个数值字段完成二维教学实验。分类算法显示训练 / 测试准确率、正确 / 错误数和混淆矩阵；聚类算法显示簇数、轮廓系数和真实计算耗时，有标签时另外进行最佳类别对应评估。BP 与 AdaBoost 当前限定二分类，其余分类算法支持多分类。结果可导出含配置、指标、图形数据和过程记录的 JSON。

经典数值算法超过 500 条时固定随机抽样；层次聚类为保证交互性能，超过 240 条时固定抽样。关联规则页支持编辑或读取 UTF-8 CSV / TXT，每次接受 2–300 条事务。

两个外部平台由其作者独立维护，可用性、数据与实验记录不受本系统控制。浏览器或第三方站点禁止嵌入时，可使用页面右上角的“新窗口打开”；本系统不会把外部页面伪装成本地计算结果。

### EM 数据与预处理

- 5 种可控内置数据：三簇椭圆、重叠双峰、各向异性、不均衡样本、一维双峰。
- 样本量、簇间距离、噪声和数据随机种子可调。
- CSV 文件选择 / 拖入，自动识别数值字段，支持 UTF-8 与 GB18030。
- 自动剔除不完整记录；超过 1,500 条时固定随机抽样，保证交互性能。
- 1–8 个建模特征；原始尺度、Z-score、Min-Max。
- 超过二维时使用全部所选特征建模，图中展示前两个特征对应的边缘分布。

### EM 参数

- 混合分量数 K = 1–8。
- 完整、共享、对角、球形四种协方差结构。
- K-means++ + Lloyd、随机样本、随机责任度、手动质心四种初始化。
- 最大迭代次数、绝对 / 相对收敛阈值、协方差正则化。
- 随机种子、1–10 次随机重启、K-means 初始化轮数、空簇处理策略。
- 单步 E→M、连续迭代、运行至收敛、历史时间轴回放与速度调节。
- 多次重启在“运行至收敛”中完整执行并保留最高对数似然结果；逐步模式固定首个种子，便于讲解与复现。

### 可视化与分析

- 二维散点、1σ / 2σ 高斯椭圆、均值十字标记。
- 一维分量密度与总混合密度曲线。
- 软分配置信度着色、真实类别对照、逐样本正确 / 错误标记与责任度检查器。
- 对数似然、平均最大责任度与分类准确率轨迹，以及混合权重堆积轨迹、最不确定样本矩阵。
- 当前 μ / Σ / π 参数表、AIC / BIC / ICL、平均熵、轮廓系数。
- K = 1–6 批量扫描与 BIC 推荐，可一键应用。
- 聚类 CSV 包含样本编号、当前帧预测标签、真实标签、正误标记；最新帧还包含完整责任度。历史帧导出不会混入最新迭代的责任度。
- 完整实验 JSON 包含当前帧、完整轨迹、实际产生轨迹的种子与最佳重启序号，便于课堂复核。
- 显示真实 EM 累计计算耗时，不包含逐步操作之间的等待、逐帧评估或 JSON 序列化；多次重启累计全部候选的计算时间。
- 对含真实标签的内置数据，通过 Hungarian 最佳一一对应统计正确分类数、错误分类数和准确率；真实标签不参与参数估计，无标签上传数据显示为未评估。
- 可在实验台随时手动保存第 0 步或中间进度；运行至收敛也会自动保存。实验记录显示保存方式、迭代步数和收敛状态，重复保存同一步不会生成重复项。
- 最近 40 次实验记录保存在当前浏览器 localStorage；可导出、删除或载入参数。浏览器存储不可用或空间不足时会明确提示。
- 完整算法讲义、MathType 风格 Times New Roman 公式、伪代码与三组一键演示。
- 播放时的 E→M 周期提示、迷你分布与似然端点反馈，以及均值和等高线的平滑位移；系统的“减少动态效果”设置会关闭这些动效。

### 默认演示配置与最佳参数基准

冷启动使用固定的三簇椭圆数据（360 条、数据种子 42、原始尺度），但默认模型配置优先保证迭代过程清晰可见：K = 3、完整协方差、**随机责任度**、最大迭代 100、绝对阈值 `1e-3`、正则化 `1e-2`、模型种子 11、1 次重启、5 轮初始化。实测从第 0 帧连续单步运行，经过 **27 次迭代**达到收敛阈值，最终 **360 条正确、0 条错误**；平均最大责任度由约 0.351 提升至 0.994。页面只初始化到第 0 帧，不会在打开时自动替你跑完。

参数区的“小提示”保留了另一组**最高分类正确率基准配置**，并可一键同时恢复基准数据、原始尺度与完整参数。它通过独立的 `benchmark_default.py` 在同一三簇椭圆基准上比较 251 组候选后确定。选择时首先最大化最佳类别对应后的正确分类数，同分时依次比较迭代次数、重启次数与配置复杂度，不跨预处理方式直接比较对数似然。

最佳基准参数为：K = 3、完整协方差、K-means++、最大迭代 100、绝对阈值 `1e-3`、正则化 `1e-2`、模型种子 42、1 次重启、5 轮初始化。基准复跑结果为 **360 条正确、0 条错误、1 次迭代**，适合直接展示最终分类效果，但不适合观察缓慢迭代。完整搜索过程和前列结果保存在 `benchmark_default_results.json`，可用以下命令复现：

```bash
python benchmark_default.py
```

两组配置的分类结论都只针对上述固定教学基准，不代表任意数据集上的全局最优参数；换用其他数据或预处理方式后应重新评估。

## 系统结构

```text
app/
├── Dockerfile                 # React 构建 + Flask/Gunicorn 生产镜像
├── render.yaml                # Render Blueprint 与自动部署配置
├── server.py                  # Flask API、GMM-EM、数据与 CSV 解析
├── classic_algorithms.py      # 其余 10 个本地算法页面的显式实现
├── server.mjs                 # 本地 npm 启动器，转发 --host / --port
├── test_em.py                 # EM 数值与 API 回归测试
├── test_classic.py            # 经典算法数值与 API 回归测试
├── requirements.txt
├── src/
│   ├── App.tsx                # 算法路由、EM 状态机、导出与记录
│   ├── algorithms.ts          # 13 组算法元数据与外部平台地址
│   ├── types.ts               # API 与实验类型
│   ├── components/
│   │   ├── AlgorithmSwitcher.tsx
│   │   ├── ClassicLabView.tsx
│   │   ├── ClassicVisuals.tsx
│   │   ├── ExternalPlatformView.tsx
│   │   ├── ScatterPlot.tsx
│   │   ├── AnalysisViews.tsx
│   │   ├── ParameterPanel.tsx
│   │   ├── DataDialog.tsx
│   │   ├── Inspector.tsx
│   │   ├── TheoryView.tsx
│   │   └── HistoryView.tsx
│   └── lib/api.ts
└── dist/                      # 生产构建，由 Flask 提供（不提交到 Git）
```

主要接口：

| 接口 | 用途 |
| --- | --- |
| `POST /api/dataset/generate` | 生成内置数据 |
| `POST /api/dataset/upload` | 上传并识别 CSV |
| `POST /api/em/init` | 创建实验会话与第 0 帧 |
| `POST /api/em/step` | 在服务端执行一次真实 E→M |
| `POST /api/em/run` | 多次重启并运行至收敛 |
| `POST /api/em/sweep` | K 值与 AIC/BIC 扫描 |
| `POST /api/classic/run` | 运行关联规则、经典分类或聚类实验 |

## 算法说明

E 步使用 log-sum-exp 计算责任度，避免直接求混合密度时的数值上溢 / 下溢；M 步使用责任度加权估计混合权重、均值和协方差。正则化项为 `λI`。评估指标中的对数似然采用每样本均值，AIC/BIC/ICL 使用总对数似然和对应协方差结构的独立参数数。

EM 模块聚焦于 **GMM-EM**，并未声称覆盖硬币抛掷、伯努利混合、HMM 等其他 EM 模型。上传数据与实验会话只保存在当前计算服务的内存中，服务休眠或重启后需要重新载入；实验记录不含上传的数据文件。

## 验证

```bash
npm run lint
npm run build
npm run test:api
# 也可分别运行：python test_em.py、python test_classic.py
```

EM 测试覆盖四种协方差下的对数似然单调性、责任度归一、空簇重启、参数反标准化、CSV 自动识别、初始化 / 单步 / 收敛 / K 扫描接口。经典算法测试覆盖 Apriori 与 FP-growth 结果一致性、ID3 / C4.5 / CART、kNN 查询、BP 学习曲线、AdaBoost 样本权重与准确率、PAM / CLARANS、AGNES / DIANA、DBSCAN 及接口输入校验。
