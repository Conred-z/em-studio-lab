import { ArrowRight, BookOpen, Braces, Sigma } from 'lucide-react'
import { MathFormula } from './MathFormula'

export function TheoryView({ onDemo }: { onDemo: (kind: 'covariance' | 'local' | 'soft') => void }) {
  return (
    <main className="mx-auto w-full max-w-6xl px-5 py-8 md:px-8">
      <div className="max-w-3xl">
        <div className="mb-3 flex items-center gap-2 text-sm font-semibold text-teal"><BookOpen size={18} />翻转课堂 · 算法讲义</div>
        <h1 className="text-3xl font-bold tracking-tight text-ink md:text-4xl">EM：在不确定的归属中估计参数</h1>
        <p className="mt-4 text-base leading-8 text-ink-soft">期望最大化算法（Expectation–Maximization，EM）用于含隐变量模型的参数估计。本系统聚焦高斯混合模型（Gaussian Mixture Model，GMM）：E 步计算样本属于各分量的后验概率，M 步据此更新参数，两步交替进行，直至满足停止条件。</p>
      </div>

      <div className="mt-8 grid gap-5 md:grid-cols-3">
        <button type="button" onClick={() => onDemo('soft')} className="group cursor-pointer rounded-lg border border-line bg-paper p-5 text-left transition hover:border-teal focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal"><span className="text-sm font-semibold text-teal">演示 01 · 软分配</span><h2 className="mt-2 text-lg font-semibold text-ink">重叠样本属于谁？</h2><p className="mt-2 text-sm leading-6 text-ink-muted">用重叠双峰观察责任度，而不是只看硬标签。</p><span className="mt-4 flex items-center gap-1 text-xs font-semibold text-ink">载入演示 <ArrowRight size={14} className="transition-transform group-hover:translate-x-1" /></span></button>
        <button type="button" onClick={() => onDemo('covariance')} className="group cursor-pointer rounded-lg border border-line bg-paper p-5 text-left transition hover:border-teal focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal"><span className="text-sm font-semibold text-teal">演示 02 · 模型结构</span><h2 className="mt-2 text-lg font-semibold text-ink">协方差如何改变椭圆？</h2><p className="mt-2 text-sm leading-6 text-ink-muted">对比完整、共享、对角和球形协方差的表达能力。</p><span className="mt-4 flex items-center gap-1 text-xs font-semibold text-ink">载入演示 <ArrowRight size={14} className="transition-transform group-hover:translate-x-1" /></span></button>
        <button type="button" onClick={() => onDemo('local')} className="group cursor-pointer rounded-lg border border-line bg-paper p-5 text-left transition hover:border-teal focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal"><span className="text-sm font-semibold text-teal">演示 03 · 局部最优</span><h2 className="mt-2 text-lg font-semibold text-ink">随机种子会改变答案</h2><p className="mt-2 text-sm leading-6 text-ink-muted">使用随机初始化，观察多次重启为何有价值。</p><span className="mt-4 flex items-center gap-1 text-xs font-semibold text-ink">载入演示 <ArrowRight size={14} className="transition-transform group-hover:translate-x-1" /></span></button>
      </div>

      <div className="mt-10 grid gap-8 lg:grid-cols-[minmax(0,1.45fr)_minmax(280px,0.75fr)]">
        <article className="space-y-10">
          <section>
            <h2 className="border-b border-line pb-3 text-xl font-bold text-ink">一、从高斯混合模型开始</h2>
            <p className="mt-4 text-[15px] leading-8 text-ink-soft">设观测数据为 <MathFormula>{String.raw`X=\{\boldsymbol{x}_n\}_{n=1}^{N}`}</MathFormula>，其中 <MathFormula>{String.raw`\boldsymbol{x}_n\in\mathbb{R}^{d}`}</MathFormula>。隐变量 <MathFormula>{String.raw`z_n\in\{1,\ldots,K\}`}</MathFormula> 表示样本来自哪个分量，但它无法直接观测。每个分量具有混合权重 <MathFormula>{String.raw`\pi_k`}</MathFormula>、均值 <MathFormula>{String.raw`\boldsymbol{\mu}_k`}</MathFormula> 和协方差 <MathFormula>{String.raw`\boldsymbol{\Sigma}_k`}</MathFormula>，共同构成参数 <MathFormula>{String.raw`\theta=\{\pi_k,\boldsymbol{\mu}_k,\boldsymbol{\Sigma}_k\}_{k=1}^{K}`}</MathFormula>。</p>
            <MathFormula display>{String.raw`p(\boldsymbol{x}_n\mid\theta)=\sum_{k=1}^{K}\pi_k\,\mathcal{N}(\boldsymbol{x}_n\mid\boldsymbol{\mu}_k,\boldsymbol{\Sigma}_k),\qquad \pi_k\geq 0,\quad \sum_{k=1}^{K}\pi_k=1`}</MathFormula>
            <p className="mt-4 text-[15px] leading-8 text-ink-soft">单个高斯分量的密度为：</p>
            <MathFormula display>{String.raw`\mathcal{N}(\boldsymbol{x}\mid\boldsymbol{\mu},\boldsymbol{\Sigma})=\frac{1}{(2\pi)^{d/2}\lvert\boldsymbol{\Sigma}\rvert^{1/2}}\exp\!\left[-\frac{1}{2}(\boldsymbol{x}-\boldsymbol{\mu})^{\mathsf T}\boldsymbol{\Sigma}^{-1}(\boldsymbol{x}-\boldsymbol{\mu})\right]`}</MathFormula>
            <p className="mt-4 text-[15px] leading-8 text-ink-soft">若所有样本独立，观测数据对数似然为：</p>
            <MathFormula display>{String.raw`\ell(\theta)=\log p(X\mid\theta)=\sum_{n=1}^{N}\log\!\left[\sum_{k=1}^{K}\pi_k\,\mathcal{N}(\boldsymbol{x}_n\mid\boldsymbol{\mu}_k,\boldsymbol{\Sigma}_k)\right]`}</MathFormula>
            <p className="mt-3 text-sm leading-7 text-ink-muted">求和位于对数内部，各分量的参数相互耦合，通常不能直接得到闭式最优解。EM 引入隐变量的后验分布，把困难的原问题转化为可交替求解的两步。</p>
          </section>

          <section>
            <h2 className="border-b border-line pb-3 text-xl font-bold text-ink">二、完整数据与辅助函数</h2>
            <p className="mt-4 text-[15px] leading-8 text-ink-soft">如果 <MathFormula>{String.raw`z_n`}</MathFormula> 已知，就可以按分量分别估计均值和协方差。完整数据似然可写为：</p>
            <MathFormula display>{String.raw`p(X,Z\mid\theta)=\prod_{n=1}^{N}\prod_{k=1}^{K}\left[\pi_k\,\mathcal{N}(\boldsymbol{x}_n\mid\boldsymbol{\mu}_k,\boldsymbol{\Sigma}_k)\right]^{\mathbb{I}(z_n=k)}`}</MathFormula>
            <p className="mt-4 text-[15px] leading-8 text-ink-soft">实际上 <MathFormula>{String.raw`Z`}</MathFormula> 未知，因此用当前参数 <MathFormula>{String.raw`\theta^{(t)}`}</MathFormula> 下的后验分布对完整数据对数似然求期望，得到辅助函数 <MathFormula>{String.raw`Q`}</MathFormula>：</p>
            <MathFormula display>{String.raw`Q(\theta\mid\theta^{(t)})=\mathbb{E}_{Z\mid X,\theta^{(t)}}\!\left[\log p(X,Z\mid\theta)\right]=\sum_{n=1}^{N}\sum_{k=1}^{K}\gamma_{nk}^{(t)}\left[\log\pi_k+\log\mathcal{N}(\boldsymbol{x}_n\mid\boldsymbol{\mu}_k,\boldsymbol{\Sigma}_k)\right]`}</MathFormula>
            <div className="mt-4 grid gap-3 sm:grid-cols-2">
              <div className="rounded-lg bg-teal-light/70 p-4 text-sm leading-7 text-ink-soft"><strong className="block text-ink">E 步 · Expectation</strong>固定参数，计算责任度 <MathFormula>{String.raw`\gamma_{nk}^{(t)}`}</MathFormula>，从而确定当前的 <MathFormula>{String.raw`Q`}</MathFormula> 函数。</div>
              <div className="rounded-lg bg-orange-light/55 p-4 text-sm leading-7 text-ink-soft"><strong className="block text-ink">M 步 · Maximization</strong>固定责任度，求 <MathFormula>{String.raw`\theta^{(t+1)}=\arg\max_{\theta}Q(\theta\mid\theta^{(t)})`}</MathFormula>。</div>
            </div>
          </section>

          <section>
            <h2 className="border-b border-line pb-3 text-xl font-bold text-ink">三、E 步：计算责任度</h2>
            <p className="mt-4 text-[15px] leading-8 text-ink-soft">责任度就是在已知样本和当前参数时，样本来自第 <MathFormula>{String.raw`k`}</MathFormula> 个分量的条件概率。分子是该分量的加权密度，分母是所有分量的加权密度之和：</p>
            <MathFormula display>{String.raw`\gamma_{nk}^{(t)}=p(z_n=k\mid\boldsymbol{x}_n,\theta^{(t)})=\frac{\pi_k^{(t)}\mathcal{N}(\boldsymbol{x}_n\mid\boldsymbol{\mu}_k^{(t)},\boldsymbol{\Sigma}_k^{(t)})}{\sum_{j=1}^{K}\pi_j^{(t)}\mathcal{N}(\boldsymbol{x}_n\mid\boldsymbol{\mu}_j^{(t)},\boldsymbol{\Sigma}_j^{(t)})}`}</MathFormula>
            <MathFormula display>{String.raw`\gamma_{nk}^{(t)}\geq 0,\qquad \sum_{k=1}^{K}\gamma_{nk}^{(t)}=1`}</MathFormula>
            <div className="mt-4 rounded-lg border-l-2 border-orange bg-orange-light/55 p-4 text-sm leading-7 text-ink-soft"><strong className="text-ink">软分配与硬标签：</strong>系统用 <MathFormula>{String.raw`\hat z_n=\arg\max_k\gamma_{nk}`}</MathFormula> 生成散点图标签，但参数更新使用完整的责任度。即使两个样本标签相同，它们对均值和协方差的贡献也可能不同。</div>
          </section>

          <section>
            <h2 className="border-b border-line pb-3 text-xl font-bold text-ink">四、M 步：重新估计参数</h2>
            <p className="mt-4 text-[15px] leading-8 text-ink-soft">令 <MathFormula>{String.raw`N_k=\sum_{n=1}^{N}\gamma_{nk}^{(t)}`}</MathFormula> 表示第 <MathFormula>{String.raw`k`}</MathFormula> 个分量的有效样本量。固定责任度并分别对参数求极值，可得到：</p>
            <MathFormula display>{String.raw`\pi_k^{(t+1)}=\frac{N_k}{N},\qquad \boldsymbol{\mu}_k^{(t+1)}=\frac{1}{N_k}\sum_{n=1}^{N}\gamma_{nk}^{(t)}\boldsymbol{x}_n`}</MathFormula>
            <MathFormula display>{String.raw`\boldsymbol{\Sigma}_k^{(t+1)}=\frac{1}{N_k}\sum_{n=1}^{N}\gamma_{nk}^{(t)}(\boldsymbol{x}_n-\boldsymbol{\mu}_k^{(t+1)})(\boldsymbol{x}_n-\boldsymbol{\mu}_k^{(t+1)})^{\mathsf T}+\lambda\boldsymbol{I}`}</MathFormula>
            <p className="mt-3 text-sm leading-7 text-ink-muted">上式对应完整协方差。共享协方差对各分量的加权协方差再求加权平均；对角协方差只保留对角线；球形协方差进一步用各维方差的平均值构造标量单位矩阵。<MathFormula>{String.raw`\lambda\boldsymbol{I}`}</MathFormula> 是正则化项，用于避免奇异矩阵；<MathFormula>{String.raw`\lambda`}</MathFormula> 过大则会平滑真实结构。</p>
          </section>

          <section>
            <h2 className="border-b border-line pb-3 text-xl font-bold text-ink">五、为什么对数似然单调不减？</h2>
            <p className="mt-4 text-[15px] leading-8 text-ink-soft">对任意样本，以责任度作为分布并对对数使用 Jensen 不等式，可以构造观测对数似然的下界：</p>
            <MathFormula display>{String.raw`\log\sum_{k=1}^{K}\gamma_{nk}^{(t)}\frac{\pi_k\mathcal{N}(\boldsymbol{x}_n\mid\boldsymbol{\mu}_k,\boldsymbol{\Sigma}_k)}{\gamma_{nk}^{(t)}}\geq\sum_{k=1}^{K}\gamma_{nk}^{(t)}\log\frac{\pi_k\mathcal{N}(\boldsymbol{x}_n\mid\boldsymbol{\mu}_k,\boldsymbol{\Sigma}_k)}{\gamma_{nk}^{(t)}}`}</MathFormula>
            <p className="mt-4 text-[15px] leading-8 text-ink-soft">对所有样本求和，右侧可写成 <MathFormula>{String.raw`Q(\theta\mid\theta^{(t)})+H(\theta^{(t)})`}</MathFormula>，其中 <MathFormula>{String.raw`H`}</MathFormula> 只与固定的责任度有关。E 步令下界在当前参数处取等号，M 步再最大化 <MathFormula>{String.raw`Q`}</MathFormula>，所以：</p>
            <MathFormula display>{String.raw`\ell(\theta^{(t)})=Q(\theta^{(t)}\mid\theta^{(t)})+H(\theta^{(t)})\leq Q(\theta^{(t+1)}\mid\theta^{(t)})+H(\theta^{(t)})\leq\ell(\theta^{(t+1)})`}</MathFormula>
            <p className="mt-3 text-sm leading-7 text-ink-muted">这解释了标准 GMM-EM 的单调性：每一次完整迭代都不会让观测对数似然变差。若有上界，单调序列会收敛；但目标函数一般非凸，因此只能保证到达局部驻点，不能保证全局最优。</p>
          </section>

          <section>
            <h2 className="border-b border-line pb-3 text-xl font-bold text-ink">六、初始化、局部最优与空簇</h2>
            <p className="mt-4 text-[15px] leading-8 text-ink-soft">EM 的结果依赖初始参数。K-means++ 通过拉开初始质心距离降低不良初始化的概率；随机样本和随机责任度提供不同的搜索起点；手动质心则便于验证特定初始条件。多次独立重启后，系统保留观测对数似然最高的一次结果，而不是把不同重启的轨迹混合。</p>
            <ul className="mt-4 list-disc space-y-2 pl-5 text-sm leading-7 text-ink-soft">
              <li><strong className="text-ink">固定数据、参数和随机种子</strong>才能复现同一条迭代轨迹。</li>
              <li><strong className="text-ink">最大均值接近零</strong>不必然表示已经收敛，仍应检查对数似然变化。</li>
              <li><strong className="text-ink">空簇</strong>会使有效样本量接近零。系统按所选策略重新初始化或保留分量，避免直接除以零。</li>
              <li><strong className="text-ink">增大 K</strong>会提高模型容量，也会增加局部最优、过拟合和数值奇异的风险。</li>
            </ul>
          </section>

          <section>
            <h2 className="border-b border-line pb-3 text-xl font-bold text-ink">七、停止条件与完整算法流程</h2>
            <p className="mt-4 text-[15px] leading-8 text-ink-soft">系统绘制的是每样本平均对数似然 <MathFormula>{String.raw`\bar\ell=\ell/N`}</MathFormula>。设本轮变化量为 <MathFormula>{String.raw`\Delta=\bar\ell(\theta^{(t+1)})-\bar\ell(\theta^{(t)})`}</MathFormula>，支持两种停止判据：</p>
            <MathFormula display>{String.raw`\text{绝对判据：}\quad \lvert\Delta\rvert\leq\varepsilon,\qquad \text{相对判据：}\quad \frac{\lvert\Delta\rvert}{\lvert\bar\ell(\theta^{(t)})\rvert+10^{-12}}\leq\varepsilon`}</MathFormula>
            <p className="mt-3 text-sm leading-7 text-ink-muted">达到阈值时停止；达到最大迭代次数时也会停止，但这不等于已经收敛。阈值越小通常需要更多迭代，最大迭代次数则应与阈值配合调节。</p>
            <pre className="mt-4 overflow-x-auto rounded-lg bg-code p-5 font-mono text-[13px] leading-7 text-code-text"><code>{`输入：X，K，协方差结构，tol，max_iter，reg_covar
初始化：pi、mu、Sigma，并计算初始对数似然

for t = 0, 1, ..., max_iter - 1:
    # E 步：在对数域计算，避免概率下溢
    log_prob = log(pi) + log_gaussian(X, mu, Sigma)
    log_norm = logsumexp(log_prob, axis=1)
    gamma = exp(log_prob - log_norm[:, None])

    # M 步：使用责任度计算加权充分统计量
    Nk = gamma.sum(axis=0)
    pi = Nk / N
    mu = (gamma.T @ X) / Nk[:, None]
    Sigma = weighted_covariance(X, gamma, mu) + reg_covar * I

    # 用更新后的参数重新计算观测对数似然
    log_prob = log(pi) + log_gaussian(X, mu, Sigma)
    new_log_likelihood = mean(logsumexp(log_prob, axis=1))
    if stopping_criterion(new_log_likelihood, old, tol):
        break
    old = new_log_likelihood

输出：参数、责任度、硬标签、迭代轨迹与评价指标`}</code></pre>
          </section>

          <section>
            <h2 className="border-b border-line pb-3 text-xl font-bold text-ink">八、模型评价与数值稳定性</h2>
            <p className="mt-4 text-[15px] leading-8 text-ink-soft">训练对数似然越高并不必然代表模型越合适。AIC 与 BIC 在拟合优度之外惩罚参数数量 <MathFormula>{String.raw`p`}</MathFormula>，其中 <MathFormula>{String.raw`\ell_{\mathrm{total}}`}</MathFormula> 是未除以样本量的总对数似然：</p>
            <MathFormula display>{String.raw`\mathrm{AIC}=2p-2\ell_{\mathrm{total}}(\hat\theta),\qquad \mathrm{BIC}=p\log N-2\ell_{\mathrm{total}}(\hat\theta)`}</MathFormula>
            <p className="mt-3 text-sm leading-7 text-ink-muted">两者越小越好。BIC 通常随样本量施加更强惩罚。ICL 在 BIC 上进一步计入分配不确定性；轮廓系数则基于硬标签衡量簇内紧密与簇间分离，并非 EM 直接优化的目标。</p>
            <div className="mt-4 rounded-lg bg-mist p-4 text-sm leading-7 text-ink-soft">
              <strong className="block text-ink">实际计算中的三个关键处理</strong>
              <ul className="mt-2 list-disc space-y-1.5 pl-5">
                <li>用 log-sum-exp 计算归一化项：<MathFormula>{String.raw`\log\sum_k e^{a_k}=a_{\max}+\log\sum_k e^{a_k-a_{\max}}`}</MathFormula>，避免上溢与下溢。</li>
                <li>用 <MathFormula>{String.raw`\lambda\boldsymbol{I}`}</MathFormula> 保持协方差正定；特征量纲差异较大时，先做 Z-score 或 Min-Max 预处理。</li>
                <li>综合比较对数似然、AIC/BIC、轮廓系数和散点结构，不以单一指标替代数据解释。</li>
              </ul>
            </div>
          </section>
        </article>

        <aside className="space-y-6">
          <section className="rounded-lg bg-teal-dark p-5 text-paper">
            <Braces size={22} className="mb-4 text-mustard" />
            <h2 className="text-lg font-semibold">协方差结构对照</h2>
            <dl className="mt-4 space-y-4 text-sm leading-6">
              <div><dt className="font-semibold">full · 完整</dt><dd className="text-paper/75">每簇独立形状与方向；最灵活，参数最多。</dd></div>
              <div><dt className="font-semibold">tied · 共享</dt><dd className="text-paper/75">所有簇共用一个协方差矩阵；同形同向，更稳定。</dd></div>
              <div><dt className="font-semibold">diag · 对角</dt><dd className="text-paper/75">各簇保留独立方差但忽略特征相关；椭圆与坐标轴平行。</dd></div>
              <div><dt className="font-semibold">spherical · 球形</dt><dd className="text-paper/75">每簇仅一个方差参数；各向同性，结构最简单。</dd></div>
            </dl>
          </section>

          <section className="rounded-lg border border-line bg-paper p-5">
            <h2 className="flex items-center gap-2 text-lg font-bold text-ink"><Sigma size={19} className="text-teal" />符号与指标约定</h2>
            <dl className="mt-4 space-y-3 text-sm leading-7 text-ink-soft">
              <div className="grid grid-cols-[5.5rem_1fr] gap-2"><dt><MathFormula>{String.raw`N,\ d,\ K`}</MathFormula></dt><dd>样本数、特征维数、分量数。</dd></div>
              <div className="grid grid-cols-[5.5rem_1fr] gap-2"><dt><MathFormula>{String.raw`\gamma_{nk}`}</MathFormula></dt><dd>样本 <MathFormula>{String.raw`n`}</MathFormula> 属于分量 <MathFormula>{String.raw`k`}</MathFormula> 的责任度。</dd></div>
              <div className="grid grid-cols-[5.5rem_1fr] gap-2"><dt><MathFormula>{String.raw`\bar\ell`}</MathFormula></dt><dd>每样本平均对数似然，越大越好。</dd></div>
              <div className="grid grid-cols-[5.5rem_1fr] gap-2"><dt><MathFormula>{String.raw`\varepsilon,\ \lambda`}</MathFormula></dt><dd>收敛阈值、协方差正则化系数。</dd></div>
              <div className="grid grid-cols-[5.5rem_1fr] gap-2"><dt><MathFormula>{String.raw`\bar H`}</MathFormula></dt><dd>平均责任度熵 <MathFormula>{String.raw`-\frac{1}{N}\sum_{n,k}\gamma_{nk}\log\gamma_{nk}`}</MathFormula>，越小表示分配越明确。</dd></div>
            </dl>
          </section>

          <section className="border-t border-line pt-5">
            <h2 className="text-lg font-bold text-ink">理解 EM 的核心</h2>
            <p className="mt-3 text-sm leading-7 text-ink-muted">E 步不是简单打标签，而是在当前模型下恢复隐变量的概率分布；M 步也不是普通均值更新，而是利用这些概率进行加权估计。责任度与参数交替更新，构成了整个算法。</p>
          </section>
        </aside>
      </div>
    </main>
  )
}
