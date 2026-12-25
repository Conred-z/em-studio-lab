import katex from 'katex'
import 'katex/dist/katex.min.css'

interface MathFormulaProps {
  children: string
  display?: boolean
}

export function MathFormula({ children, display = false }: MathFormulaProps) {
  const html = katex.renderToString(children, {
    displayMode: display,
    output: 'html',
    throwOnError: true,
    strict: 'warn',
  })

  if (display) {
    return <div className="math-block mt-4" dangerouslySetInnerHTML={{ __html: html }} />
  }

  return <span className="math-inline" dangerouslySetInnerHTML={{ __html: html }} />
}
