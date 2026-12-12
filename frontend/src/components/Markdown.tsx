import { memo } from 'react'
import ReactMarkdown from 'react-markdown'
import rehypeKatex from 'rehype-katex'
import remarkGfm from 'remark-gfm'
import remarkMath from 'remark-math'

/** LLM이 자주 쓰는 \( \), \[ \] 수식 구분자를 remark-math가 읽는 $ 형식으로 바꾼다. */
function normalizeMath(md: string): string {
  return md
    .replace(/\\\[([\s\S]+?)\\\]/g, (_, m: string) => `$$${m}$$`)
    .replace(/\\\(([\s\S]+?)\\\)/g, (_, m: string) => `$${m}$`)
}

export const Markdown = memo(function Markdown({ text }: { text: string }) {
  return (
    <ReactMarkdown
      remarkPlugins={[remarkGfm, remarkMath]}
      rehypePlugins={[[rehypeKatex, { throwOnError: false, strict: false }]]}
      components={{ table: ({ children }) => <div className="table-scroll"><table>{children}</table></div>, a: (props) => <a {...props} target="_blank" rel="noreferrer" /> }}
    >
      {normalizeMath(text)}
    </ReactMarkdown>
  )
})
