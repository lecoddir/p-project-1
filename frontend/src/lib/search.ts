import type { QANode } from '../types'

export interface SearchHit {
  node: QANode
  field: string
  before: string
  match: string
  after: string
}

/** 검색용으로 마크다운 기호와 코드·수식 블록을 걷어낸 글자. */
export function plainText(md: string): string {
  return md
    .replace(/```[\s\S]*?```/g, ' ')
    .replace(/\$\$[\s\S]*?\$\$/g, ' ')
    .replace(/\[([^\]]*)\]\([^)]*\)/g, '$1')
    .replace(/[#>*_`|$~]/g, '')
    .replace(/\s+/g, ' ')
    .trim()
}

const FIELDS: [string, (n: QANode) => string][] = [
  ['제목', (n) => n.title],
  ['요약', (n) => n.summary],
  ['질문', (n) => n.question],
  ['답변', (n) => plainText(n.answer)],
]

export function searchTerms(query: string): string[] {
  return query.trim().toLowerCase().split(/\s+/).filter(Boolean)
}

/** 모든 검색어가 제목·요약·질문·답변 어딘가에 들어 있는 문답을 찾는다. */
export function searchNodes(nodes: QANode[], query: string): SearchHit[] {
  const terms = searchTerms(query)
  if (terms.length === 0) return []
  const hits: SearchHit[] = []
  for (const node of nodes) {
    const texts = FIELDS.map(([field, get]) => [field, get(node) ?? ''] as const)
    const all = texts.map(([, t]) => t.toLowerCase()).join('\n')
    if (!terms.every((t) => all.includes(t))) continue
    for (const [field, text] of texts) {
      const at = text.toLowerCase().indexOf(terms[0])
      if (at < 0) continue
      const from = Math.max(0, at - 18)
      const end = at + terms[0].length
      hits.push({
        node,
        field,
        before: (from > 0 ? '…' : '') + text.slice(from, at),
        match: text.slice(at, end),
        after: text.slice(end, end + 32) + (end + 32 < text.length ? '…' : ''),
      })
      break
    }
  }
  return hits
}
