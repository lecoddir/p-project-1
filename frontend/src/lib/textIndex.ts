/**
 * 렌더링된 답변(마크다운·수식이 그려진 DOM)의 글자 위치를 다루는 도구.
 *
 * 복사한 구간을 '원본 마크다운'이 아니라 '화면에 보이는 글자' 기준 위치로 기록하고,
 * 나중에 같은 위치를 다시 찾아 하이라이트한다. KaTeX가 숨겨 둔 MathML 글자는 셈하지 않는다.
 */
import type { Highlight } from '../types'

export interface TextIndex {
  text: string
  nodes: Text[]
  starts: number[]
}

export function buildIndex(root: HTMLElement): TextIndex {
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT, {
    acceptNode: (n) =>
      n.parentElement?.closest('.katex-mathml') ? NodeFilter.FILTER_REJECT : NodeFilter.FILTER_ACCEPT,
  })
  const nodes: Text[] = []
  const starts: number[] = []
  let text = ''
  for (let n = walker.nextNode(); n; n = walker.nextNode()) {
    const t = n as Text
    nodes.push(t)
    starts.push(text.length)
    text += t.data
  }
  return { text, nodes, starts }
}

/** DOM 위치(container, offset)를 텍스트 색인 안의 글자 위치로 바꾼다. */
export function pointToOffset(index: TextIndex, container: Node, offset: number): number {
  const i = index.nodes.indexOf(container as Text)
  if (i >= 0) return index.starts[i] + Math.min(offset, index.nodes[i].data.length)
  const boundary = document.createRange()
  boundary.setStart(container, offset)
  let total = 0
  for (let k = 0; k < index.nodes.length; k++) {
    if (boundary.comparePoint(index.nodes[k], 0) >= 0) break
    total = index.starts[k] + index.nodes[k].data.length
  }
  return total
}

export function offsetsToRange(index: TextIndex, start: number, end: number): Range | null {
  if (end <= start || index.nodes.length === 0) return null
  const s = locate(index, start, false)
  const e = locate(index, end, true)
  if (!s || !e) return null
  const range = document.createRange()
  range.setStart(s.node, s.offset)
  range.setEnd(e.node, e.offset)
  return range
}

function locate(index: TextIndex, pos: number, isEnd: boolean): { node: Text; offset: number } | null {
  for (let i = 0; i < index.nodes.length; i++) {
    const st = index.starts[i]
    const len = index.nodes[i].data.length
    const inside = isEnd ? pos > st && pos <= st + len : pos >= st && pos < st + len
    if (inside) return { node: index.nodes[i], offset: pos - st }
  }
  return null
}

/** 공백(엄격) 또는 공백·문장부호(느슨)를 무시하고 비교하기 위한 정규화. map[i] = 원래 글자 위치. */
function normalize(s: string, loose: boolean): { norm: string; map: number[] } {
  let norm = ''
  const map: number[] = []
  let space = true
  for (let i = 0; i < s.length; i++) {
    const ch = s[i]
    if (/\s/.test(ch)) {
      if (!loose && !space) {
        norm += ' '
        map.push(i)
        space = true
      }
      continue
    }
    if (loose && /[^\p{L}\p{N}]/u.test(ch)) continue
    norm += ch.toLowerCase()
    map.push(i)
    space = false
  }
  return { norm, map }
}

export function looseEqual(a: string, b: string): boolean {
  return normalize(a, true).norm === normalize(b, true).norm
}

/** 화면 글자에서 needle을 찾아 [시작, 끝] 위치를 돌려준다. 못 찾으면 null. */
export function findText(index: TextIndex, needle: string): [number, number] | null {
  for (const loose of [false, true]) {
    const hay = normalize(index.text, loose)
    const n = normalize(needle, loose).norm.trim()
    if (n.length < 2) continue
    const at = hay.norm.indexOf(n)
    if (at >= 0) return [hay.map[at], hay.map[at + n.length - 1] + 1]
  }
  return null
}

/** 저장된 위치가 있으면 그 위치를, 글자가 달라졌으면 글자로 다시 찾아 Range를 만든다. */
export function resolveHighlight(root: HTMLElement, hl: Highlight): Range | null {
  const index = buildIndex(root)
  if (hl.start != null && hl.end != null) {
    const range = offsetsToRange(index, hl.start, hl.end)
    if (range && (!hl.text || looseEqual(range.toString(), hl.text))) return range
  }
  if (hl.text) {
    const found = findText(index, hl.text)
    if (found) return offsetsToRange(index, found[0], found[1])
  }
  return null
}

type HighlightRegistry = { set(name: string, value: unknown): void; delete(name: string): void }

function registry(): { highlights: HighlightRegistry; Ctor: new (...ranges: Range[]) => unknown } | null {
  const highlights = (CSS as unknown as { highlights?: HighlightRegistry }).highlights
  const Ctor = (window as unknown as { Highlight?: new (...ranges: Range[]) => unknown }).Highlight
  return highlights && Ctor ? { highlights, Ctor } : null
}

/** CSS Custom Highlight API로 DOM을 건드리지 않고 칠한다 (지원하지 않는 브라우저는 스크롤만). */
export function paintHighlight(range: Range): void {
  const r = registry()
  if (r) r.highlights.set('evidence', new r.Ctor(range))
}

export function clearHighlight(): void {
  registry()?.highlights.delete('evidence')
}
