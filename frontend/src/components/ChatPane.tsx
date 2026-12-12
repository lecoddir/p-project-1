import {
  useCallback,
  useEffect,
  useImperativeHandle,
  useMemo,
  useRef,
  useState,
  type ClipboardEvent,
  type KeyboardEvent,
  type Ref,
} from 'react'
import { CONTINUATION, graphNotice, relationLabel } from '../relations'
import { Icon } from './Icon'
import {
  buildIndex,
  clearHighlight,
  findText,
  looseEqual,
  paintHighlight,
  pointToOffset,
  resolveHighlight,
} from '../lib/textIndex'
import type { GraphEdge, Highlight, QANode, Quote, SessionState } from '../types'
import { Markdown } from './Markdown'

export interface ChatHandle {
  scrollTo(nodeId: number, highlight?: Highlight): void
}

interface Props {
  toolbar?: import('react').ReactNode
  state: SessionState | null
  busy: boolean
  selectedNodeId: number | null
  onSend: (question: string, quote: Quote | null, accepted?: () => void) => void
  onSelectNode: (nodeId: number) => void
  onFollowEdge: (edge: GraphEdge) => void
  onReanalyze: (nodeId: number) => void
  onEditParents: (id: number) => void
  ref?: Ref<ChatHandle>
}

const NO_EDGES: GraphEdge[] = []

function elementOf(node: Node): Element | null {
  return node.nodeType === Node.ELEMENT_NODE ? (node as Element) : node.parentElement
}

/** 지금 선택한 글자가 답변 하나 안에 있으면, 그 답변과 화면 글자 위치를 인용 정보로 만든다. */
function selectionQuote(): Quote | null {
  const sel = window.getSelection()
  if (!sel || sel.isCollapsed || sel.rangeCount === 0) return null
  const range = sel.getRangeAt(0)
  const startEl = elementOf(range.startContainer)?.closest<HTMLElement>('.answer-body')
  const endEl = elementOf(range.endContainer)?.closest<HTMLElement>('.answer-body')
  if (!startEl || startEl !== endEl) return null
  const text = sel.toString().trim()
  if (text.length < 2) return null
  const index = buildIndex(startEl)
  const start = pointToOffset(index, range.startContainer, range.startOffset)
  const end = pointToOffset(index, range.endContainer, range.endOffset)
  const valid = end > start
  return { node_id: Number(startEl.dataset.nodeId), text, start: valid ? start : null, end: valid ? end : null }
}

export function ChatPane({
  state, toolbar,
  busy,
  selectedNodeId,
  onSend,
  onSelectNode,
  onFollowEdge,
  onReanalyze,
  onEditParents,
  ref,
}: Props) {
  const listRef = useRef<HTMLDivElement>(null)
  const inputRef = useRef<HTMLTextAreaElement>(null)
  const answerEls = useRef(new Map<number, HTMLElement>())
  const bodyRefs = useRef(new Map<number, (el: HTMLElement | null) => void>())
  const lastCopy = useRef<Quote | null>(null)
  const stickToBottom = useRef(true)
  const [input, setInput] = useState('')
  const [quote, setQuote] = useState<Quote | null>(null)
  const [popup, setPopup] = useState<{ x: number; y: number; quote: Quote } | null>(null)

  const nodes = useMemo(() => state?.nodes ?? [], [state?.nodes])
  const nodeById = useMemo(() => new Map(nodes.map((n) => [n.id, n])), [nodes])
  const edgesByTarget = useMemo(() => {
    const map = new Map<number, GraphEdge[]>()
    for (const e of state?.edges ?? []) map.set(e.target_id, [...(map.get(e.target_id) ?? []), e])
    return map
  }, [state?.edges])

  const bodyRef = (id: number) => {
    let fn = bodyRefs.current.get(id)
    if (!fn) {
      fn = (el) => {
        if (el) answerEls.current.set(id, el)
        else answerEls.current.delete(id)
      }
      bodyRefs.current.set(id, fn)
    }
    return fn
  }

  // 대화창에서 복사하는 순간, 어느 답변의 몇 번째 글자인지 기록해 둔다 (붙여넣을 때 출처로 쓴다)
  useEffect(() => {
    const onCopy = () => {
      const q = selectionQuote()
      if (q) lastCopy.current = q
    }
    document.addEventListener('copy', onCopy)
    return () => document.removeEventListener('copy', onCopy)
  }, [])

  useEffect(() => {
    setInput('')
    lastCopy.current = null
    bodyRefs.current.clear()
    setQuote(null)
    setPopup(null)
    stickToBottom.current = true
    clearHighlight()
  }, [state?.session.id])

  // 답변이 스트리밍되는 동안 맨 아래를 따라간다 (위로 올려 읽는 중이면 따라가지 않는다)
  const tailLength = nodes.length ? nodes[nodes.length - 1].answer.length : 0
  useEffect(() => {
    const el = listRef.current
    if (el && stickToBottom.current) el.scrollTop = el.scrollHeight
  }, [nodes.length, tailLength])

  useEffect(() => {
    const el = inputRef.current
    if (!el) return
    el.style.height = ''
    // 비어 있을 때 재면 안내 문구 길이까지 높이에 들어가므로 글이 있을 때만 늘린다
    if (input) el.style.height = `${Math.min(el.scrollHeight, 200)}px`
  }, [input])

  const scrollTo = useCallback((nodeId: number, highlight?: Highlight) => {
    const item = document.getElementById(`qa-${nodeId}`)
    const list = listRef.current
    if (!item || !list) return
    stickToBottom.current = false
    clearHighlight()
    const body = answerEls.current.get(nodeId)
    const range = body && highlight ? resolveHighlight(body, highlight) : null
    if (range) {
      paintHighlight(range)
      const r = range.getBoundingClientRect()
      const c = list.getBoundingClientRect()
      list.scrollBy({ top: r.top - c.top - c.height * 0.3, behavior: 'smooth' })
    } else {
      item.scrollIntoView({ behavior: 'smooth', block: 'start' })
    }
    item.classList.remove('flash')
    void item.offsetWidth // 깜빡임 애니메이션을 처음부터 다시 시작
    item.classList.add('flash')
  }, [])

  useImperativeHandle(ref, () => ({ scrollTo }), [scrollTo])

  const applyQuote = (q: Quote) => {
    setQuote(q)
    setPopup(null)
    window.getSelection()?.removeAllRanges()
    inputRef.current?.focus()
  }

  const onMouseUp = () => {
    window.setTimeout(() => {
      const q = selectionQuote()
      const sel = window.getSelection()
      if (!q || !sel || sel.rangeCount === 0) {
        setPopup(null)
        return
      }
      const rect = sel.getRangeAt(0).getBoundingClientRect()
      setPopup({ x: rect.left + rect.width / 2, y: rect.top, quote: q })
    }, 0)
  }

  // 답변 일부를 붙여넣으면 일반 텍스트 대신 '인용'으로 바꾸고 출처를 단다
  const onPaste = (e: ClipboardEvent<HTMLTextAreaElement>) => {
    const text = e.clipboardData.getData('text/plain')
    if (text.trim().length < 6) return
    let found: Quote | null = null
    const tracked = lastCopy.current
    if (tracked && looseEqual(tracked.text, text)) {
      found = tracked
    } else {
      for (const n of [...nodes].reverse()) {
        const body = answerEls.current.get(n.id)
        const hit = body ? findText(buildIndex(body), text) : null
        if (hit) {
          found = { node_id: n.id, text: text.trim(), start: hit[0], end: hit[1] }
          break
        }
      }
    }
    if (found) {
      e.preventDefault()
      setQuote(found)
    }
  }

  const send = () => {
    const text = input.trim()
    if (busy || (!text && !quote)) return
    onSend(text, quote, () => {
      setInput((current) => current === input ? '' : current)
      setQuote((current) => current === quote ? null : current)
      stickToBottom.current = true
    })
  }

  const onKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    // 한글 입력 조합 중의 Enter는 글자 확정용이므로 보내지 않는다
    if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault()
      send()
    }
  }

  const retry = (n: QANode) => {
    const q = n.quote_text && n.quote_node_id != null
      ? { node_id: n.quote_node_id, text: n.quote_text, start: n.quote_start, end: n.quote_end }
      : null
    onSend(n.question, q)
  }

  const quoteSource = quote ? nodeById.get(quote.node_id) : undefined

  return (
    <section className="chat">
      {toolbar}
      <div
        className="chat-list"
        ref={listRef}
        onScroll={(e) => {
          const el = e.currentTarget
          stickToBottom.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80
          setPopup(null)
        }}
        onMouseUp={onMouseUp}
        onMouseDown={() => setPopup(null)}
      >
        {nodes.length === 0 ? (
          <div className="empty"><span className="empty-icon"><Icon name="chat" size={27}/></span><h2>어떤 질문으로 시작할까요?</h2><p>질문과 답변이 쌓이면 맥락 지도에서 연결을 살펴볼 수 있어요.</p></div>
        ) : (
          nodes.map((n) => {
            const edges = edgesByTarget.get(n.id) ?? NO_EDGES
            return (
              <article key={n.id} id={`qa-${n.id}`} className={`qa${n.id === selectedNodeId ? ' selected' : ''}`}>
                <Provenance edges={edges} nodeById={nodeById} onFollowEdge={onFollowEdge} />
                <div className="question"><div className="question-meta"><button className="turn-link" onClick={() => onSelectNode(n.id)} title="지도에서 이 문답 보기">
                  <Icon name="chat" size={14}/> 질문 {String(n.seq).padStart(2, '0')}</button></div>
                  {n.quote_text && (
                    <blockquote
                      className="q-quote"
                      title="인용한 원문으로 이동"
                      onClick={(e) => {
                        e.stopPropagation()
                        if (n.quote_node_id != null)
                          scrollTo(n.quote_node_id, { start: n.quote_start, end: n.quote_end, text: n.quote_text })
                      }}
                    >
                      {n.quote_text}
                    </blockquote>
                  )}
                  <div className="q-text">{n.question}</div>
                </div>
                <div className="answer-body" data-node-id={n.id} ref={bodyRef(n.id)}>
                  {n.answer ? (
                    <Markdown text={n.answer} />
                  ) : n.state === 'answering' ? (
                    <p className="typing">답변을 쓰는 중…</p>
                  ) : null}
                </div>
                <NodeFooter node={n} edges={edges} onEdit={() => onEditParents(n.id)} onReanalyze={() => onReanalyze(n.id)} onRetry={() => retry(n)} busy={busy} />
              </article>
            )
          })
        )}
      </div>

      {popup && (
        <button
          className="quote-popup"
          style={{ left: popup.x, top: popup.y }}
          onMouseDown={(e) => {
            e.preventDefault()
            applyQuote(popup.quote)
          }}
        >
          ❝ 인용해서 질문
        </button>
      )}

      <div className="composer">
        {quote && (
          <div className="quote-chip">
            <div className="quote-chip-head">
              <span>
                ❝ #{quoteSource?.seq ?? '?'} {quoteSource?.title || '답변'}에서 인용
              </span>
              <span className="spacer" />
              <button
                className="link"
                onClick={() => {
                  setInput((v) => (v ? `${v}\n` : '') + quote.text)
                  setQuote(null)
                }}
              >
                일반 텍스트로
              </button>
              <button className="icon" onClick={() => setQuote(null)} aria-label="인용 빼기">
                ✕
              </button>
            </div>
            <div className="quote-chip-text">{quote.text}</div>
          </div>
        )}
        <p id="conversation-privacy" className="composer-privacy">대화는 답변 및 관계 분석을 위해 OpenAI로 전송되며 서버에 저장됩니다. 개인정보나 민감정보는 입력하지 마세요.</p>
        <div className="composer-row">
          <textarea
            ref={inputRef}
            rows={1}
            value={input}
            aria-describedby="conversation-privacy"
            aria-label="질문 입력" placeholder={quote ? '인용한 부분에 대해 질문하세요…' : '메시지를 입력하세요…'}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={onKeyDown}
            onPaste={onPaste}
          />
          <button aria-label="질문 보내기" title="질문 보내기" className="send primary" disabled={busy || (!input.trim() && !quote)} onClick={send}>
            {busy ? <span className="spinner"/> : <Icon name="arrow" size={18}/>}
          </button>
        </div>
        <div className="composer-hint">
          <span>답변을 선택해 인용할 수 있어요.</span><span><kbd>Enter</kbd> 전송 · <kbd>Shift ↵</kbd> 줄바꿈</span>
        </div>
      </div>
    </section>
  )
}

function Provenance({
  edges,
  nodeById,
  onFollowEdge,
}: {
  edges: GraphEdge[]
  nodeById: Map<number, QANode>
  onFollowEdge: (edge: GraphEdge) => void
}) {
  const label = relationLabel(edges)
  if (!label) return null
  return <div className="prov"><span className="prov-type"><Icon name={label === CONTINUATION ? 'link' : 'branch'} size={13}/>{label}</span>
    {edges.map(e => {
      const source = e.source_id != null ? nodeById.get(e.source_id) : null
      return source && <button key={e.id} className="prov-chip" title={source.title || source.question}
        aria-label={`부모 문답 #${source.seq} 원문으로 이동`} onClick={() => onFollowEdge(e)}>#{source.seq}</button>
    })}</div>
}

function NodeFooter({ node, edges, busy, onReanalyze, onRetry, onEdit }: {
  node: QANode; edges: GraphEdge[]; busy: boolean
  onReanalyze: () => void; onRetry: () => void; onEdit: () => void
}) {
  if (node.state === 'error') return <div className="qa-foot error" role="alert">
    <span>답변 생성 실패 · {node.error || '답변이 완료되지 않았습니다.'}</span>
    <button onClick={onRetry} disabled={busy}>다시 묻기</button></div>
  if (node.state === 'answering') return node.answer ? <div className="qa-foot"><span className="spinner"/>답변 작성 중</div> : null
  const notice = graphNotice(node, edges)
  if (!notice) return null
  return <div className={'qa-foot' + (node.graph_status === 'error' ? ' error' : '')}>
    {node.state === 'analyzing' && <span className="spinner"/>}
    <span>{notice}</span><button onClick={onEdit}>연결 설정</button>
    {node.graph_status === 'error' && node.state === 'done' && <button disabled={busy} onClick={onReanalyze}>다시 분석</button>}
  </div>
}
