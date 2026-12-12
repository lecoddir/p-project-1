import { useEffect, useRef, useState } from 'react'
import type { QANode, SessionState } from '../types'
import { Icon } from './Icon'

interface Props {
  additional?: number
  state: SessionState
  node: QANode
  onSave: (parents: (number | 'ROOT')[]) => Promise<void>
  onClose: () => void
}

export function ParentEditor({ state, node, onSave, onClose, additional }: Props) {
  const initial = state.edges.filter(e => e.target_id === node.id)
  const [topic, setTopic] = useState(!additional && initial.some(e => e.source_id == null))
  const [selected, setSelected] = useState(new Set([...initial.flatMap(e => e.source_id == null ? [] : [e.source_id]), ...(additional ? [additional] : [])]))
  const [query, setQuery] = useState('')
  const [busy, setBusy] = useState(false)
  const saving = useRef(false)
  const [error, setError] = useState('')
  const dialog = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    const el = dialog.current
    el?.showModal()
    return () => el?.close()
  }, [])
  const candidates = state.nodes.filter(n => n.seq < node.seq && n.state === 'done' && n.answer)
  const chosen = candidates.filter(n => selected.has(n.id))
  const words = query.trim().toLocaleLowerCase().split(/\s+/)
  const visible = candidates.filter(n => {
    const text = `#${n.seq} ${n.title} ${n.question} ${n.summary}`.toLocaleLowerCase()
    return words.every(w => text.includes(w))
  })
  function toggle(id: number) {
    setSelected(prev => {
      const next = new Set(prev)
      if (next.has(id)) next.delete(id)
      else next.add(id)
      return next
    })
  }
  async function save() {
    if (saving.current || (!topic && !chosen.length)) return
    saving.current = true
    setBusy(true)
    setError('')
    try {
      await onSave(topic ? ['ROOT'] : chosen.map(n => n.id))
      onClose()
    } catch (e) {
      setError(e instanceof Error ? e.message : '연결을 저장하지 못했습니다.')
    } finally {
      saving.current = false
      setBusy(false)
    }
  }
  return <dialog ref={dialog} className="parent-editor" aria-labelledby="parent-dialog-title"
    onCancel={e => { e.preventDefault(); if (!busy) onClose() }}>
    <header><div><span className="context-label">문답 #{node.seq}</span><h2 id="parent-dialog-title">연결 설정</h2></div>
      <button className="icon" aria-label="닫기" disabled={busy} onClick={onClose}><Icon name="x"/></button></header>
    <div className="editor-scroll">
      <details className="editor-original"><summary>{node.question}</summary><p>{node.answer}</p></details>
      <fieldset disabled={busy}><legend>대화의 관계</legend>
        <div className="relation-options">
          <label><input type="radio" name="relation" checked={topic} onChange={() => setTopic(true)} />새 주제</label>
          <label><input type="radio" name="relation" checked={!topic} onChange={() => setTopic(false)} />이어지는 대화</label>
        </div>
        {topic ? <p className="editor-note">대화의 시작점에 직접 연결합니다.</p> : <>
          <div className="field-heading">선택한 부모 문답 <b>{chosen.length}</b></div>
          <div className="chosen-parents">{chosen.length ? chosen.map(n => <button key={n.id} onClick={() => toggle(n.id)}
            aria-label={`부모 #${n.seq} 제거`}>#{n.seq} {n.title || n.question} <Icon name="x" size={12}/></button>) :
            <span className="muted small">이어받은 이전 문답을 선택하세요.</span>}</div>
          <label className="search-field"><Icon name="search" size={16}/><input type="search" aria-label="부모 문답 검색"
            placeholder="번호, 제목 또는 질문으로 검색" value={query} onChange={e => setQuery(e.target.value)} /></label>
          <div className="candidate-list">{visible.map(n => <label key={n.id} className="candidate">
            <input type="checkbox" checked={selected.has(n.id)} onChange={() => toggle(n.id)} />
            <span><strong>#{n.seq} {n.title || n.question}</strong><small>{n.summary || n.question}</small></span></label>)}
            {!visible.length && <p className="muted small">{query ? '일치하는 문답이 없습니다.' : '선택할 수 있는 이전 문답이 없습니다.'}</p>}</div>
        </>}
      </fieldset>
      {error && <p className="error-text" role="alert">{error}</p>}
    </div>
    <footer><button onClick={onClose} disabled={busy}>취소</button>
      <button className="primary" disabled={busy || (!topic && !chosen.length)} onClick={save}>{busy ? '저장 중…' : '연결 저장'}</button></footer>
  </dialog>
}

