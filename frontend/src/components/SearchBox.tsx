import { useId, useState, type KeyboardEvent } from 'react'
import { Icon } from './Icon'
import type { SearchHit } from '../lib/search'

interface Props {
  query: string
  hits: SearchHit[]
  onQuery: (query: string) => void
  onPick: (hit: SearchHit) => void
}

const SHOWN = 8

export function SearchBox({ query, hits, onQuery, onPick }: Props) {
  const [open, setOpen] = useState(false)
  const [active, setActive] = useState(0)
  const listId = useId()
  const shown = hits.slice(0, SHOWN)

  const pick = (hit: SearchHit | undefined) => {
    if (!hit) return
    onPick(hit)
    setOpen(false)
  }

  const onKeyDown = (e: KeyboardEvent<HTMLInputElement>) => {
    if (e.nativeEvent.isComposing) return
    if (e.key === 'ArrowDown') {
      e.preventDefault()
      setOpen(true)
      setActive((i) => Math.max(0, Math.min(i + 1, shown.length - 1)))
    } else if (e.key === 'ArrowUp') {
      e.preventDefault()
      setActive((i) => Math.max(i - 1, 0))
    } else if (e.key === 'Enter') {
      e.preventDefault()
      pick(shown[active])
    } else if (e.key === 'Escape') {
      onQuery('')
      setOpen(false)
    }
  }

  return (
    <div className="search" onBlur={e => {
      if (!e.currentTarget.contains(e.relatedTarget)) setOpen(false)
    }}><Icon name="search" size={16}/>
      <input
        type="search"
        value={query}
        placeholder="문답 검색"
        aria-label="문답 검색"
        onChange={(e) => {
          onQuery(e.target.value)
          setOpen(true)
          setActive(0)
        }}
        onFocus={() => setOpen(true)}
        onClick={() => setOpen(true)}
        aria-haspopup="listbox"
        aria-controls={open && query.trim() ? listId : undefined}
        aria-activedescendant={open && query.trim() && shown[active] ? listId + '-' + shown[active].node.id : undefined}
        onKeyDown={onKeyDown}
      />
      {open && query.trim() && (
        <div className="search-results" role="listbox" id={listId} aria-label="검색 결과">
          {shown.length === 0 && <div className="search-empty">일치하는 문답이 없어요.</div>}
          {shown.map((h, i) => (
            <button
              key={h.node.id}
              id={listId + '-' + h.node.id}
              role="option"
              aria-selected={i === active}
              className={`search-hit${i === active ? ' active' : ''}`}
              onMouseEnter={() => setActive(i)}
              onMouseDown={e => e.preventDefault()}
              onClick={() => pick(h)}
            >
              <span className="hit-head">
                #{h.node.seq} {h.node.title || h.node.question}
              </span>
              <span className="hit-snippet">
                <em>{h.field}</em> {h.before}
                <mark>{h.match}</mark>
                {h.after}
              </span>
            </button>
          ))}
          {hits.length > SHOWN && (
            <div className="search-empty">외 {hits.length - SHOWN}개 더 있어요. 검색어를 좁혀 보세요.</div>
          )}
        </div>
      )}
    </div>
  )
}
