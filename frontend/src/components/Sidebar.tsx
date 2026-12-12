import type { Session } from '../types'
import { Icon } from './Icon'

interface Props {
  username:string
  logout:()=>void
  sessions: Session[]
  currentId: number | null
  modelLabel?: string
  onOpen: (id: number) => void
  onNew: () => void
  onRename: (id: number) => void
  onDelete: (id: number) => void
  onClose?: () => void
}

export function Sidebar({ username,logout,sessions, currentId, modelLabel, onOpen, onNew, onRename, onDelete, onClose }: Props) {
  return <aside className="sidebar" aria-label="세션 관리">
    <div className="brand"><span className="brand-mark"><Icon name="map" size={21}/></span> LinkToMap
      {onClose && <button className="icon" aria-label="대화 목록 닫기" onClick={onClose}><Icon name="x"/></button>}</div>
    <div className="new-session">
      <button className="primary block" onClick={onNew}><Icon name="plus" size={17}/> 새 대화</button>
      {modelLabel && <span className="engine-select">{modelLabel}</span>}
    </div>
    <div className="sidebar-heading"><h2>내 대화</h2><span>{sessions.length}</span></div>
    <nav className="session-list" aria-label="내 대화">
      {!sessions.length && <p className="muted small">아직 저장된 대화가 없습니다.</p>}
      {sessions.map(s => <div key={s.id} className={'session' + (s.id === currentId ? ' active' : '')}>
        <button className="session-open" onClick={() => onOpen(s.id)} aria-current={s.id === currentId ? 'page' : undefined} title={s.title}>
          <Icon name="chat" size={15}/><span className="session-title">{s.title}</span></button>
        <div className="session-tools">
          <button className="icon" onClick={() => onRename(s.id)} title="이름 바꾸기" aria-label={s.title+' 이름 바꾸기'}><Icon name="edit" size={14}/></button>
          <button className="icon" onClick={() => onDelete(s.id)} title="대화 삭제" aria-label={s.title+' 삭제'}><Icon name="trash" size={14}/></button>
        </div></div>)}
    </nav>
    <div className="sidebar-account"><strong>{username}</strong><button onClick={logout}>로그아웃</button></div>
  </aside>
}
