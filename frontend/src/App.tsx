import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import type { makeClient } from './api'
import { ChatPane, type ChatHandle } from './components/ChatPane'
import { GraphPane, type GraphActions } from './components/GraphPane'
import { Sidebar } from './components/Sidebar'
import { ParentEditor } from './components/ParentEditor'
import { PaneDivider } from './components/PaneDivider'
import { Icon } from './components/Icon'
import type { CSSProperties } from 'react'
import { autoLayout } from './lib/layout'
import type { GraphEdge, Positions, QANode, Quote, Selection, Session, SessionState, Status } from './types'

const LAST_SESSION = 'context-map:last-session'

function remember(user:string,id: number) {
  try {
    localStorage.setItem(LAST_SESSION+user, String(id))
  } catch {
    // 저장소를 쓸 수 없는 환경이면 다음에 첫 대화를 연다
  }
}

function recall(user:string): number | null {
  try {
    const v = localStorage.getItem(LAST_SESSION+user)
    return v ? Number(v) : null
  } catch {
    return null
  }
}

const emptyState = (session: Session): SessionState => ({ session, nodes: [], edges: [], files: [], file_links: [] })

function mergeNode(s: SessionState, node: QANode, edges?: GraphEdge[]): SessionState {
  const nodes = s.nodes.some((n) => n.id === node.id) ? s.nodes.map((n) => (n.id === node.id ? node : n)) : [...s.nodes, node]
  return { ...s, nodes, edges: edges ? [...s.edges.filter((e) => e.target_id !== node.id), ...edges] : s.edges }
}

function patchNode(s: SessionState, id: number, fn: (n: QANode) => QANode): SessionState {
  return { ...s, nodes: s.nodes.map((n) => (n.id === id ? fn(n) : n)) }
}

function applyPositions(s: SessionState, p: Positions): SessionState {
  const nodes = new Map((p.nodes ?? []).map((x) => [x.id, x]))
  const files = new Map((p.files ?? []).map((x) => [x.id, x]))
  return {
    ...s,
    session: p.center ? { ...s.session, center_x: p.center.x, center_y: p.center.y } : s.session,
    nodes: s.nodes.map((n) => {
      const q = nodes.get(n.id)
      return q ? { ...n, pos_x: q.x, pos_y: q.y } : n
    }),
    files: s.files.map((f) => {
      const q = files.get(f.id)
      return q ? { ...f, pos_x: q.x, pos_y: q.y } : f
    }),
  }
}

export default function App({username,client,logout}:{username:string; client: ReturnType<typeof makeClient>; logout:()=>void}) {
  const {api,ask}=client
  const [status, setStatus] = useState<Status | null>(null)
  const [sessions, setSessions] = useState<Session[]>([])
  const [state, setState] = useState<SessionState | null>(null)
  const sending = useRef(new Set<number>())
  const creating = useRef(false)
  const navigating = useRef(0)
  const sessionsRequest = useRef(0)
  const editVersion = useRef(new Map<number, number>())
  const stateRequest = useRef(0)
  const [activeSends, setActiveSends] = useState<Set<number>>(new Set())
  const [creatingSession, setCreatingSession] = useState(false)
  const [disconnected, setDisconnected] = useState(false)
  const [pane, setPane] = useState<'chat'|'map'>('chat')
  const [sidebarOpen, setSidebarOpen] = useState(false)
  const sidebarDialog = useRef<HTMLDialogElement>(null)
  const [width, setWidth] = useState(52)
  const [editor, setEditor] = useState<{sid: number; id: number; additional?: number} | null>(null)
  const editsInFlight = useRef(new Set<number>())
  const busy = creatingSession || activeSends.has(state?.session.id ?? -1) ||
    Boolean(state?.nodes.some(n => n.state === 'answering' || n.state === 'analyzing'))
  useEffect(() => {
    if (sidebarOpen) sidebarDialog.current?.showModal()
    else sidebarDialog.current?.close()
  }, [sidebarOpen])
  const [selection, setSelection] = useState<Selection>(null)
  const [focus, setFocus] = useState<{ nodeId: number; tick: number } | null>(null)
  const [toast, setToast] = useState<string | null>(null)
  const chatRef = useRef<ChatHandle>(null)
  const stateRef = useRef(state)
  useEffect(() => {
    stateRef.current = state
  }, [state])

  const notify = useCallback((message: string) => {
    setToast(message)
    window.setTimeout(() => setToast((t) => (t === message ? null : t)), 6000)
  }, [])
  const fail = useCallback((e: unknown) => notify(e instanceof Error ? e.message : String(e)), [notify])
  const focusNode = useCallback((nodeId: number) => setFocus({ nodeId, tick: Date.now() }), [])

  // 서버 상태: 판단 모델을 불러오는 동안은 자주, 그 뒤로는 가끔 확인한다
  useEffect(() => {
    let alive = true
    let timer: number | undefined
    const poll = async () => {
      try {
        const s = await api.status()
        if (!alive) return
        setDisconnected(false)
        setStatus(s)
        timer = window.setTimeout(poll, s.judge.loading ? 2000 : 30000)
      } catch {
        if (alive) { setDisconnected(true); timer = window.setTimeout(poll, 3000) }
      }
    }
    void poll()
    return () => {
      alive = false
      window.clearTimeout(timer)
    }
  }, [])

  const refreshSessions = useCallback(async () => {
    try {
      const request = ++sessionsRequest.current
      const fresh = await api.sessions()
      if (request === sessionsRequest.current) setSessions(fresh)
    } catch (e) {
      fail(e)
    }
  }, [fail])

  const openSession = useCallback(
    async (id: number) => {
      const generation = ++navigating.current
      try {
        const fresh = await api.session(id)
        if (generation !== navigating.current) return
        setState(fresh)
        setEditor(null)
        setFocus(null)
        setPane('chat')
        setSidebarOpen(false)
        setSelection(null)
        remember(username,id)
      } catch (e) {
        if (generation === navigating.current) fail(e)
      }
    },
    [fail],
  )

  const reloadState = useCallback(async (id: number) => {
    try {
      const request = ++stateRequest.current
      const fresh = await api.session(id)
      if (request !== stateRequest.current) return
      setState((cur) => (cur && cur.session.id === id ? fresh : cur))
    } catch {
      // 다음 동작에서 다시 불러온다
    }
  }, [])

  useEffect(() => {
    let live = true
    const initial = navigating.current
    void api.sessions().then(list => {
      if (!live || initial !== navigating.current) return
      setSessions(list)
      const pick = list.find(s => s.id === recall(username)) ?? list[0]
      if (pick) void openSession(pick.id)
    }).catch(e => { if (live) fail(e) })
    return () => { live = false }
  }, [openSession, fail])

  // A reopened tab has no SSE subscription for an existing server job.
  const waiting = Boolean(state?.nodes.some(n => n.state === 'answering' || n.state === 'analyzing'))
  useEffect(() => {
    const id = state?.session.id
    if (!id || !waiting || activeSends.has(id)) return
    const timer = window.setInterval(() => { void reloadState(id) }, 1500)
    return () => window.clearInterval(timer)
  }, [state?.session.id, waiting, activeSends, reloadState])

  const newSession = async () => {
    if (creating.current) return
    creating.current = true
    setCreatingSession(true)
    const generation = ++navigating.current
    try {
      const session = await api.createSession()
      void refreshSessions()
      if (generation === navigating.current) await openSession(session.id)
    } catch (e) { fail(e) }
    finally { creating.current = false; setCreatingSession(false) }
  }

  const renameSession = async (id: number) => {
    const current = sessions.find((s) => s.id === id)
    const title = window.prompt('대화 이름', current?.title ?? '')
    if (!title?.trim()) return
    try {
      const s = await api.renameSession(id, title.trim())
      ++stateRequest.current
      void refreshSessions()
      setState((st) => (st && st.session.id === id ? { ...st, session: s } : st))
    } catch (e) {
      fail(e)
    }
  }

  const deleteSession = async (id: number) => {
    const current = sessions.find((s) => s.id === id)
    if (!window.confirm(`'${current?.title ?? '대화'}'를 지울까요? 문답과 올린 자료가 모두 삭제돼요.`)) return
    try {
      const generation = ++navigating.current
      await api.deleteSession(id)
      const request = ++sessionsRequest.current
      const list = await api.sessions()
      if (request === sessionsRequest.current) setSessions(list)
      if (generation === navigating.current && stateRef.current?.session.id === id) {
        if (list[0]) await openSession(list[0].id)
        else { setState(null); setEditor(null); setSelection(null) }
      }
    } catch (e) {
      fail(e)
    }
  }


  const send = useCallback(
    async (question: string, quote: Quote | null, accepted?: () => void) => {
      let target = stateRef.current?.session.id ?? null
      if (creating.current || (target != null && sending.current.has(target))) return
      if (target == null) {
        creating.current = true
        setCreatingSession(true)
        const generation = ++navigating.current
        try {
          const s = await api.createSession()
          target = s.id
          void refreshSessions()
          if (generation === navigating.current) {
            remember(username,s.id)
            setState(emptyState(s))
          }
        } catch (e) {
          fail(e)
          return
        } finally { creating.current = false; setCreatingSession(false) }
      }
      const sessionId = target
      const mine = (s: SessionState | null) => s != null && s.session.id === sessionId
      sending.current.add(sessionId)
      setActiveSends(new Set(sending.current))
      let nodeId: number | null = null
      let version = 0
      let pending = ''
      let frame = 0
      // 글자가 올 때마다가 아니라 화면 프레임마다 한 번씩 모아서 그린다
      const flush = () => {
        frame = 0
        const id = nodeId
        if (!pending || id == null) return
        const text = pending
        pending = ''
        setState((s) => (s && mine(s) ? patchNode(s, id, (n) => ({ ...n, answer: n.answer + text })) : s))
      }
      try {
        await ask(sessionId, { question, quote }, (ev) => {
          if (ev.type === 'node') {
            if (mine(stateRef.current)) accepted?.()
            nodeId = ev.node.id
            version = editVersion.current.get(nodeId) ?? 0
            setState((s) => (s && mine(s) ? mergeNode(s, ev.node) : s))
          } else if (ev.type === 'delta') {
            pending += ev.text
            if (!frame) frame = requestAnimationFrame(flush)
          } else if (ev.type === 'answer_done') {
            cancelAnimationFrame(frame)
            flush()
            setState((s) => (s && mine(s) ? patchNode(s, ev.node_id, (n) => ({ ...n, state: 'analyzing' })) : s))
          } else if (ev.type === 'graph') {
            if (version === (editVersion.current.get(ev.node.id) ?? 0)) {
              setState((s) => (s && mine(s) ? mergeNode(s, ev.node, ev.edges) : s))
            }
          } else if (ev.type === 'error') {
            cancelAnimationFrame(frame)
            flush()
            const id = ev.node_id
            if (id != null && version === (editVersion.current.get(id) ?? 0)) {
              setState((s) => (s && mine(s) ? patchNode(s, id, (n) => ({ ...n, state: ev.stage === 'graph' ? 'done' : 'error', graph_status: ev.stage === 'graph' ? 'error' : n.graph_status, error: ev.message })) : s))
            }
            if (stateRef.current?.session.id === sessionId) notify(ev.message)
          }
        })
      } catch (e) {
        if (mine(stateRef.current)) fail(e)
      } finally {
        cancelAnimationFrame(frame)
        flush()
        sending.current.delete(sessionId)
        setActiveSends(new Set(sending.current))
        void refreshSessions()
        if (stateRef.current?.session.id === sessionId) void reloadState(sessionId)
      }
    },
    [fail, notify, refreshSessions, reloadState],
  )

  /** 연결선을 따라가면 출발점 답변으로 스크롤하고 근거 구절(인용문)을 칠한다. */
  const followEdge = useCallback(
    (edge: GraphEdge, fromChat: boolean) => {
      setSelection({ kind: 'edge', id: edge.id })
      if (edge.source_id == null) chatRef.current?.scrollTo(edge.target_id)
      else
        chatRef.current?.scrollTo(edge.source_id, {
          start: edge.evidence_start,
          end: edge.evidence_end,
          text: edge.evidence,
        })
      if (fromChat) focusNode(edge.source_id ?? edge.target_id)
    },
    [focusNode],
  )

  const actions: GraphActions = useMemo(() => {
    const current = () => stateRef.current
    const update = (sessionId: number, fn: (s: SessionState) => SessionState) =>
      setState((cur) => (cur && cur.session.id === sessionId ? fn(cur) : cur))
    return {
      selectNode: (id) => {
        setSelection({ kind: 'node', id })
        chatRef.current?.scrollTo(id)
      },
      openNode: (id, highlight) => {
        setPane('chat')
        setSelection({ kind: 'node', id })
        requestAnimationFrame(() => chatRef.current?.scrollTo(id, highlight ? { text: highlight } : undefined))
        focusNode(id)
      },
      selectFile: (id) => setSelection({ kind: 'file', id }),
      followEdge: (edge) => followEdge(edge, false),
      clearSelection: () => setSelection(null),
      savePositions: (p) => {
        const s = current()
        if (!s) return
        update(s.session.id, (cur) => applyPositions(cur, p))
        api.savePositions(s.session.id, p).catch((error) => {
          fail(error)
          if (current()?.session.id === s.session.id) void reloadState(s.session.id)
        })
      },
      autoLayout: () => {
        const s = current()
        if (!s) return
        const p = autoLayout(s)
        update(s.session.id, (cur) => applyPositions(cur, p))
        api.savePositions(s.session.id, p).catch((error) => {
          fail(error)
          if (current()?.session.id === s.session.id) void reloadState(s.session.id)
        })
      },
      editParents: (id, additional) => {
        const session = current()
        if (session) setEditor({ sid: session.session.id, id, additional })
      },
      renameNode: async (id, title) => {
        const s = current()
        if (!s) return
        try {
          const node = await api.patchNode(id, title)
          update(s.session.id, (cur) => mergeNode(cur, node))
        } catch (e) {
          fail(e)
        }
      },
      reanalyze: async (id) => {
        const s = current()
        if (!s || editsInFlight.current.has(id)) return
        editsInFlight.current.add(id)
        const version = editVersion.current.get(id) ?? 0
        update(s.session.id, (cur) => patchNode(cur, id, (n) => ({ ...n, state: 'analyzing' })))
        try {
          const r = await api.reanalyze(id)
          if (version === (editVersion.current.get(id) ?? 0)) update(s.session.id, (cur) => mergeNode(cur, r.node, r.edges))
        } catch (e) {
          fail(e)
          void reloadState(s.session.id)
        } finally { editsInFlight.current.delete(id) }
      },
      uploadFile: async (nodeId, file) => {
        const s = current()
        if (!s) return
        try {
          const r = await api.uploadFile(s.session.id, nodeId, file)
          update(s.session.id, (cur) => ({ ...cur, files: [...cur.files, r.file], file_links: [...cur.file_links, r.link] }))
          if (stateRef.current?.session.id === s.session.id) setSelection({ kind: 'file', id: r.file.id })
        } catch (e) {
          fail(e)
        }
      },
      linkFile: async (fileId, nodeId) => {
        const s = current()
        if (!s) return
        try {
          const link = await api.linkFile(fileId, nodeId)
          update(s.session.id, (cur) =>
            cur.file_links.some((l) => l.file_id === fileId && l.node_id === nodeId)
              ? cur
              : { ...cur, file_links: [...cur.file_links, link] },
          )
        } catch (e) {
          fail(e)
        }
      },
      unlinkFile: async (fileId, nodeId) => {
        const s = current()
        if (!s) return
        try {
          await api.unlinkFile(fileId, nodeId)
          update(s.session.id, (cur) => ({
            ...cur,
            file_links: cur.file_links.filter((l) => !(l.file_id === fileId && l.node_id === nodeId)),
          }))
        } catch (e) {
          fail(e)
        }
      },
      deleteFile: async (fileId) => {
        const s = current()
        const file = s?.files.find((f) => f.id === fileId)
        if (!s || !window.confirm(`'${file?.filename ?? '자료'}'를 지울까요?`)) return
        try {
          await api.deleteFile(fileId)
          update(s.session.id, (cur) => ({
            ...cur,
            files: cur.files.filter((f) => f.id !== fileId),
            file_links: cur.file_links.filter((l) => l.file_id !== fileId),
          }))
          if (stateRef.current?.session.id === s.session.id) setSelection(null)
        } catch (e) {
          fail(e)
        }
      },
    }
  }, [fail, followEdge, reloadState, focusNode])

  const selectFromChat = useCallback(
    (id: number) => {
      setSelection({ kind: 'node', id })
      setPane('map')
      focusNode(id)
    },
    [focusNode],
  )
  const followFromChat = useCallback((edge: GraphEdge) => followEdge(edge, true), [followEdge])

  const sidebarProps = {
    username,logout,
    sessions, currentId: state?.session.id ?? null, modelLabel: status?.engine.label,
    onNew: newSession, onOpen: openSession, onRename: renameSession,
    onDelete: deleteSession,
  }
  const editNode = state?.session.id === editor?.sid ? state?.nodes.find(n => n.id === editor?.id) : null
  const title = state?.session.title || '새 대화'
  return (
    <div className="app" data-pane={pane}>
      <div className="desktop-sidebar"><Sidebar {...sidebarProps}/></div>
      <nav className="mobile-bar" aria-label="작업 공간">
        <button onClick={() => setSidebarOpen(true)}><Icon name="menu"/> 내 대화</button>
        <div><button aria-pressed={pane === 'chat'} onClick={() => setPane('chat')}>채팅</button>
          <button aria-pressed={pane === 'map'} onClick={() => setPane('map')}>맥락 지도</button></div>
      </nav>
      <dialog className="sidebar-drawer" ref={sidebarDialog} aria-label="대화 목록" onClose={() => setSidebarOpen(false)}>
        {sidebarOpen && <Sidebar {...sidebarProps} onClose={() => setSidebarOpen(false)}/>}
      </dialog>
      <main className="workspace" style={{'--chat-width': width+'%'} as CSSProperties}>
        <ChatPane
          toolbar={<header className="chat-header">
            <div className="header-symbol"><Icon name="chat" size={18}/></div>
            <div className="header-title"><h1 title={title}>{title}</h1></div>
            <span className="turn-count">문답 {state?.nodes.length ?? 0}개</span>
          </header>}
          ref={chatRef} state={state} busy={busy}
          selectedNodeId={selection?.kind === 'node' ? selection.id : null}
          onSend={send} onSelectNode={selectFromChat} onFollowEdge={followFromChat}
          onReanalyze={actions.reanalyze} onEditParents={actions.editParents}
        />
        <PaneDivider value={width} onChange={setWidth}/>
        <GraphPane state={state} selection={selection} focus={focus} actions={actions} />
      </main>
      {disconnected && <div className="connection-alert" role="alert">서버 연결이 끊겼습니다. 로컬 서버의 실행 상태를 확인하세요.</div>}
      {!disconnected && status?.judge.error && <div className="connection-alert" role="alert">지도 분석 모델을 준비하지 못했습니다. 서버 상태를 확인하세요.</div>}
      {state && editNode && editor && <ParentEditor key={editor.sid+'-'+editor.id} state={state} node={editNode}
        additional={editor.additional} onClose={() => setEditor(null)} onSave={async parents => {
          const result = await api.confirmParents(editor.sid, editor.id, parents)
          ++stateRequest.current
          editVersion.current.set(editor.id, (editVersion.current.get(editor.id) ?? 0) + 1)
          setState(s => s?.session.id === editor.sid ? mergeNode(s,result.node,result.edges) : s)
          if (stateRef.current?.session.id === editor.sid) notify('연결을 저장했습니다.')
        }}/>}
      {toast && <div className="toast" role="status" onClick={() => setToast(null)}>{toast}</div>}
    </div>
  )
}
