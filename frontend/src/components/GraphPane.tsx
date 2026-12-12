import { memo, useEffect, useMemo, useRef, useState } from 'react'
import {
  Background,
  Controls,
  Handle,
  MarkerType,
  MiniMap,
  Position,
  ReactFlow,
  ReactFlowProvider,
  useNodesState,
  useReactFlow,
  type Connection,
  type Edge,
  type EdgeMouseHandler,
  type FitViewOptions,
  type Node,
  type NodeMouseHandler,
  type NodeProps,
  type OnNodeDrag,
} from '@xyflow/react'
import { SIZE } from '../lib/layout'
import { searchNodes, searchTerms } from '../lib/search'
import { completeAnswer, CONTINUATION, EDGE_COLOR, graphNotice, relationLabel, TOPIC } from '../relations'
import type { FileItem, GraphEdge, Positions, QANode, Selection, SessionState } from '../types'
import { Icon } from './Icon'
import { SearchBox } from './SearchBox'

export interface GraphActions {
  selectNode(id: number): void
  /** 노드를 고르고 대화창 원문으로 이동한다. highlight 글자가 있으면 답변에서 칠한다. */
  openNode(id: number, highlight?: string): void
  selectFile(id: number): void
  followEdge(edge: GraphEdge): void
  clearSelection(): void
  savePositions(p: Positions): void
  autoLayout(): void
  editParents(id: number, additional?: number): void
  renameNode(id: number, title: string): Promise<void>
  reanalyze(id: number): Promise<void>
  uploadFile(nodeId: number, file: File): Promise<void>
  linkFile(fileId: number, nodeId: number): Promise<void>
  unlinkFile(fileId: number, nodeId: number): Promise<void>
  deleteFile(fileId: number): Promise<void>
}

interface Props {
  state: SessionState | null
  selection: Selection
  focus: { nodeId: number; tick: number } | null
  actions: GraphActions
}

type CenterNodeT = Node<{ title: string }, 'center'>
type QANodeT = Node<{ node: QANode; notice: string | null; detached: boolean; selected: boolean; match: boolean; dim: boolean }, 'qa'>
type FileNodeT = Node<{ file: FileItem; selected: boolean; dim: boolean }, 'file'>
type AnyNode = CenterNodeT | QANodeT | FileNodeT

const CenterNodeView = memo(function CenterNodeView({ data }: NodeProps<CenterNodeT>) {
  return (
    <div className="gnode center">
      <div className="center-sub"><Icon name="map" size={13}/> 대화의 시작</div>
      <div className="center-title" title={data.title}>{data.title}</div>
      <Handle type="source" position={Position.Bottom} />
    </div>
  )
})

const QANodeView = memo(function QANodeView({ data }: NodeProps<QANodeT>) {
  const n = data.node
  const classes = ['gnode', 'qa']
  if (data.selected) classes.push('selected')
  if (data.notice) classes.push('review')
  if (data.detached) classes.push('detached')
  if (data.match) classes.push('match')
  if (data.dim) classes.push('dim')
  return (
    <div className={classes.join(' ')}>
      <Handle type="target" position={Position.Top} />
      <div className="qa-head">
        <span className="qa-seq">문답 {String(n.seq).padStart(2, '0')}</span>
        {data.notice && (
          <span className="qa-review">
            {data.notice}
          </span>
        )}
      </div>
      <div className="qa-title">{n.title || n.question}</div>
      {/* 마우스를 올리면 질문 원문과 한 줄 요약을 보여 준다 */}
      <div className="qa-hover">
        <div className="qa-hover-q">Q. {n.question}</div>
        {n.summary && <div className="qa-hover-s">{n.summary}</div>}
      </div>
      <Handle type="source" position={Position.Bottom} />
      <Handle type="source" position={Position.Right} id="file" className="file-handle" title="자료와 연결" />
    </div>
  )
})

const FileNodeView = memo(function FileNodeView({ data }: NodeProps<FileNodeT>) {
  const pdf = data.file.filename.toLowerCase().endsWith('.pdf')
  return (
    <div className={`gnode file${data.selected ? ' selected' : ''}${data.dim ? ' dim' : ''}`}>
      <Handle type="target" position={Position.Left} />
      <span className={`file-icon${pdf ? ' pdf' : ''}`}>{pdf ? 'PDF' : 'DOC'}</span>
      <span className="file-name" title={data.file.filename}>
        {data.file.filename}
      </span>
    </div>
  )
})

const nodeTypes = { center: CenterNodeView, qa: QANodeView, file: FileNodeView }

// 위쪽 도구 막대와 아래쪽 범례에 노드가 가리지 않도록 여백을 둔다
const FIT_VIEW: FitViewOptions = { padding: { top: '64px', right: '32px', bottom: '56px', left: '32px' }, maxZoom: 1.1 }

function buildNodes(state: SessionState, selection: Selection, matchIds: Set<number> | null): AnyNode[] {
  const incoming = new Map<number, GraphEdge[]>()
  for (const e of state.edges) incoming.set(e.target_id, [...(incoming.get(e.target_id) ?? []), e])
  // Keep completed, unattached answers in a separate column. These positions are display-only.
  const lane = Math.max(state.session.center_x + SIZE.center.w,
    ...state.nodes.filter(n => incoming.has(n.id)).map(n => (n.pos_x ?? 0) + SIZE.qa.w),
    ...state.files.map(f => (f.pos_x ?? 0) + SIZE.file.w)) + 80
  let laneY = state.session.center_y
  // 검색 중이면 일치하는 문답만 강조하고 나머지는 흐리게
  const linkedFiles = new Set(state.file_links.filter((l) => matchIds?.has(l.node_id)).map((l) => l.file_id))
  const out: AnyNode[] = [
    {
      id: 'center',
      type: 'center',
      position: { x: state.session.center_x, y: state.session.center_y },
      data: { title: state.session.title },
      selectable: false,
    },
  ]
  for (const n of state.nodes) {
    if (!completeAnswer(n)) continue
    const parents = incoming.get(n.id) ?? []
    const detached = parents.length === 0
    const position = detached || n.pos_x == null || n.pos_y == null
      ? { x: lane, y: laneY } : { x: n.pos_x, y: n.pos_y }
    if (position.x === lane) laneY += SIZE.qa.h + 30
    out.push({
      id: `n${n.id}`,
      type: 'qa',
      position,
      draggable: !detached,
      data: {
        node: n,
        detached, notice: graphNotice(n, parents),
        selected: selection?.kind === 'node' && selection.id === n.id,
        match: matchIds?.has(n.id) ?? false,
        dim: matchIds != null && !matchIds.has(n.id),
      },
    })
  }
  for (const f of state.files) {
    out.push({
      id: `f${f.id}`,
      type: 'file',
      position: { x: f.pos_x ?? 0, y: f.pos_y ?? 0 },
      data: {
        file: f,
        selected: selection?.kind === 'file' && selection.id === f.id,
        dim: matchIds != null && !linkedFiles.has(f.id),
      },
    })
  }
  return out
}

function buildEdges(state: SessionState, selection: Selection): Edge[] {
  const visible = new Set(['center'])
  for (const n of state.nodes) if (completeAnswer(n)) visible.add(`n${n.id}`)
  for (const f of state.files) visible.add(`f${f.id}`)

  const out: Edge[] = []
  for (const e of state.edges) {
    const source = e.source_id == null ? 'center' : `n${e.source_id}`
    const target = `n${e.target_id}`
    if (!visible.has(source) || !visible.has(target)) continue
    const review = e.status === 'review'
    const topic = e.source_id == null
    const color = review ? EDGE_COLOR.review : topic ? EDGE_COLOR.topic : EDGE_COLOR.continuation
    const selected = selection?.kind === 'edge' && selection.id === e.id
    out.push({
      id: `e${e.id}`,
      source,
      target,
      label: review ? '연결 확인 필요' : topic ? TOPIC : CONTINUATION,
      style: {
        stroke: color,
        strokeWidth: selected ? 3 : 1.8,
        strokeDasharray: review ? '3 4' : topic ? '7 4' : undefined,
      },
      labelStyle: { fill: color, fontWeight: 600, fontSize: 11 },
      labelBgStyle: { fill: 'var(--panel)' },
      labelBgPadding: [4, 2],
      labelBgBorderRadius: 4,
      markerEnd: { type: MarkerType.ArrowClosed, color, width: 16, height: 16 },
      zIndex: selected ? 10 : 0,
      data: { edgeId: e.id },
    })
  }
  for (const l of state.file_links) {
    const source = `n${l.node_id}`
    const target = `f${l.file_id}`
    if (!visible.has(source) || !visible.has(target)) continue
    out.push({
      id: `l${l.file_id}-${l.node_id}`,
      source,
      sourceHandle: 'file',
      target,
      style: { stroke: '#94a3b8', strokeDasharray: '2 4' },
      selectable: false,
      focusable: false,
    })
  }
  return out
}

/** 답변 글자가 스트리밍으로 바뀔 때마다 그래프를 다시 그리지 않도록, 그래프에 보이는 값만 모은 서명. */
function graphSignature(state: SessionState | null, selection: Selection, matchIds: Set<number> | null): string {
  if (!state) return ''
  return JSON.stringify([
    state.session.id,
    state.session.title,
    state.session.center_x,
    state.session.center_y,
    state.nodes.map((n) => [n.id, n.title, n.summary, n.state, n.graph_status, Boolean(n.answer), n.pos_x, n.pos_y]),
    state.edges.map((e) => [e.id, e.source_id, e.relation, e.status, e.locked]),
    state.files.map((f) => [f.id, f.pos_x, f.pos_y]),
    state.file_links,
    selection,
    matchIds ? [...matchIds].sort((a, b) => a - b) : null,
  ])
}

export function GraphPane(props: Props) {
  // 대화가 바뀌면 지도를 통째로 새로 만들어, 노드 크기를 잰 뒤에 화면 맞춤(fitView)이 실행되게 한다
  return (
    <ReactFlowProvider key={props.state?.session.id ?? 'none'}>
      <GraphInner {...props} />
    </ReactFlowProvider>
  )
}

function GraphInner({ state, selection, focus, actions }: Props) {
  const { setCenter, getZoom } = useReactFlow()
  const [query, setQuery] = useState('')
  const hits = useMemo(() => (state ? searchNodes(state.nodes, query) : []), [state?.nodes, query])
  const matchIds = useMemo(() => (searchTerms(query).length ? new Set(hits.map((h) => h.node.id)) : null), [hits, query])
  const [nodes, setNodes, onNodesChange] = useNodesState<AnyNode>(state ? buildNodes(state, selection, null) : [])

  // sig 에 그래프에 보이는 값이 모두 들어 있으므로, sig 가 바뀔 때만 노드·연결선을 다시 만든다
  const sig = graphSignature(state, selection, matchIds)
  const built = useMemo(() => (state ? buildNodes(state, selection, matchIds) : []), [sig])
  const edges = useMemo(() => (state ? buildEdges(state, selection) : []), [sig])
  useEffect(() => setNodes(built), [built, setNodes])

  useEffect(() => {
    if (!focus) return
    const n = built.find(x => x.id === 'n' + focus.nodeId)
    if (!n) return
    setCenter(n.position.x + SIZE.qa.w / 2, n.position.y + SIZE.qa.h / 2, {
      zoom: Math.max(getZoom(), 0.85),
      duration: 400,
    })
  }, [focus])

  const onNodeClick: NodeMouseHandler<AnyNode> = (_, node) => {
    if (node.type === 'qa') {
      actions.selectNode(node.data.node.id)
      if (node.data.detached) actions.editParents(node.data.node.id)
    }
    else if (node.type === 'file') actions.selectFile(Number(node.id.slice(1)))
  }

  const onEdgeClick: EdgeMouseHandler = (_, edge) => {
    const id = (edge.data as { edgeId?: number } | undefined)?.edgeId
    const e = state?.edges.find((x) => x.id === id)
    if (e) actions.followEdge(e)
  }

  const onNodeDragStop: OnNodeDrag<AnyNode> = (_, _node, dragged) => {
    const p: Positions = { nodes: [], files: [] }
    for (const n of dragged) {
      const x = Math.round(n.position.x)
      const y = Math.round(n.position.y)
      if (n.id === 'center') p.center = { x, y }
      else if (n.id.startsWith('n')) p.nodes!.push({ id: Number(n.id.slice(1)), x, y })
      else if (n.id.startsWith('f')) p.files!.push({ id: Number(n.id.slice(1)), x, y })
    }
    actions.savePositions(p)
  }

  // 문답끼리 선을 이으면 보조 연결, 문답과 자료를 이으면 자료 연결
  const onConnect = (c: Connection) => {
    const { source, target } = c
    const num = (id: string) => Number(id.slice(1))
    if (source.startsWith('n') && target.startsWith('f')) void actions.linkFile(num(target), num(source))
    else if (source.startsWith('f') && target.startsWith('n')) void actions.linkFile(num(source), num(target))
    else if (source.startsWith('n') && target.startsWith('n')) {
      const child = state?.nodes.find(n => n.id === num(target))
      const parent = state?.nodes.find(n => n.id === num(source))
      if (parent && child && parent.seq < child.seq && parent.state === 'done') actions.editParents(child.id, parent.id)
    }
  }

  let inspector = null
  if (state && selection?.kind === 'edge') {
    const edge = state.edges.find((e) => e.id === selection.id)
    const node = state.nodes.find(n => n.id === edge?.target_id)
    if (node) inspector = <NodeInspector key={node.id} node={node} state={state} actions={actions} />
  } else if (state && selection?.kind === 'node') {
    const node = state.nodes.find((n) => n.id === selection.id)
    if (node) inspector = <NodeInspector key={node.id} node={node} state={state} actions={actions} />
  } else if (state && selection?.kind === 'file') {
    const file = state.files.find((f) => f.id === selection.id)
    if (file) inspector = <FileInspector key={file.id} file={file} state={state} actions={actions} />
  }

  // 검색에서 고른 문답은 답변 속 첫 번째 검색어 위치를 칠한다
  const highlightWord = searchTerms(query)[0]

  return (
    <section className="graph">
      <div className="graph-header">
        <h2><Icon name="map" /> 맥락 지도</h2>
        {state && (
          <SearchBox
            query={query}
            hits={hits}
            onQuery={setQuery}
            onPick={(h) => actions.openNode(h.node.id, h.field === '답변' ? highlightWord : undefined)}
          />
        )}
      </div>

      <div className="graph-body">
        {!state ? (
          <div className="graph-empty">질문을 보내면 이곳에 문답 지도가 그려져요.</div>
        ) : (
          <>
            <ReactFlow
              nodes={nodes}
              edges={edges}
              nodeTypes={nodeTypes}
              onNodesChange={onNodesChange}
              onNodeClick={onNodeClick}
              onEdgeClick={onEdgeClick}
              onPaneClick={() => actions.clearSelection()}
              onNodeDragStop={onNodeDragStop}
              onConnect={onConnect}
              colorMode="light"
              ariaLabelConfig={{ 'controls.zoomIn.ariaLabel': '확대', 'controls.zoomOut.ariaLabel': '축소', 'controls.fitView.ariaLabel': '전체 보기' }}
              minZoom={0.15}
              maxZoom={1.75}
              deleteKeyCode={null}
              fitView
              fitViewOptions={FIT_VIEW}
            >
              <Background gap={20} size={1} />
              <Controls showInteractive={false} />
              <MiniMap
                pannable
                zoomable
                nodeColor={(n) =>
                  n.type === 'center' ? '#235d4f' : n.type === 'file' ? '#aab1aa' : (n as QANodeT).data.detached ? '#c39960' : '#8bb8a7'
                }
              />
            </ReactFlow>
            <div className="graph-toolbar">
              <button onClick={actions.autoLayout} title="주 연결에 따라 문답 배치"><Icon name="grid" size={14}/> 자동 정렬</button>
            </div>
            <Legend />
          </>
        )}
      </div>
      {inspector}
    </section>
  )
}

function Legend() {
  return <div className="legend" aria-label="연결 범례"><span><i className="topic"/>새 주제</span>
    <span><i/>이어지는 대화</span></div>
}

function useBusy() {
  const [busy, setBusy] = useState(false)
  const run = async (fn: () => Promise<void>) => {
    setBusy(true)
    try {
      await fn()
    } finally {
      setBusy(false)
    }
  }
  return [busy, run] as const
}

function NodeInspector({ node, state, actions }: { node: QANode; state: SessionState; actions: GraphActions }) {
  const [busy, run] = useBusy()
  const [title, setTitle] = useState(node.title)
  const fileInput = useRef<HTMLInputElement>(null)
  useEffect(() => setTitle(node.title), [node.title])
  const files = state.file_links
    .filter((l) => l.node_id === node.id)
    .map((l) => state.files.find((f) => f.id === l.file_id))
    .filter((f): f is FileItem => Boolean(f))
  const incoming = state.edges.filter(e => e.target_id === node.id)
  const locked = incoming.some(e => e.locked)
  const notice = graphNotice(node, incoming)

  return (
    <aside className="inspector">
      <div className="insp-head">
        <span className="insp-kind">문답 #{node.seq}</span>
        <button className="icon" onClick={actions.clearSelection} aria-label="닫기">
          ✕
        </button>
      </div>
      <form
        className="title-form"
        onSubmit={(e) => {
          e.preventDefault()
          if (title.trim() && title !== node.title) void run(() => actions.renameNode(node.id, title.trim()))
        }}
      >
        <input value={title} maxLength={60} onChange={(e) => setTitle(e.target.value)} aria-label="노드 제목" />
        <button type="submit" disabled={busy || !title.trim() || title === node.title}>
          저장
        </button>
      </form>
      <p className="insp-question">Q. {node.question}</p>
      {node.summary && <p className="insp-summary">{node.summary}</p>}
      <div className="insp-parents">
        <span className="context-label">{notice || relationLabel(incoming)}</span>
        {incoming.filter(e => e.source_id != null).map(e => {
          const parent = state.nodes.find(n => n.id === e.source_id)
          return parent && <button className="parent-link" key={e.id} title={parent.title || parent.question}
            onClick={() => actions.openNode(parent.id)}>#{parent.seq} {parent.title || parent.question}</button>
        })}
        {locked && <span className="manual-badge"><Icon name="check" size={13}/>사용자 확정</span>}
        <button onClick={() => actions.editParents(node.id)}><Icon name="link" size={14}/>연결 설정</button>
        <button onClick={() => actions.openNode(node.id)}>원문 보기</button>
      </div>
      <div className="insp-files">
        <div className="insp-sub">연결된 자료</div>
        {files.length === 0 && <div className="muted small">아직 없어요.</div>}
        {files.map((f) => (
          <div key={f.id} className="file-row">
            <a href={`/api/files/${f.id}`} download>
              {f.filename}
            </a>
            <span className="muted small">{formatSize(f.size)}</span>
            <button className="link" onClick={() => run(() => actions.unlinkFile(f.id, node.id))}>
              연결 해제
            </button>
          </div>
        ))}
        <input
          ref={fileInput}
          type="file"
          accept=".pdf,.docx"
          hidden
          onChange={(e) => {
            const f = e.target.files?.[0]
            e.target.value = ''
            if (f) void run(() => actions.uploadFile(node.id, f))
          }}
        />
        <button disabled={busy} onClick={() => fileInput.current?.click()}>
          ＋ 자료 올리기 (PDF·Word)
        </button>
      </div>
      <div className="insp-actions">
        <button disabled={busy || locked || node.state !== 'done'} onClick={() => run(() => actions.reanalyze(node.id))} title="확정하지 않은 연결만 다시 판단해요">
          다시 분석
        </button>
      </div>
    </aside>
  )
}

function FileInspector({ file, state, actions }: { file: FileItem; state: SessionState; actions: GraphActions }) {
  const [busy, run] = useBusy()
  const linked = state.file_links
    .filter((l) => l.file_id === file.id)
    .map((l) => state.nodes.find((n) => n.id === l.node_id))
    .filter((n): n is QANode => Boolean(n))
  return (
    <aside className="inspector">
      <div className="insp-head">
        <span className="insp-kind">자료</span>
        <button className="icon" onClick={actions.clearSelection} aria-label="닫기">
          ✕
        </button>
      </div>
      <div className="insp-route">{file.filename}</div>
      <div className="muted small">{formatSize(file.size)}</div>
      <div className="insp-sub">연결된 문답</div>
      {linked.length === 0 && <div className="muted small">연결된 문답이 없어요.</div>}
      {linked.map((n) => (
        <div key={n.id} className="file-row">
          <button className="link" onClick={() => actions.selectNode(n.id)}>
            #{n.seq} {n.title}
          </button>
          <button className="link" disabled={busy} onClick={() => run(() => actions.unlinkFile(file.id, n.id))}>
            연결 해제
          </button>
        </div>
      ))}
      <p className="insp-tip">문답 노드 오른쪽의 작은 점을 이 자료로 끌어다 놓으면 다른 문답에도 연결돼요.</p>
      <div className="insp-actions">
        <a className="button" href={`/api/files/${file.id}`} download>
          다운로드
        </a>
        <button className="danger" disabled={busy} onClick={() => run(() => actions.deleteFile(file.id))}>
          삭제
        </button>
      </div>
    </aside>
  )
}

function formatSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`
}
