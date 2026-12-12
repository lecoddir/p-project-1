export type Relation = 'new_topic' | 'elaborate' | 'example' | 'compare' | 'correct'
export type NodeState = 'answering' | 'analyzing' | 'done' | 'error'
export type EngineId = 'gasp_v1'
export type Origin = 'judge' | 'quote' | 'baseline' | 'user' | 'answer_ai'

export interface JudgeCandidate {
  id: number
  seq: number
  p: number
  sim: number
}

export interface JudgeDetail {
  mode?: 'model' | 'baseline'
  graph_engine?: {engine_id?: EngineId; status?: string; semantic_call_count?: number; provider?: string}
  model?: string
  ms?: number
  center_p?: number
  candidates?: JudgeCandidate[]
  relation_p?: Record<string, number> | null
  cues?: Record<string, boolean>
  accept?: number
  note?: string
}

export interface QANode {
  id: number
  session_id: number
  seq: number
  question: string
  answer: string
  title: string
  summary: string
  quote_node_id: number | null
  quote_text: string | null
  quote_start: number | null
  quote_end: number | null
  state: NodeState
  graph_status: 'pending' | 'error' | 'manual' | 'resolved' | null
  error: string | null
  judge_ms: number | null
  judge_detail: JudgeDetail | null
  pos_x: number | null
  pos_y: number | null
  created_at: string
}

export interface GraphEdge {
  id: number
  session_id: number
  source_id: number | null // null 이면 중심(새 주제)
  target_id: number
  kind: 'primary' | 'ref'
  relation: Relation
  origin: Origin
  status: 'ok' | 'review'
  confidence: number | null
  evidence: string | null
  evidence_start: number | null
  evidence_end: number | null
  locked: number
}

export interface FileItem {
  id: number
  session_id: number
  filename: string
  mime: string | null
  size: number
  pos_x: number | null
  pos_y: number | null
}

export interface FileLink {
  file_id: number
  node_id: number
}

export interface Session {
  engine_id: EngineId
  id: number
  title: string
  center_x: number
  center_y: number
  created_at: string
  updated_at: string
  node_count?: number
}

export interface SessionState {
  session: Session
  nodes: QANode[]
  edges: GraphEdge[]
  files: FileItem[]
  file_links: FileLink[]
}

export interface Quote {
  node_id: number
  text: string
  start: number | null
  end: number | null
}

export interface Status {
  engine: { id: EngineId; version: '2.1.0'; label: string; without: null }
  answer: { mock: boolean; model: string }
  judge: { ready: boolean; loading: boolean; error: string | null }
}

export type Selection =
  | { kind: 'node'; id: number }
  | { kind: 'edge'; id: number }
  | { kind: 'file'; id: number }
  | null

export interface Positions {
  center?: { x: number; y: number }
  nodes?: { id: number; x: number; y: number }[]
  files?: { id: number; x: number; y: number }[]
}

export interface Highlight {
  start?: number | null
  end?: number | null
  text?: string | null
}
