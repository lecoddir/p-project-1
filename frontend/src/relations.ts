import type { GraphEdge, QANode } from './types'

export const TOPIC = '새 주제'
export const CONTINUATION = '이어지는 대화'
export const EDGE_COLOR = { topic: '#798681', continuation: '#307866', review: '#995c20' }

export function relationLabel(edges: GraphEdge[]): string | null {
  if (!edges.length) return null
  return edges.some(e => e.source_id !== null) ? CONTINUATION : TOPIC
}

export function completeAnswer(node: QANode) {
  return Boolean(node.answer) && (node.state === 'analyzing' || node.state === 'done')
}

export function graphNotice(node: QANode, edges: GraphEdge[]) {
  if (!completeAnswer(node)) return null
  if (node.state === 'analyzing') return '연결 분석 중'
  if (node.graph_status === 'error') return '연결 분석 실패'
  if (node.graph_status === 'pending' || edges.some(e => e.status === 'review') || !edges.length) return '연결 확인 필요'
  return null
}
