import dagre from '@dagrejs/dagre'
import type { Positions, SessionState } from '../types'

// 백엔드 app/layout.py 의 SIZES 와 같은 값
export const SIZE = {
  center: { w: 240, h: 64 },
  qa: { w: 220, h: 76 },
  file: { w: 200, h: 52 },
}

/** '자동 정렬' 버튼: 주 연결(부모 → 자식)로 트리를 만들어 위에서 아래로 다시 배치한다. */
export function autoLayout(state: SessionState): Positions {
  const g = new dagre.graphlib.Graph()
  g.setGraph({ rankdir: 'TB', nodesep: 36, ranksep: 64, marginx: 20, marginy: 20 })
  g.setDefaultEdgeLabel(() => ({}))
  g.setNode('center', { width: SIZE.center.w, height: SIZE.center.h })

  const placed = state.nodes.filter((n) => n.pos_x != null)
  for (const n of placed) g.setNode(`n${n.id}`, { width: SIZE.qa.w, height: SIZE.qa.h })
  for (const e of state.edges) {
    if (e.kind !== 'primary') continue
    const source = e.source_id == null ? 'center' : `n${e.source_id}`
    const target = `n${e.target_id}`
    if (g.hasNode(source) && g.hasNode(target)) g.setEdge(source, target)
  }
  // 자료 노드는 처음 연결된 문답의 자식처럼 배치해 자리를 확보한다
  const layoutFiles = state.files.filter((f) => {
    const link = state.file_links.find((l) => l.file_id === f.id)
    if (!link || !g.hasNode(`n${link.node_id}`)) return false
    g.setNode(`f${f.id}`, { width: SIZE.file.w, height: SIZE.file.h })
    g.setEdge(`n${link.node_id}`, `f${f.id}`)
    return true
  })
  dagre.layout(g)

  const topLeft = (id: string, w: number, h: number) => {
    const p = g.node(id) as { x: number; y: number }
    return { x: Math.round(p.x - w / 2), y: Math.round(p.y - h / 2) }
  }
  return {
    center: topLeft('center', SIZE.center.w, SIZE.center.h),
    nodes: placed.map((n) => ({ id: n.id, ...topLeft(`n${n.id}`, SIZE.qa.w, SIZE.qa.h) })),
    files: layoutFiles.map((f) => ({ id: f.id, ...topLeft(`f${f.id}`, SIZE.file.w, SIZE.file.h) })),
  }
}
