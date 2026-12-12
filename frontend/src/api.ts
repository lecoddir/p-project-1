import type {
  FileItem,
  FileLink,
  GraphEdge,
  Positions,
  QANode,
  Quote,
  Session,
  SessionState,
  Status,
} from './types'

export type AskEvent =
  | { type: 'node'; node: QANode }
  | { type: 'delta'; node_id: number; text: string }
  | { type: 'answer_done'; node_id: number }
  | { type: 'graph'; node: QANode; edges: GraphEdge[] }
  | { type: 'error'; node_id?: number; stage?: 'graph'; message: string }

export function makeClient(signal: AbortSignal, csrf: string, expired: () => void) {
  async function scopedFetch(url: string, options: RequestInit) {
    signal.throwIfAborted()
    const headers=new Headers(options.headers)
    headers.set('X-CSRF-Token',csrf)
    const response=await fetch(url,{...options,headers,signal,cache:'no-store',credentials:'same-origin'})
    signal.throwIfAborted()
    if(response.status===401 || (response.status===403 && response.headers.get('X-Account-Stale')==='1'))expired()
    return response
  }
async function request<T>(method: string, url: string, body?: unknown): Promise<T> {
  const isForm = body instanceof FormData
  const res = await scopedFetch(url, {
    method,
    headers: body === undefined || isForm ? undefined : { 'Content-Type': 'application/json' },
    body: body === undefined ? undefined : isForm ? body : JSON.stringify(body),
  })
  if (!res.ok) throw new Error(await errorMessage(res))
  const data=await res.json()
  signal.throwIfAborted()
  return data as T
}

async function errorMessage(res: Response): Promise<string> {
  try {
    const data = await res.json()
    if (typeof data?.detail === 'string') return data.detail
    if (Array.isArray(data?.detail)) return '입력값을 확인해 주세요.'
  } catch {
    // 본문이 JSON이 아니면 상태 코드로 안내한다
  }
  if (res.status >= 500) return '서버 오류가 났어요. 백엔드 창의 로그를 확인해 주세요.'
  return `요청이 실패했어요 (${res.status})`
}

const api = {
  status: () => request<Status>('GET', '/api/status'),
  sessions: () => request<Session[]>('GET', '/api/sessions'),
  createSession: (title?: string) => request<Session>('POST', '/api/sessions', { title }),
  confirmParents: (sid: number, nid: number, parents: (number | 'ROOT')[]) =>
    request<{node: QANode; edges: GraphEdge[]}>('PUT', `/api/sessions/${sid}/nodes/${nid}/parents`, {parents}),
  session: (id: number) => request<SessionState>('GET', `/api/sessions/${id}`),
  renameSession: (id: number, title: string) => request<Session>('PATCH', `/api/sessions/${id}`, { title }),
  deleteSession: (id: number) => request<{ ok: boolean }>('DELETE', `/api/sessions/${id}`),
  savePositions: (id: number, body: Positions) => request<{ ok: boolean }>('POST', `/api/sessions/${id}/positions`, body),
  patchNode: (id: number, title: string) => request<QANode>('PATCH', `/api/nodes/${id}`, { title }),
  reanalyze: (id: number) => request<{ node: QANode; edges: GraphEdge[] }>('POST', `/api/nodes/${id}/reanalyze`),
  uploadFile: (sid: number, nodeId: number, file: File) => {
    const form = new FormData()
    form.append('node_id', String(nodeId))
    form.append('file', file)
    return request<{ file: FileItem; link: FileLink }>('POST', `/api/sessions/${sid}/files`, form)
  },
  deleteFile: (id: number) => request<{ ok: boolean }>('DELETE', `/api/files/${id}`),
  linkFile: (fileId: number, nodeId: number) => request<FileLink>('POST', `/api/files/${fileId}/links`, { node_id: nodeId }),
  unlinkFile: (fileId: number, nodeId: number) => request<{ ok: boolean }>('DELETE', `/api/files/${fileId}/links/${nodeId}`),
}

/** 질문을 보내고, 서버가 보내는 이벤트(SSE)를 하나씩 onEvent로 넘긴다. */
async function ask(
  sid: number,
  body: { question: string; quote: Quote | null },
  onEvent: (event: AskEvent) => void,
): Promise<void> {
  const res = await scopedFetch(`/api/sessions/${sid}/ask`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
  if (!res.ok || !res.body) throw new Error(await errorMessage(res))
  const reader = res.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  let completed = false
  for (;;) {
    const { value, done } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })
    let cut: number
    while ((cut = buffer.indexOf('\n\n')) >= 0) {
      const block = buffer.slice(0, cut)
      buffer = buffer.slice(cut + 2)
      for (const line of block.split('\n')) {
        if (!line.startsWith('data: ')) continue
        const event = JSON.parse(line.slice(6)) as AskEvent
        if (event.type === 'graph' || event.type === 'error') completed = true
        signal.throwIfAborted()
        onEvent(event)
      }
    }
  }
  if (!completed) throw new Error('응답 연결이 중단됐습니다. 저장된 문답을 다시 확인해 주세요.')
}

return {api,ask}
}
