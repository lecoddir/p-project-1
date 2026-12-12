import { useEffect, useRef, useState } from 'react'
import type { FormEvent } from 'react'
import App from './App'
import { Icon } from './components/Icon'
import { makeClient } from './api'
import './account.css'

type Auth = { user: string | null; csrf: string; signup_mode?: 'open' | 'invite' | 'closed' }
type Screen = Auth & { client: ReturnType<typeof makeClient>; serial: number }
const channelName = 'linktomap:account-change'

export default function AccountGate() {
  const [screen, setScreen] = useState<Screen | null>(null)
  const [register, setRegister] = useState(false)
  const [notice, setNotice] = useState('')
  const [busy, setBusy] = useState(false)
  const generation = useRef(0)
  const controller = useRef(new AbortController())
  const broadcast = useRef<BroadcastChannel | null>(null)
  function clear() {
    controller.current.abort()
    controller.current = new AbortController()
    generation.current++
    setScreen(null)
    setBusy(false)
    return generation.current
  }
  function apply(auth: Auth, serial: number) {
    if (generation.current !== serial) return
    const client = makeClient(controller.current.signal, auth.csrf, () => {
      setNotice('인증이 변경되었거나 만료되었습니다. 계정을 확인해 주세요.')
      void refresh()
    })
    setScreen({ ...auth, client, serial })
  }
  async function refresh() {
    const serial = clear()
    try {
      const r = await fetch('/api/auth/me', { cache:'no-store', signal:controller.current.signal })
      if (!r.ok) throw Error()
      apply(await r.json(),serial)
    } catch {
      if (serial === generation.current) setNotice('인증 상태를 확인할 수 없습니다.')
    }
  }
  useEffect(() => {
    const ch = new BroadcastChannel(channelName)
    broadcast.current=ch
    ch.onmessage=() => { setNotice('계정 상태가 변경되었습니다.'); void refresh() }
    void refresh()
    const restore=(event:PageTransitionEvent) => { if(event.persisted) void refresh() }
    window.addEventListener('pageshow', restore)
    return () => { ++generation.current; controller.current.abort(); ch.close(); window.removeEventListener('pageshow',restore) }
  }, [])
  async function submit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault()
    if (!screen || busy) return
    const form=e.currentTarget
    const serial=screen.serial
    const values=Object.fromEntries(new FormData(form))
    setBusy(true)
    setNotice('')
    try {
      const r=await fetch('/api/auth/'+(register?'register':'login'),{method:'POST',cache:'no-store',
        headers:{'Content-Type':'application/json','X-CSRF-Token':screen.csrf},body:JSON.stringify(values),
        signal:controller.current.signal})
      const data=await r.json()
      if(serial!==generation.current)return
      if(!r.ok)throw Error(data.detail || '인증 요청에 실패했습니다.')
      form.reset()
      if(register){setRegister(false);setNotice('가입되었습니다. 로그인해 주세요.')}
      else {apply(data,clear());broadcast.current?.postMessage('changed')}
    } catch(e) {if(serial===generation.current)setNotice(e instanceof Error?e.message:'연결에 실패했습니다.')}
    finally {if(serial===generation.current)setBusy(false)}
  }
  async function logout(){
    if(!screen)return
    const token=screen.csrf
    const serial=clear()
    try {
      const r=await fetch('/api/auth/logout',{method:'POST',headers:{'X-CSRF-Token':token},signal:controller.current.signal})
      if(!r.ok && r.status!==401) throw Error()
      if(serial===generation.current) {setNotice('로그아웃했습니다.');broadcast.current?.postMessage('changed')}
    } catch {if(serial===generation.current)setNotice('로그아웃을 확인할 수 없습니다. 연결을 확인해 주세요.')}
    finally {if(serial===generation.current)void refresh()}
  }
  if(screen?.user)return <App key={screen.serial} username={screen.user} client={screen.client} logout={logout}/>
  return <main className="account-page"><section className="account-panel" aria-label="계정">
    <div className="brand"><span className="brand-mark"><Icon name="map" size={22}/></span> LinkToMap</div>
    <h1>{screen?(register?'회원가입':'로그인'):'인증 확인 중'}</h1>
    {notice&&<p role="status">{notice}</p>}
    {!screen ? notice && <button onClick={refresh}>다시 확인</button> :
    <form key={String(register)} onSubmit={submit}>
      <label>아이디<input autoComplete="username" name="username" required pattern="[A-Za-z0-9_]{4,24}" maxLength={24}/></label>
      <label>비밀번호<input type="password" autoComplete={register?'new-password':'current-password'} name="password" required minLength={8} maxLength={128}/></label>
      {register&&<><label>비밀번호 확인<input type="password" autoComplete="new-password" name="confirmation" required minLength={8} maxLength={128}/></label>
      {screen.signup_mode !== 'open' && <label>초대코드<input type="password" autoComplete="off" name="invite" required maxLength={256}/></label>}</>}
      <button className="primary block" disabled={busy}>{register?'가입하기':'로그인'}</button>
      <button type="button" disabled={busy || screen.signup_mode === 'closed'} onClick={()=>{setRegister(!register);setNotice('')}}>{register?'로그인으로 돌아가기':'회원가입'}</button>
    </form>}
  </section></main>
}
