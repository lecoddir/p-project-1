import type { KeyboardEvent, PointerEvent } from 'react'

export function PaneDivider({ value, onChange }: { value: number; onChange: (v: number) => void }) {
  const clamp = (v: number) => onChange(Math.min(66, Math.max(34, Math.round(v))))
  function drag(e: PointerEvent<HTMLDivElement>) {
    if (!e.currentTarget.hasPointerCapture(e.pointerId)) return
    const rect = e.currentTarget.parentElement!.getBoundingClientRect()
    clamp((e.clientX - rect.left) * 100 / rect.width)
  }
  function key(e: KeyboardEvent<HTMLDivElement>) {
    if (e.key === 'ArrowLeft' || e.key === 'ArrowRight' || e.key === 'Home' || e.key === 'End') {
      e.preventDefault()
      clamp(e.key === 'Home' ? 34 : e.key === 'End' ? 66 : value + (e.key === 'ArrowLeft' ? -2 : 2))
    }
  }
  return <div className="pane-divider" role="separator" aria-label="채팅과 지도 너비 조절" aria-orientation="vertical"
    aria-valuemin={34} aria-valuemax={66} aria-valuenow={value} tabIndex={0} onKeyDown={key}
    onPointerDown={e => {e.currentTarget.setPointerCapture(e.pointerId); e.preventDefault()}}
    onPointerMove={drag} onPointerUp={e => e.currentTarget.releasePointerCapture(e.pointerId)} />
}

