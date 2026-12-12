import type { CSSProperties } from 'react'

const paths = {
  map: 'M3 6.5 9 4l6 2.5L21 4v13.5L15 20l-6-2.5L3 20z M9 4v13.5 M15 6.5V20',
  chat: 'M20 12.5a4 4 0 0 1-4 4H9l-5 4v-4a3 3 0 0 1-1-2.4V7a4 4 0 0 1 4-4h9a4 4 0 0 1 4 4z M7.5 8h8 M7.5 11.5h5',
  branch: 'M6 4v12.5a3 3 0 1 0 2 0 M6 11h5a5 5 0 0 0 5-5 M14 4a2 2 0 1 0 4 0 2 2 0 1 0-4 0',
  plus: 'M12 5v14 M5 12h14',
  edit: 'm4 16-.5 4.5L8 20l11-11-4-4z M13 7l4 4',
  trash: 'M4 6h16 M9 6V4h6v2 M6 6l1 14h10l1-14 M10 10v6 M14 10v6',
  x: 'm6 6 12 12 M18 6 6 18',
  arrow: 'M12 19V5 M6 11l6-6 6 6',
  menu: 'M3 5h18v14H3z M9 5v14',
  search: 'M10 4a6 6 0 1 0 0 12 6 6 0 1 0 0-12 M15 15l5 5',
  book: 'M3 5c3-1 6-1 9 1 3-2 6-2 9-1v13c-3-1-6-1-9 1-3-2-6-2-9-1z M12 6v13',
  grid: 'M10 3h4v4h-4z M3 16h5v4H3z M16 16h5v4h-5z M12 7v5 M5.5 16v-4h13v4',
  clip: 'm7 14 7-7a2 2 0 1 1 3 3l-8 8a4 4 0 0 1-6-6l9-9',
  check: 'm5 12 4 4L19 6',
  link: 'm10 8 3-3a4 4 0 0 1 6 6l-3 3 M14 16l-3 3a4 4 0 0 1-6-6l3-3 M9 15l6-6',
} as const

export function Icon({ name, size = 18, style }: { name: keyof typeof paths; size?: number; style?: CSSProperties }) {
  return <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.65"
    strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" style={style}><path d={paths[name]} /></svg>
}

