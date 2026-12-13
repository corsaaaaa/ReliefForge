import { useEffect, useRef, useState, type PointerEvent } from 'react'

type Point = [number, number]
export type Stroke = { add: boolean; radius: number; points: Point[] }

export function drawStroke(ctx: CanvasRenderingContext2D, line: Stroke) {
  const { width, height } = ctx.canvas
  const r = Math.max(1, Math.round(line.radius * Math.min(width, height)))
  ctx.lineCap = 'round'
  ctx.lineJoin = 'round'
  ctx.lineWidth = r * 2
  ctx.strokeStyle = line.add ? 'white' : 'black'
  ctx.beginPath()
  const [x, y] = line.points[0]
  ctx.moveTo(x * width, y * height)
  for (const [u, v] of line.points) ctx.lineTo(u * width, v * height)
  if (line.points.length === 1) ctx.lineTo(x * width + 0.01, y * height)
  ctx.stroke()
}

export function MaskEditor({
  photo,
  mask,
  threshold,
  strokes,
  close,
  apply,
}: {
  photo: string
  mask: string
  threshold: number
  strokes: Stroke[]
  close: () => void
  apply: (s: Stroke[]) => void
}) {
  const [lines, set] = useState(strokes)
  const [add, mode] = useState(true)
  const [radius, size] = useState(0.03)
  const [base, ready] = useState<ImageData>()
  const canvas = useRef<HTMLCanvasElement>(null)
  const active = useRef<Stroke | null>(null)
  useEffect(() => {
    const image = new Image()
    image.onload = () => {
      const el = canvas.current!
      el.width = image.width
      el.height = image.height
      const ctx = el.getContext('2d')!
      ctx.drawImage(image, 0, 0)
      const data = ctx.getImageData(0, 0, el.width, el.height)
      const p = data.data
      for (let i = 0; i < p.length; i += 4)
        p[i] = p[i + 1] = p[i + 2] = p[i] >= threshold * 255 ? 255 : 0
      ready(data)
    }
    image.src = mask
    return () => {
      image.onload = null
    }
  }, [mask, threshold])
  useEffect(() => {
    if (!base) return
    const ctx = canvas.current!.getContext('2d')!
    ctx.putImageData(base, 0, 0)
    for (const line of lines) drawStroke(ctx, line)
  }, [lines, base])
  function move(e: PointerEvent<HTMLCanvasElement>) {
    const line = active.current
    if (!line || line.points.length >= 5000) return
    const { left, top, width, height } = e.currentTarget.getBoundingClientRect()
    const clamp = (n: number) => Math.max(0, Math.min(1, n))
    line.points.push([clamp((e.clientX - left) / width), clamp((e.clientY - top) / height)])
    drawStroke(e.currentTarget.getContext('2d')!, { ...line, points: line.points.slice(-2) })
  }
  function finish() {
    const line = active.current
    if (line?.points.length) set((old) => [...old, line])
    active.current = null
  }
  return (
    <div className="overlay">
      <section className="editor">
        <h2>Маска · светлая область останется</h2>
        <div className="switch">
          <button className={add ? 'on' : ''} onClick={() => mode(true)}>
            Добавить
          </button>
          <button className={!add ? 'on' : ''} onClick={() => mode(false)}>
            Убрать
          </button>
          <button disabled={!lines.length} onClick={() => set(lines.slice(0, -1))}>
            Назад
          </button>
          <button onClick={() => set([])}>Сбросить</button>
        </div>
        <label>
          Радиус кисти · {+(radius * 100).toFixed(1)}%
          <input
            type="range"
            min=".003"
            max=".15"
            step=".001"
            value={radius}
            onChange={(e) => size(+e.target.value)}
          />
        </label>
        <div className="paint" style={{ backgroundImage: `url(${photo})` }}>
          <canvas
            ref={canvas}
            onPointerDown={(e) => {
              if (!base || active.current || lines.length >= 150) return
              e.currentTarget.setPointerCapture(e.pointerId)
              active.current = { add, radius, points: [] }
              move(e)
            }}
            onPointerMove={move}
            onPointerUp={finish}
            onPointerCancel={finish}
          />
        </div>
        <div className="switch">
          <button onClick={close}>Отмена</button>
          <button className="on" onClick={() => apply(lines)}>
            Применить
          </button>
        </div>
      </section>
    </div>
  )
}
