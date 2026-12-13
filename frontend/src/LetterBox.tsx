import { useRef, useState, type PointerEvent } from 'react'

export type Box = [number, number, number, number]
export function LetterBox({
  src,
  initial,
  close,
  apply,
}: {
  src: string
  initial: Box | null
  close: () => void
  apply: (box: Box) => void
}) {
  const [box, set] = useState(initial)
  const start = useRef<number[] | null>(null)
  function point(e: PointerEvent<HTMLDivElement>) {
    const r = e.currentTarget.getBoundingClientRect()
    return [(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height].map((t) =>
      Math.min(1, Math.max(0, t)),
    )
  }
  return (
    <div className="overlay">
      <section className="letters">
        <h2>Выделите надпись на фотографии</h2>
        <p>
          Обведите все строки одной рамкой. Оставьте вокруг букв немного однотонного фона, не
          захватывайте края предмета.
        </p>
        <div
          className="letter-area"
          onPointerDown={(e) => {
            e.currentTarget.setPointerCapture(e.pointerId)
            start.current = point(e)
            set(null)
          }}
          onPointerMove={(e) => {
            if (start.current) {
              const [a, b] = start.current,
                [x, y] = point(e)
              set([Math.min(a, x), Math.min(b, y), Math.max(a, x), Math.max(b, y)])
            }
          }}
          onLostPointerCapture={() => {
            start.current = null
          }}
        >
          <img draggable={false} src={src} />
          {box && (
            <div
              style={{
                left: box[0] * 100 + '%',
                top: box[1] * 100 + '%',
                width: (box[2] - box[0]) * 100 + '%',
                height: (box[3] - box[1]) * 100 + '%',
              }}
            />
          )}
        </div>
        <div className="switch">
          <button onClick={close}>Отмена</button>
          <button
            className="on"
            disabled={!box || box[2] - box[0] < 0.01 || box[3] - box[1] < 0.01}
            onClick={() => box && apply(box)}
          >
            Перенести контуры
          </button>
        </div>
      </section>
    </div>
  )
}
