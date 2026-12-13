import { useEffect, useRef, useState } from 'react'
import { Canvas, useThree, type ThreeEvent } from '@react-three/fiber'
import { OrbitControls } from '@react-three/drei'
import * as T from 'three'

const tools = ['Вращать', 'Поднять', 'Вдавить', 'Сгладить', 'Выровнять', 'Восстановить']
type Brush = { tool: number; radius: number; power: number }

class Surface {
  geometry: T.BufferGeometry
  xyz: Float32Array
  original: Float32Array
  neighbors: number[][]
  history: Float32Array[] = []
  center = new T.Vector3()
  normal = new T.Vector3()
  constructor(source: T.BufferGeometry) {
    this.geometry = source.clone()
    this.xyz = this.geometry.attributes.position.array as Float32Array
    this.original = this.xyz.slice()
    this.neighbors = Array.from({ length: this.xyz.length / 3 }, () => [])
    const f = this.geometry.index!.array
    for (let i = 0; i < f.length; i += 3) {
      const a = f[i],
        b = f[i + 1],
        c = f[i + 2]
      this.neighbors[a].push(b)
      this.neighbors[b].push(c)
      this.neighbors[c].push(a)
    }
  }
  update() {
    this.geometry.attributes.position.needsUpdate = true
    this.geometry.computeBoundingSphere()
    this.geometry.computeBoundingBox()
  }
  dab(start: number, point: T.Vector3, brush: Brush) {
    // Only visit the connected patch under the cursor, not the opposite wall.
    const visited = new Set([start]),
      previous = this.xyz.slice()
    const p = new T.Vector3(),
      q = new T.Vector3(),
      avg = new T.Vector3()
    for (const i of visited) {
      p.fromArray(previous, i * 3)
      const d = p.distanceTo(point) / brush.radius
      if (d >= 1) continue
      const k = brush.power * (1 - d * d) ** 2
      avg.set(0, 0, 0)
      for (const j of this.neighbors[i]) {
        visited.add(j)
        if (brush.tool === 3) avg.add(q.fromArray(previous, 3 * j))
      }
      if (brush.tool === 3) p.lerp(avg.divideScalar(this.neighbors[i].length), k)
      else if (brush.tool === 4)
        p.addScaledVector(this.normal, k * (this.center.dot(this.normal) - p.dot(this.normal)))
      else if (brush.tool === 5) p.lerp(q.fromArray(this.original, i * 3), k)
      else p.addScaledVector(this.normal, (brush.tool === 1 ? 1 : -1) * k * brush.radius * 0.07)
      p.toArray(this.xyz, i * 3)
    }
    this.update()
  }
}

function Workpiece({
  surface,
  brush,
  changed,
}: {
  surface: Surface
  brush: Brush
  changed: () => void
}) {
  const invalidate = useThree((s) => s.invalidate)
  const last = useRef<T.Vector3 | null>(null)
  const cursor = useRef<T.Mesh>(null)
  function paint(e: ThreeEvent<PointerEvent>, first = false) {
    if (!brush.tool || !e.face) return
    e.stopPropagation()
    const hit = e.object.worldToLocal(e.point.clone())
    if (cursor.current) {
      cursor.current.visible = true
      cursor.current.position.copy(hit)
    }
    if (first) {
      surface.center.copy(hit)
      surface.normal.copy(e.face.normal)
      surface.history.push(surface.xyz.slice())
      if (surface.history.length > 10) surface.history.shift()
      changed()
    } else if (!(e.buttons & 1) || !last.current || last.current.distanceTo(hit) < brush.radius * 0.09)
      return
    last.current = hit
    surface.dab(e.face.a, hit, brush)
    invalidate()
  }
  return (
    <>
      <group rotation-x={-Math.PI / 2}>
        <mesh
          geometry={surface.geometry}
          onPointerDown={(e) => {
            if (e.button === 0) paint(e, true)
          }}
          onPointerMove={(e) => paint(e)}
          onPointerUp={() => {
            last.current = null
          }}
          onPointerOut={() => {
            last.current = null
            if (cursor.current) cursor.current.visible = false
          }}
        >
          <meshStandardMaterial flatShading color="#deb786" />
        </mesh>
        {!!brush.tool && (
          <mesh visible={false} ref={cursor} raycast={() => null}>
            <sphereGeometry args={[brush.radius, 28, 16]} />
            <meshBasicMaterial transparent opacity={0.28} color="#c4f585" depthWrite={false} />
          </mesh>
        )}
      </group>
      <OrbitControls makeDefault enableRotate={!brush.tool} />
    </>
  )
}

export function Sculpt({
  geometry,
  size,
  close,
  save,
}: {
  geometry: T.BufferGeometry
  size: number[]
  close: () => void
  save: (blob: Blob) => void
}) {
  const [surface] = useState(() => new Surface(geometry))
  const extent = Math.max(...size)
  const [brush, set] = useState({ tool: 0, radius: extent * 0.06, power: 0.3 })
  const [, refresh] = useState(0)
  const changed = () => refresh((n) => n + 1)
  useEffect(() => () => surface.geometry.dispose(), [surface])
  return (
    <div className="overlay">
      <section className="sculpt">
        <h2>Скульптура · правка сетки</h2>
        <div className="switch">
          {tools.map((name, i) => (
            <button
              key={name}
              className={brush.tool === i ? 'on' : ''}
              onClick={() => set({ ...brush, tool: i })}
            >
              {name}
            </button>
          ))}
        </div>
        <div className="workpiece">
          <Canvas
            camera={{
              position: [extent * 1.7, extent * 0.95, extent * 0.65],
              near: extent * 0.001,
              far: extent * 20,
              fov: 40,
            }}
          >
            <hemisphereLight intensity={1.2} />
            <directionalLight position={[4, 5, 2]} intensity={2.8} />
            <group position={[0, -size[2] / 2, 0]}>
              <Workpiece {...{ surface, brush, changed }} />
            </group>
          </Canvas>
        </div>
        <div className="pair">
          <label>
            Радиус · {brush.radius.toFixed(2)} мм
            <input
              type="range"
              min={extent * 0.005}
              max={extent * 0.22}
              step={extent * 0.001}
              value={brush.radius}
              onChange={(e) => set({ ...brush, radius: +e.target.value })}
            />
          </label>
          <label>
            Сила · {Math.round(brush.power * 100)}%
            <input
              type="range"
              min=".02"
              max="1"
              step=".01"
              value={brush.power}
              onChange={(e) => set({ ...brush, power: +e.target.value })}
            />
          </label>
        </div>
        <p>
          ЛКМ — кисть, колесо — масштаб. Правки относятся к текущей сетке, не входят в JSON. Скачайте
          результат до изменения настроек.
        </p>
        <div className="switch">
          <button
            disabled={!surface.history.length}
            onClick={() => {
              surface.xyz.set(surface.history.pop()!)
              surface.update()
              changed()
            }}
          >
            Назад
          </button>
          <button
            onClick={() => {
              surface.xyz.set(surface.original)
              surface.history = []
              surface.update()
              changed()
            }}
          >
            Сбросить
          </button>
          <button onClick={close}>Отмена</button>
          <button
            className="on"
            disabled={!surface.history.length}
            onClick={() => save(new Blob([surface.xyz.slice().buffer]))}
          >
            Проверить и применить
          </button>
        </div>
      </section>
    </div>
  )
}
