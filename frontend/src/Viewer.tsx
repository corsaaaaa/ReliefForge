import { useEffect, useMemo, useRef, useState } from 'react'
import { Canvas, useFrame, useThree } from '@react-three/fiber'
import { Edges, GizmoHelper, GizmoViewport, Html, OrbitControls } from '@react-three/drei'
import { Box, Grid2x2, RotateCcw, Triangle, TriangleAlert } from 'lucide-react'
import * as T from 'three'
import type { OrbitControls as Controls } from 'three-stdlib'
import { Sculpt } from './Sculpt'
import { previewMesh } from './preview'
import type { Layout } from './MoveText'

export type Model = {
  id: string
  size: number[]
  volume: number
  faces: number
  closed: boolean
  warnings: string[]
  mode: string
  origin: string
  narrow: boolean
  hidden: number
  edited?: boolean
  layout?: Layout | null
}
const views = {
  Изометрия: [0.55, 1.25, 1],
  Сверху: [0, 1, 0.00001],
  Снизу: [0, -1, 0.00001],
  Сзади: [0, 0, -1],
  Спереди: [0, 0, 1],
  Сбоку: [1, 0, 0],
}
type View = keyof typeof views

function Scene({
  lettering,
  object3d,
  geometry,
  size,
  view,
  reset,
  wire,
  grid,
  color,
  box,
  light,
  highlight,
}: {
  lettering: boolean
  object3d: boolean
  geometry: T.BufferGeometry | null
  size: number[]
  view: View
  reset: number
  wire: number
  box: boolean
  light: number
  highlight: boolean
  grid: boolean
  color: string
}) {
  const controls = useRef<Controls>(null)
  const floor = useRef<T.GridHelper>(null)
  const { camera, size: screen, invalidate } = useThree()
  const [x, y, z] = size
  const scale = Math.max(x, y, z)
  useFrame(() => {
    if (floor.current) floor.current.visible = camera.position.y >= 0
  })
  useEffect(() => {
    const target = new T.Vector3(0, z / 2, 0)
    const direction = object3d && view === 'Изометрия' ? [1, 0.48, 0.38] : views[view]
    camera.position
      .set(...(direction as [number, number, number]))
      .normalize()
      .multiplyScalar(scale * 3)
      .add(target)
    camera.zoom = Math.min(screen.width, screen.height) / (scale * 1.65)
    camera.updateProjectionMatrix()
    controls.current?.target.copy(target)
    controls.current?.update()
    invalidate()
  }, [view, reset, camera, screen.width, screen.height, scale, z, invalidate, object3d])
  const spacing = scale > 500 ? 100 : scale > 200 ? 25 : scale > 50 ? 10 : 5
  return (
    <>
      <hemisphereLight args={['#fff9eb', '#8a959f', 0.68]} />
      {lettering ? (
        <directionalLight
          castShadow
          position={[-scale, scale * 2, scale * 1.25]}
          intensity={light * 0.86}
          shadow-mapSize={[2048, 2048]}
          shadow-camera-left={-scale}
          shadow-camera-right={scale}
          shadow-camera-top={scale}
          shadow-camera-bottom={-scale}
          shadow-camera-near={scale * 0.1}
          shadow-camera-far={scale * 5}
          shadow-normalBias={scale * 0.00035}
          shadow-bias={-0.00003}
        />
      ) : (
        <>
          <directionalLight position={[-6, 2, -3]} intensity={light} />
          <directionalLight position={[-3, -4, -2]} intensity={light * 0.7} />
        </>
      )}
      <directionalLight position={[3, 3, 4]} intensity={0.68} />
      {grid && (
        <gridHelper
          ref={floor}
          args={[spacing * 60, 60, '#596366', '#343b3e']}
          position={[0, -0.01, 0]}
        />
      )}
      {geometry && wire !== 1 && (
        <mesh
          castShadow={lettering}
          receiveShadow={lettering}
          rotation-x={-Math.PI / 2}
          geometry={geometry}
        >
          <meshStandardMaterial
            shadowSide={T.DoubleSide}
            key={highlight && geometry.hasAttribute('color') ? 'highlight' : 'plain'}
            vertexColors={highlight && geometry.hasAttribute('color')}
            color={color}
            roughness={0.74}
            flatShading
            polygonOffset
            polygonOffsetFactor={1}
            polygonOffsetUnits={1}
          />
          {lettering && <Edges threshold={45} color="#432a18" transparent opacity={0.7} />}
        </mesh>
      )}
      {geometry && wire !== 0 && (
        <mesh rotation-x={-Math.PI / 2} geometry={geometry}>
          <meshBasicMaterial
            color={wire === 1 ? color : '#342720'}
            wireframe
            transparent
            opacity={wire === 1 ? 1 : 0.38}
          />
        </mesh>
      )}
      {geometry && box && (
        <>
          <mesh position={[0, z / 2, 0]}>
            <boxGeometry args={[x, z, y]} />
            <meshBasicMaterial visible={false} />
            <Edges color="#bef185" />
          </mesh>
          {(
            [
              ['X', x, 0, 0, y / 2],
              ['Y', y, -x / 2, 0, 0],
              ['Z', z, x / 2, z / 2, y / 2],
            ] as const
          ).map(([key, val, a, b, c]) => (
            <Html key={key} position={[a, b, c]} center style={{ pointerEvents: 'none' }}>
              <span className="dimension">
                {key} {+val.toFixed(2)} мм
              </span>
            </Html>
          ))}
        </>
      )}
      <OrbitControls ref={controls} makeDefault enableDamping dampingFactor={0.16} />
      <GizmoHelper alignment="bottom-right" margin={[58, 58]}>
        <GizmoViewport
          axisColors={['#ec8268', '#7cd19f', '#78aff4']}
          labels={['X', 'Z', '−Y']}
          labelColor="#141718"
        />
      </GizmoHelper>
    </>
  )
}

export function Viewer({
  lettering,
  save,
  model,
  busy,
  error,
}: {
  model: Model | null
  lettering: boolean
  save: (blob: Blob) => void
  busy: boolean
  error: (text: string) => void
}) {
  const [geometry, setGeometry] = useState<T.BufferGeometry | null>(null)
  const [editing, edit] = useState(false)
  const [view, setView] = useState<View>('Изометрия')
  const [reset, setReset] = useState(0)
  const [wire, setWire] = useState(0)
  const [box, setBox] = useState(false)
  const [light, setLight] = useState(4.5)
  const [highlight, setHighlight] = useState(false)
  const [grid, setGrid] = useState(true)
  const [color, setColor] = useState('#deb786')
  const size = useMemo(() => model?.size ?? [100, 100, 0], [model])
  useEffect(() => {
    if (!model) {
      setGeometry(null)
      return
    }
    const controller = new AbortController()
    fetch(`/api/files/${model.id}/preview.bin`, { signal: controller.signal })
      .then((r) => {
        if (!r.ok) throw Error()
        return r.arrayBuffer()
      })
      .then(async (buffer) => {
        if (controller.signal.aborted) return
        const mesh = previewMesh(buffer)
        const n = mesh.attributes.position.count
        if (model.narrow) {
          const response = await fetch(`/api/files/${model.id}/narrow.bin`, {
            signal: controller.signal,
          })
          if (!response.ok) throw Error()
          const flags = new Uint8Array(await response.arrayBuffer())
          if (controller.signal.aborted) return
          const colors = new Float32Array(n * 3).fill(1)
          for (let i = 0; i < n; i++)
            if (flags[i]) {
              colors[3 * i] = 2
              colors[3 * i + 1] = 0.04
              colors[3 * i + 2] = 0.02
            }
          mesh.setAttribute('color', new T.BufferAttribute(colors, 3))
        }
        if (model.origin === 'corner') mesh.translate(-model.size[0] / 2, -model.size[1] / 2, 0)
        setGeometry(mesh)
      })
      .catch(() => {
        if (!controller.signal.aborted) error('Не удалось получить 3D-предпросмотр.')
      })
    return () => controller.abort()
  }, [model, error])
  useEffect(() => () => geometry?.dispose(), [geometry])
  return (
    <section className="viewport">
      <Canvas
        shadows
        orthographic
        camera={{ near: 0.001, far: 30000 }}
        frameloop="demand"
        dpr={[1, 1.5]}
      >
        <Scene
          lettering={lettering}
          object3d={model?.mode === 'object'}
          {...{ geometry, size, view, reset, wire, grid, color, box, light, highlight }}
        />
      </Canvas>
      {editing && geometry && model && (
        <Sculpt
          geometry={geometry}
          size={size}
          close={() => edit(false)}
          save={(blob) => {
            edit(false)
            save(blob)
          }}
        />
      )}
      <div className="toolbar">
        {model?.mode === 'object' && geometry && (
          <button disabled={busy} className="on" onClick={() => edit(true)}>
            Кисти 3D
          </button>
        )}
        {model?.narrow && (
          <button
            className={highlight ? 'on' : ''}
            title={model.mode === 'object' ? 'Подсветить поднутрения' : 'Подсветить узкие впадины'}
            onClick={() => {
              setHighlight(!highlight)
              setWire(0)
            }}
          >
            <TriangleAlert />
          </button>
        )}
        <select aria-label="Вид" value={view} onChange={(e) => setView(e.target.value as View)}>
          {Object.keys(views).map((v) => (
            <option key={v}>{v}</option>
          ))}
        </select>
        <button
          title="Сбросить вид"
          onClick={() => {
            setView('Изометрия')
            setReset((v) => v + 1)
          }}
        >
          <RotateCcw />
        </button>
        <button
          title="Показать сетку · 1 деление в мм указано внизу"
          className={grid ? 'on' : ''}
          onClick={() => setGrid(!grid)}
        >
          <Grid2x2 />
        </button>
        <button
          title="Поверхность → Каркас → Оба"
          className={wire ? 'on' : ''}
          onClick={() => setWire((wire + 1) % 3)}
        >
          <Triangle />
          {wire === 2 && '+'}
        </button>
        <button title="Габаритный бокс" className={box ? 'on' : ''} onClick={() => setBox(!box)}>
          <Box />
        </button>
        <input
          type="color"
          title="Цвет материала"
          value={color}
          onChange={(e) => setColor(e.target.value)}
        />
        <input
          type="range"
          title="Освещение"
          min="0"
          max="10"
          step=".1"
          value={light}
          onChange={(e) => setLight(+e.target.value)}
        />
      </div>
      {!model && !busy && (
        <div className="empty">
          <Box />
          <strong>Здесь появится рельеф</strong>
          <span>Загрузите фото или откройте пример</span>
        </div>
      )}
      <div className="guide">
        {grid &&
          `Сетка ${Math.max(...size) > 500 ? 100 : Math.max(...size) > 200 ? 25 : Math.max(...size) > 50 ? 10 : 5} мм · `}
        ЛКМ вращать · ПКМ сдвигать · Колесо масштаб
      </div>
    </section>
  )
}
