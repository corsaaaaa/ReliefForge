import { useEffect, useRef, useState } from 'react'
import { Canvas, type ThreeEvent } from '@react-three/fiber'
import { OrthographicCamera, OrbitControls, useTexture } from '@react-three/drei'
import * as T from 'three'
import { previewMesh } from './preview'

export type Layout = { size: number[]; left: number; top: number; width: number; height: number }
type Vec = [number, number, number]
export type Anchor = { point: Vec; normal: Vec; scale: number }
type Offset = { letterX: number; letterZ: number; letterAnchor: Anchor | null }

function Surface({
  mesh,
  layout,
  id,
  anchor,
  place,
  placing,
}: {
  mesh: T.BufferGeometry
  layout: Layout
  id: string
  anchor: Anchor | null
  place: (a: Anchor) => void
  placing: boolean
}) {
  const texture = useTexture(`/api/files/${id}/letters.png`)
  const size = new T.Vector3(...layout.size)
  const n = new T.Vector3(...(anchor?.normal ?? [0, -1, 0])).normalize()
  const right = new T.Vector3(0, Math.abs(n.z) < 0.98 ? 0 : 1, Math.abs(n.z) < 0.98 ? 1 : 0)
    .cross(n)
    .normalize()
  const up = n.clone().cross(right)
  const center = new T.Vector3(...(anchor?.point ?? [0.5, 0.5, 0.5])).subScalar(0.5).multiply(size)
  const scale = anchor?.scale ?? 1
  const width = size.x * layout.width * scale,
    height = size.z * layout.height * scale
  function pick(e: ThreeEvent<PointerEvent>) {
    if (!e.face || !placing) return
    const point = e.object.worldToLocal(e.point.clone()).divide(size).addScalar(0.5).clampScalar(0, 1)
    place({ point: point.toArray(), normal: e.face.normal.clone().normalize().toArray(), scale })
  }
  return (
    <>
      <group rotation-x={-Math.PI / 2}>
        <mesh
          geometry={mesh}
          onPointerDown={(e) => {
            if (e.button === 0) pick(e)
          }}
          onPointerMove={(e) => {
            if (e.buttons & 1) pick(e)
          }}
        >
          <meshStandardMaterial color="#deb786" flatShading />
        </mesh>
        {anchor && (
          <mesh geometry={mesh} raycast={() => null}>
            <shaderMaterial
              polygonOffset
              polygonOffsetFactor={-2}
              polygonOffsetUnits={-2}
              uniforms={{
                ink: { value: texture },
                origin: { value: center },
                u: { value: right.divideScalar(width) },
                v: { value: up.divideScalar(height) },
                axis: { value: n },
                reach: { value: Math.max(width, height) * 0.35 },
              }}
              vertexShader={`varying vec3 p; void main(){p=position;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}`}
              fragmentShader={`varying vec3 p; uniform sampler2D ink; uniform vec3 origin,u,v,axis; uniform float reach;
 void main(){vec3 q=p-origin; vec2 uv=vec2(dot(q,u),dot(q,v))+.5;
 if(any(lessThan(uv,vec2(0.)))||any(greaterThan(uv,vec2(1.)))||abs(dot(q,axis))>reach||texture2D(ink,uv).a<.5)discard;
 gl_FragColor=vec4(.12,.18,.09,1.);}`}
            />
          </mesh>
        )}
      </group>
      <OrbitControls makeDefault enableRotate={!placing} enablePan={false} />
    </>
  )
}

export function MoveText({
  id,
  layout,
  initial,
  close,
  apply,
}: {
  id: string
  layout: Layout
  initial: Offset
  close: () => void
  apply: (offset: Offset) => void
}) {
  const [w, d, h] = layout.size
  const [mesh, setMesh] = useState<T.BufferGeometry>()
  const [ready, setReady] = useState(false)
  const [failed, fail] = useState(false)
  const [offset, set] = useState(initial)
  const [surface, showSurface] = useState(!!initial.letterAnchor)
  const [placing, setPlacing] = useState(false)
  const [anchor, place] = useState(initial.letterAnchor)
  const extent = Math.max(w, d, h)
  const drag = useRef<{ x: number; y: number; from: Offset } | null>(null)
  const frame = useRef<HTMLDivElement>(null)
  useEffect(() => {
    const controller = new AbortController()
    let geometry: T.BufferGeometry | undefined
    fetch(`/api/files/${id}/blank.bin`, { signal: controller.signal })
      .then((r) => {
        if (!r.ok) throw Error()
        return r.arrayBuffer()
      })
      .then((data) => {
        if (controller.signal.aborted) return
        geometry = previewMesh(data)
        geometry.translate(-w / 2, -d / 2, -h / 2)
        setMesh(geometry)
      })
      .catch(() => {
        if (!controller.signal.aborted) fail(true)
      })
    return () => {
      controller.abort()
      geometry?.dispose()
    }
  }, [id, w, d, h])
  const limit = (v: number) => Math.round(Math.max(-50, Math.min(50, v)) * 100) / 100
  const move = (x: number, z: number) =>
    set({ letterX: limit(x), letterZ: limit(z), letterAnchor: null })
  const left = layout.left + offset.letterX / 100,
    top = layout.top - offset.letterZ / 100
  const outside = left < 0 || top < 0 || left + layout.width > 1 || top + layout.height > 1
  return (
    <div
      className="overlay"
      onKeyDown={(e) => {
        if (e.key === 'Escape') close()
      }}
    >
      <section className="move-text" role="dialog" aria-label="Двигать надпись">
        <div className="switch">
          <button className={!surface ? 'on' : ''} onClick={() => showSurface(false)}>
            Спереди
          </button>
          <button className={surface ? 'on' : ''} onClick={() => showSurface(true)}>
            По поверхности 3D
          </button>
        </div>
        {surface ? (
          <>
            <p>
              Поверните модель, затем выберите «Разместить» и коснитесь нужного места. Надпись можно
              тянуть по поверхности.
            </p>
            <div className="switch">
              <button className={!placing ? 'on' : ''} onClick={() => setPlacing(false)}>
                Вращать
              </button>
              <button className={placing ? 'on' : ''} onClick={() => setPlacing(true)}>
                Разместить
              </button>
            </div>
            <div
              className="move-frame"
              style={{ width: 'min(78vw,850px)', height: '48dvh', touchAction: 'none' }}
            >
              {mesh && (
                <Canvas
                  key="3d"
                  camera={{
                    position: [0, 0, extent * 1.9],
                    near: extent * 0.001,
                    far: extent * 20,
                    fov: 42,
                  }}
                >
                  <hemisphereLight intensity={1.5} />
                  <directionalLight position={[-3, 5, 4]} intensity={2.6} />
                  <Surface {...{ mesh, layout, id, anchor, place, placing }} />
                </Canvas>
              )}
            </div>
            <label>
              Размер надписи · {Math.round((anchor?.scale ?? 1) * 100)}%
              <input
                type="range"
                min=".1"
                max="2"
                step=".01"
                disabled={!anchor}
                value={anchor?.scale ?? 1}
                onChange={(e) => anchor && place({ ...anchor, scale: +e.target.value })}
              />
            </label>
          </>
        ) : (
          <>
            <p>Перетащите рамку по корпусу. Стрелки — шаг 0,1 мм. Избегайте отверстий и краёв.</p>
            <div
              ref={frame}
              className="move-frame"
              style={{ aspectRatio: `${w}/${h}`, width: `min(80vw, 960px, ${(58 * w) / h}dvh)` }}
            >
              {mesh && (
                <Canvas frameloop="demand">
                  <OrthographicCamera
                    manual
                    makeDefault
                    left={-w / 2}
                    right={w / 2}
                    top={h / 2}
                    bottom={-h / 2}
                    near={0.001}
                    far={4 * d}
                    position={[0, 0, 2 * d]}
                  />
                  <hemisphereLight intensity={1.2} />
                  <directionalLight position={[-3, 5, 4]} intensity={2.6} />
                  <mesh geometry={mesh} rotation-x={-Math.PI / 2}>
                    <meshStandardMaterial flatShading color="#deb786" />
                  </mesh>
                </Canvas>
              )}
              <button
                className="moving-label"
                aria-label="Перетащить текст"
                autoFocus
                style={{
                  left: `${left * 100}%`,
                  top: `${top * 100}%`,
                  width: `${layout.width * 100}%`,
                  height: `${layout.height * 100}%`,
                }}
                onPointerDown={(e) => {
                  if (!e.isPrimary || e.button !== 0) return
                  e.currentTarget.setPointerCapture(e.pointerId)
                  drag.current = { x: e.clientX, y: e.clientY, from: offset }
                }}
                onPointerMove={(e) => {
                  if (!drag.current || !e.currentTarget.hasPointerCapture(e.pointerId)) return
                  const { x, y, from } = drag.current
                  const rect = frame.current!.getBoundingClientRect()
                  move(
                    from.letterX + ((e.clientX - x) * 100) / rect.width,
                    from.letterZ - ((e.clientY - y) * 100) / rect.height,
                  )
                }}
                onLostPointerCapture={() => {
                  drag.current = null
                }}
                onKeyDown={(e) => {
                  if (!e.key.startsWith('Arrow')) return
                  e.preventDefault()
                  move(
                    offset.letterX +
                      ((Number(e.key === 'ArrowRight') - Number(e.key === 'ArrowLeft')) * 10) / w,
                    offset.letterZ +
                      ((Number(e.key === 'ArrowUp') - Number(e.key === 'ArrowDown')) * 10) / h,
                  )
                }}
              >
                <img
                  draggable={false}
                  src={`/api/files/${id}/letters.png`}
                  onLoad={() => setReady(true)}
                  onError={() => fail(true)}
                />
              </button>
            </div>
          </>
        )}
        <p>
          {failed
            ? 'Ошибка загрузки. Повторите построение.'
            : surface
              ? anchor
                ? 'Проверьте, что все буквы помещаются на выбранной стороне.'
                : 'Укажите центр надписи.'
              : outside
                ? 'Надпись выходит за габариты корпуса.'
                : `Сдвиг X: ${((offset.letterX * w) / 100).toFixed(2)} мм · Z: ${((offset.letterZ * h) / 100).toFixed(2)} мм`}
        </p>
        <div className="switch">
          <button
            onClick={() => {
              move(0, 0)
              place(null)
              showSurface(false)
            }}
          >
            На место
          </button>
          <button onClick={close}>Отмена</button>
          <button
            className="on"
            disabled={!mesh || failed || (surface ? !anchor : !ready || outside)}
            onClick={() =>
              apply(
                surface
                  ? { letterX: 0, letterZ: 0, letterAnchor: anchor }
                  : { ...offset, letterAnchor: null },
              )
            }
          >
            Применить
          </button>
        </div>
      </section>
    </div>
  )
}
