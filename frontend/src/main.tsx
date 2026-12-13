import { useEffect, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { CheckCircle2, Cpu, Download, ImagePlus, Layers3, Link2, Link2Off, X } from 'lucide-react'
import { Viewer, type Model } from './Viewer'
import { MoveText, type Anchor } from './MoveText'
import { LetterBox, type Box } from './LetterBox'
import { MaskEditor, drawStroke, type Stroke } from './MaskEditor'
import './style.css'

const defaults = {
  x: 100,
  y: 100,
  height: 6,
  base: 3,
  step: 0.25,
  threshold: 0.5,
  smooth: 1,
  remove: true,
  mode: 'relief',
  resolution: 192,
  engine: 'triposr',
  letterBox: null as Box | null,
  letterAnchor: null as Anchor | null,
  letterThreshold: 0.65,
  lightText: true,
  letterHeight: 0.8,
  letterX: 0,
  letterZ: 0,
  engrave: false,
  steps: 20,
  seed: 42,
  objectSize: 100,
  faceLimit: 80000,
  cut: 0,
  up: 'auto',
  rotateX: 0,
  rotateY: 0,
  rotateZ: 0,
  polish: 0,
  edgeAngle: 55,
  stand: 'none',
  standHeight: 4,
  standMargin: 3,
  shape: 'rectangle',
  origin: 'center',
  signal: 'depth',
  radius: 0.25,
  gamma: 1,
  contrast: 1,
  invert: false,
  detail: 0.35,
  diameter: 3,
  limitX: null as number | null,
  limitY: null as number | null,
  limitZ: null as number | null,
  maxDepth: null as number | null,
  strokes: [] as Stroke[],
}
type Settings = typeof defaults
type Source = { id: string; shape: number[]; device: string }
type Progress = { percent: number; message: string }
const url = (id: string, name: string) => `/api/files/${id}/${name}.png`
const fmt = (v: number) => v.toLocaleString('ru', { maximumFractionDigits: 2 })

async function api(path: string, options?: RequestInit) {
  const response = await fetch('/api/' + path, options)
  const data = await response.json()
  if (!response.ok)
    throw Error(typeof data.detail === 'string' ? data.detail : 'Проверьте диапазоны размеров и шага.')
  return data
}

function Mask({ src, s }: { src: string; s: Settings }) {
  const canvas = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const image = new Image()
    image.onload = () => {
      const c = canvas.current
      if (!c) return
      c.width = image.width
      c.height = image.height
      const ctx = c.getContext('2d')!
      ctx.drawImage(image, 0, 0)
      const frame = ctx.getImageData(0, 0, c.width, c.height)
      const pixels = frame.data
      for (let i = 0; i < pixels.length; i += 4)
        pixels[i] = pixels[i + 1] = pixels[i + 2] = !s.remove || pixels[i] >= 255 * s.threshold ? 255 : 0
      ctx.putImageData(frame, 0, 0)
      if (s.remove) for (const stroke of s.strokes) drawStroke(ctx, stroke)
    }
    image.src = src
    return () => {
      image.onload = null
    }
  }, [src, s.threshold, s.remove, s.strokes])
  return <canvas ref={canvas} />
}

function App() {
  const [source, setSource] = useState<Source | null>(null)
  const [model, setModel] = useState<Model | null>(null)
  const [s, set] = useState(defaults)
  const [linked, link] = useState(true)
  const [progress, show] = useState<Progress | null>(null)
  const [problem, error] = useState('')
  const [dirty, mark] = useState(false)
  const [drag, hover] = useState(false)
  const [expanded, expand] = useState('')
  const [report, showReport] = useState(false)
  const [editing, edit] = useState(false)
  const [moving, setMoving] = useState(false)
  const [lettering, pick] = useState(false)
  const preset = useRef<HTMLInputElement>(null)
  const rounded = s.mode === 'rounded'
  const object3d = s.mode === 'object'
  const [mini, ready] = useState(false)
  useEffect(() => {
    api('engines')
      .then((data) => ready(data.mini))
      .catch(() => ready(false))
  }, [])
  const example = object3d ? '/api/example?object3d=true' : '/api/example'
  const dimensions = useRef({ relief: { height: 6, base: 3 }, rounded: { height: 16, base: 12 } })
  function switchMode(mode: 'relief' | 'rounded' | 'object') {
    if (mode === s.mode) return
    if (!object3d)
      dimensions.current[rounded ? 'rounded' : 'relief'] = { height: s.height, base: s.base }
    set({
      ...s,
      ...(mode === 'object' ? {} : dimensions.current[mode]),
      mode,
      remove: mode !== 'relief' || s.remove,
    })
    mark(!!source)
  }
  const file = useRef<HTMLInputElement>(null)
  const task = useRef<{ cancelled: boolean; id?: string } | null>(null)
  const busy = !!progress

  async function job(path: string, body: Blob | string, done: (data: any) => void) {
    if (task.current) return
    const active: { cancelled: boolean; id?: string } = { cancelled: false }
    task.current = active
    error('')
    show({ message: 'Подготовка', percent: 1 })
    try {
      const { id } = await api(path, {
        method: 'POST',
        body,
        headers: {
          'Content-Type': typeof body === 'string' ? 'application/json' : 'application/octet-stream',
        },
      })
      active.id = id
      for (;;) {
        if (active.cancelled) {
          await api(`jobs/${id}`, { method: 'DELETE' })
          break
        }
        const state = await api(`jobs/${id}`)
        if (active.cancelled) continue
        if (state.state === 'done') {
          done({ ...state, id })
          break
        }
        if (state.state !== 'running') throw Error(state.message)
        show(state)
        await new Promise((resolve) => setTimeout(resolve, 250))
      }
    } catch (e) {
      error(e instanceof Error ? e.message : 'Ошибка соединения с сервером')
    } finally {
      task.current = null
      show(null)
    }
  }
  function upload(blob?: Blob) {
    if (!blob || task.current) return
    if (blob.size > 20 * 1024 ** 2) {
      error('Размер файла превышает 20 МБ.')
      return
    }
    setModel(null)
    setSource(null)
    mark(false)
    void job('analyze', blob, (data: Source) => {
      setSource(data)
      const ratio = data.shape[0] / data.shape[1]
      set({
        ...s,
        strokes: [],
        letterBox: null,
        letterAnchor: null,
        letterX: 0,
        letterZ: 0,
        x: Math.max(1, Math.min(100, 100 * ratio)),
        y: Math.max(1, Math.min(100, 100 / ratio)),
      })
      link(true)
      mark(true)
    })
  }
  useEffect(() => {
    if (!source || !dirty || busy) return
    const timer = setTimeout(() => {
      mark(false)
      setModel(null)
      void job(
        `${s.mode === 'object' ? 'reconstruct' : 'relief'}/${source.id}`,
        JSON.stringify(s),
        setModel,
      )
    }, 450)
    return () => clearTimeout(timer)
  }, [source, s, dirty, busy])

  function change(patch: Partial<Settings>) {
    const next = { ...s, ...patch }
    if (
      ['engine', 'up', 'rotateX', 'rotateY', 'rotateZ', 'cut', 'letterBox'].some((key) => key in patch)
    )
      next.letterAnchor = null
    if (linked && source) {
      const ratio = source.shape[0] / source.shape[1]
      if (patch.x !== undefined) next.y = next.x / ratio
      if (patch.y !== undefined) next.x = next.y * ratio
    }
    set(next)
    mark(true)
  }
  function savePreset() {
    const { strokes, ...settings } = s
    const a = document.createElement('a')
    a.href = URL.createObjectURL(
      new Blob([JSON.stringify({ version: 1, settings, linked }, null, 2)], {
        type: 'application/json',
      }),
    )
    a.download = 'ReliefForge.json'
    a.click()
    setTimeout(() => URL.revokeObjectURL(a.href), 1000)
  }
  async function loadPreset(f?: File) {
    if (!f) return
    try {
      if (f.size > 65536) throw Error()
      const data = JSON.parse(await f.text())
      if (data.version !== 1 || !data.settings || typeof data.linked !== 'boolean') throw Error()
      const settings = await api('preset', {
        method: 'POST',
        body: JSON.stringify(data.settings),
        headers: { 'Content-Type': 'application/json' },
      })
      set({ ...settings, strokes: s.strokes })
      link(data.linked)
      mark(true)
    } catch {
      error('Пресет не принят. Проверьте версию, формат JSON и диапазоны параметров.')
    }
  }
  function slider(
    key: 'smooth' | 'radius' | 'detail' | 'gamma' | 'contrast',
    title: string,
    min: number,
    max: number,
    step = 0.05,
  ) {
    return (
      <label>
        {title}
        <b>{fmt(s[key])}</b>
        <input
          type="range"
          min={min}
          max={max}
          step={step}
          value={s[key]}
          onChange={(e) => change({ [key]: +e.target.value })}
        />
      </label>
    )
  }
  function machine(k: 'limitX' | 'limitY' | 'limitZ' | 'maxDepth' | 'diameter', title: string) {
    return (
      <label>
        {title}
        <input
          type="number"
          min=".01"
          step="any"
          placeholder="—"
          value={s[k] ?? ''}
          onChange={(e) => change({ [k]: e.target.value ? +e.target.value : null })}
        />
      </label>
    )
  }
  function field(k: 'x' | 'y' | 'base' | 'height' | 'step', name: string, min: number, max: number) {
    return (
      <label>
        {name}
        <input
          type="number"
          min={min}
          max={max}
          step="any"
          value={s[k] ? +s[k].toFixed(3) : ''}
          onChange={(e) => change({ [k]: Number(e.target.value) })}
        />
      </label>
    )
  }
  return (
    <main>
      <header>
        <Layers3 />
        <b>ReliefForge</b>
        <span>Фото в STL</span>
        <small>
          <Cpu />
          {source?.device || 'Локальная обработка'}
        </small>
      </header>
      <aside className="photos">
        <h2>Изображение</h2>
        <input
          hidden
          type="file"
          accept=".jpg,.jpeg,.png,.webp,.heic,.heif"
          ref={file}
          onChange={(e) => {
            upload(e.target.files?.[0])
            e.target.value = ''
          }}
        />
        <button
          className={'drop ' + (drag ? 'on' : '')}
          disabled={busy}
          onClick={() => file.current?.click()}
          onDragOver={(e) => {
            e.preventDefault()
            hover(true)
          }}
          onDragLeave={() => hover(false)}
          onDrop={(e) => {
            e.preventDefault()
            hover(false)
            upload(e.dataTransfer.files[0])
          }}
        >
          <ImagePlus />
          {source ? 'Заменить фото' : 'Загрузить фото'}
          <span>JPG, PNG, WEBP, HEIC · 20 МБ</span>
        </button>
        {!source && (
          <button
            className="sample"
            disabled={busy}
            onClick={async () => {
              try {
                upload(await (await fetch(example)).blob())
              } catch {
                error('Не удалось загрузить пример.')
              }
            }}
          >
            <img src={example} />
            {object3d ? 'Пример: чайник' : 'Открыть пример'}
          </button>
        )}
        <div className="strip">
          {Object.entries({
            photo: 'Исходник',
            mask: 'Маска',
            ...(!object3d ? { depth: 'Глубина' } : {}),
          }).map(([key, label]) => (
            <button className="tile" key={key} disabled={!source} onClick={() => expand(key)}>
              {source &&
                (key === 'mask' ? (
                  <Mask src={url(source.id, key)} s={s} />
                ) : (
                  <img src={url(source.id, key)} />
                ))}
              <span>{label}</span>
            </button>
          ))}
        </div>
        {source && (
          <button className="brush" onClick={() => edit(true)}>
            Исправить маску
          </button>
        )}
      </aside>
      <article>
        <Viewer
          lettering={object3d && !!s.letterBox}
          model={model}
          busy={busy || dirty}
          error={error}
          save={(blob) => {
            if (source && model) void job(`sculpt/${source.id}/${model.id}`, blob, setModel)
          }}
        />
        {progress && (
          <div className="notice">
            <button
              title="Отменить"
              onClick={() => {
                if (task.current) task.current.cancelled = true
              }}
            >
              <X />
            </button>
            {progress.message} · {progress.percent}%<progress value={progress.percent} max="100" />
          </div>
        )}
        {problem && (
          <div className="notice warning">
            <button title="Закрыть" onClick={() => error('')}>
              <X />
            </button>
            {problem}
          </div>
        )}
      </article>
      <aside className="settings">
        <div className="switch modes">
          <button
            className={s.mode === 'relief' ? 'on' : ''}
            disabled={busy && !source}
            onClick={() => switchMode('relief')}
          >
            Рельеф
          </button>
          <button
            className={rounded ? 'on' : ''}
            disabled={busy && !source}
            onClick={() => switchMode('rounded')}
          >
            Двусторонняя форма
          </button>
          <button
            className={object3d ? 'on' : ''}
            disabled={busy && !source}
            onClick={() => switchMode('object')}
          >
            Объёмный объект · 3D
          </button>
        </div>
        {object3d && (
          <p className="hint">
            Экспериментальный режим. Возьмите фото одного предмета целиком. Скрытые стороны нейросеть
            достраивает предположительно.
          </p>
        )}
        {rounded && (
          <p className="hint">
            Спинка округляется по силуэту, а не восстанавливается по фото. Выберите вид «Снизу».
          </p>
        )}
        <fieldset disabled={!source}>
          {object3d ? (
            <section className="object-controls">
              <h2>Объёмная форма</h2>
              <button className={s.letterBox ? 'on' : ''} onClick={() => pick(true)}>
                {s.letterBox ? 'Изменить область текста' : 'Сохранить текст с фото'}
              </button>
              {s.letterBox && (
                <>
                  <button
                    className="on"
                    disabled={busy || dirty || !model?.layout}
                    onClick={() => setMoving(true)}
                  >
                    Двигать надпись
                  </button>
                  <p className="hint">
                    «По поверхности 3D» позволяет выбрать бок, верх или обратную сторону. Смена осей и
                    подрезки сбросит точку.
                  </p>
                  <div className="switch">
                    <button
                      className={s.lightText ? 'on' : ''}
                      onClick={() => change({ lightText: true, letterThreshold: 0.65 })}
                    >
                      Светлые
                    </button>
                    <button
                      className={!s.lightText ? 'on' : ''}
                      onClick={() => change({ lightText: false, letterThreshold: 0.35 })}
                    >
                      Тёмные
                    </button>
                  </div>
                  <label>
                    Порог букв · {Math.round(s.letterThreshold * 100)}%
                    <input
                      type="range"
                      min=".01"
                      max=".99"
                      step=".01"
                      value={s.letterThreshold}
                      onChange={(e) => change({ letterThreshold: +e.target.value })}
                    />
                  </label>
                  <div className="switch">
                    <button
                      className={!s.engrave ? 'on' : ''}
                      onClick={() => change({ engrave: false })}
                    >
                      Выпуклые
                    </button>
                    <button className={s.engrave ? 'on' : ''} onClick={() => change({ engrave: true })}>
                      Гравировка
                    </button>
                  </div>
                  <label>
                    Высота / глубина, мм
                    <input
                      type="number"
                      min=".05"
                      max="10"
                      step=".05"
                      value={s.letterHeight || ''}
                      onChange={(e) => change({ letterHeight: +e.target.value })}
                    />
                  </label>
                  {!s.letterAnchor && (
                    <div className="pair">
                      {(['letterX', 'letterZ'] as const).map((k) => (
                        <label key={k}>
                          Сдвиг {k.slice(-1)}, %
                          <input
                            type="number"
                            min="-50"
                            max="50"
                            step=".01"
                            value={s[k]}
                            onChange={(e) => change({ [k]: +e.target.value })}
                          />
                        </label>
                      ))}
                    </div>
                  )}
                  <button onClick={() => change({ letterBox: null })}>Убрать перенос текста</button>
                </>
              )}
              <label>
                Нейросеть
                <select value={s.engine} onChange={(e) => change({ engine: e.target.value })}>
                  <option value="triposr">TripoSR</option>
                  <option disabled={!mini} value="mini">
                    Hunyuan3D-2 Mini{mini ? '' : ' · не установлен'}
                  </option>
                </select>
              </label>
              {s.engine === 'mini' && (
                <>
                  <p>Лицензия Tencent: вне ЕС, Великобритании и Южной Кореи. Только одно фото.</p>
                  <label>
                    Шаги генерации <b>{s.steps}</b>
                    <input
                      type="range"
                      min="8"
                      max="50"
                      value={s.steps}
                      onChange={(e) => change({ steps: +e.target.value })}
                    />
                  </label>
                  <label>
                    Seed
                    <input
                      type="number"
                      min="0"
                      max="2147483647"
                      value={s.seed}
                      onChange={(e) => change({ seed: +e.target.value })}
                    />
                  </label>
                </>
              )}
              {model?.edited && (
                <p className="warning">
                  Сетка изменена кистью. Скачайте её перед пересчётом: изменение параметров вернёт
                  исходную генерацию.
                </p>
              )}
              <label>
                Наибольший размер, мм
                <input
                  type="number"
                  min="5"
                  max="2000"
                  value={s.objectSize || ''}
                  onChange={(e) => change({ objectSize: +e.target.value })}
                />
              </label>
              <details>
                <summary>Сглаживание · {s.polish ? `${s.polish} проходов` : 'выкл.'}</summary>
                <section>
                  <label>
                    Проходы <b>{s.polish}</b>
                    <input
                      type="range"
                      min="0"
                      max="20"
                      step="1"
                      value={s.polish}
                      onChange={(e) => change({ polish: +e.target.value })}
                    />
                  </label>
                  <label>
                    Защита кромок от <b>{s.edgeAngle}°</b>
                    <input
                      type="range"
                      min="10"
                      max="180"
                      step="5"
                      disabled={!s.polish}
                      value={s.edgeAngle}
                      onChange={(e) => change({ edgeAngle: +e.target.value })}
                    />
                  </label>
                  <p className="hint">
                    Начните с 4–6 проходов. Чем ниже угол, тем больше кромок сохраняется. Ноль проходов
                    возвращает исходную сетку.
                  </p>
                </section>
              </details>
              <label>
                Разрешение поля
                <select value={s.resolution} onChange={(e) => change({ resolution: +e.target.value })}>
                  <option value="96">96³ · эскиз</option>
                  <option value="128">128³ · быстро</option>
                  <option value="192">192³ · стандарт</option>
                  <option value="256">256³ · детально</option>
                </select>
              </label>
              <label>
                Лимит треугольников
                <input
                  type="number"
                  min="2000"
                  max="400000"
                  step="1000"
                  value={s.faceLimit || ''}
                  onChange={(e) => change({ faceLimit: +e.target.value })}
                />
              </label>
              <label>
                Ось вверх
                <select value={s.up} onChange={(e) => change({ up: e.target.value })}>
                  <option value="auto">Авто · по нейросети</option>
                  {['Z', '-Z', 'Y', '-Y', 'X', '-X'].map((v) => (
                    <option key={v}>{v}</option>
                  ))}
                </select>
              </label>
              <details>
                <summary>Поворот для STL</summary>
                <section>
                  <div className="pair">
                    {(['rotateX', 'rotateY', 'rotateZ'] as const).map((key) => (
                      <label key={key}>
                        {key.slice(-1)}, °
                        <input
                          type="number"
                          min="-180"
                          max="180"
                          step="any"
                          defaultValue={s[key]}
                          key={s[key]}
                          onKeyDown={(e) => {
                            if (e.key === 'Enter') e.currentTarget.blur()
                          }}
                          onBlur={(e) => {
                            const angle = Math.max(-180, Math.min(180, +e.currentTarget.value))
                            e.currentTarget.value = String(angle)
                            if (s[key] !== angle) change({ [key]: angle })
                          }}
                        />
                      </label>
                    ))}
                  </div>
                  <button onClick={() => change({ rotateX: 0, rotateY: 0, rotateZ: 0, up: 'auto' })}>
                    Сбросить ориентацию
                  </button>
                  <p className="hint">
                    Введите угол и нажмите Enter. Порядок: ось вверх, X → Y → Z, затем подрезка. Мышь
                    вращает только камеру.
                  </p>
                </section>
              </details>
              <label>
                Подрезать низ <b>{s.cut}%</b>
                <input
                  type="range"
                  min="0"
                  max="45"
                  step="1"
                  value={s.cut}
                  onChange={(e) => change({ cut: +e.target.value })}
                />
              </label>
              <label>
                Подставка
                <select value={s.stand} onChange={(e) => change({ stand: e.target.value })}>
                  <option value="none">Без подставки</option>
                  <option value="round">Круглая</option>
                  <option value="rect">Прямоугольная</option>
                </select>
              </label>
              {s.stand !== 'none' && (
                <>
                  <div className="pair">
                    <label>
                      Толщина, мм
                      <input
                        type="number"
                        min=".5"
                        max="100"
                        step=".5"
                        value={s.standHeight || ''}
                        onChange={(e) => change({ standHeight: +e.target.value })}
                      />
                    </label>
                    <label>
                      Отступ, мм
                      <input
                        type="number"
                        min="0"
                        max="100"
                        step=".5"
                        value={s.standMargin}
                        onChange={(e) => change({ standMargin: +e.target.value })}
                      />
                    </label>
                  </div>
                  <p className="hint">
                    Подставка добавляется к размеру предмета. Внизу указаны общие габариты.
                  </p>
                </>
              )}
              <label className="check">
                <input
                  type="checkbox"
                  checked={s.remove}
                  onChange={(e) => change({ remove: e.target.checked })}
                />
                Удалить фон
              </label>
              <label>
                Порог маски <b>{fmt(s.threshold * 100)}%</b>
                <input
                  type="range"
                  min=".01"
                  max=".99"
                  step=".01"
                  disabled={!s.remove}
                  value={s.threshold}
                  onChange={(e) => change({ threshold: +e.target.value })}
                />
              </label>
              {model?.mode === 'object' && model.narrow && !dirty && (
                <p className="hint">
                  Сверху скрыто ≈ {fmt(model.hidden)}% поверхности без плоского дна. Нажмите ⚠ над
                  моделью для подсветки.
                </p>
              )}
            </section>
          ) : (
            <>
              <h2>
                Размеры <span>мм</span>
              </h2>
              <div className="pair">
                {field('x', 'Ширина X', 1, 2000)}
                <button
                  title="Сохранять пропорции фото"
                  className={linked ? 'on' : ''}
                  onClick={() => {
                    if (!linked && source) change({ y: (s.x * source.shape[1]) / source.shape[0] })
                    link(!linked)
                  }}
                >
                  {linked ? <Link2 /> : <Link2Off />}
                </button>
                {field('y', 'Длина Y', 1, 2000)}
              </div>
              <div className="pair">
                {field('height', rounded ? 'Лицевая часть' : 'Рельеф', 0.1, 500)}
                {field('base', rounded ? 'Спинка' : 'Основание', 0.1, 500)}
              </div>
              <p>
                Итоговая высота <b>{fmt(s.height + s.base)} мм</b>
              </p>
              {!rounded && (
                <label>
                  Основание
                  <select
                    value={s.shape}
                    onChange={(e) =>
                      change({ shape: e.target.value, remove: e.target.value === 'contour' || s.remove })
                    }
                  >
                    <option value="rectangle">Прямоугольник</option>
                    <option value="oval">Овал</option>
                    <option value="contour">По контуру</option>
                  </select>
                </label>
              )}
              {field('step', 'Шаг сетки, мм', 0.05, 5)}
              <details open>
                <summary>Поверхность</summary>
                <section>
                  <label>
                    Источник высоты
                    <select value={s.signal} onChange={(e) => change({ signal: e.target.value })}>
                      <option value="depth">Глубина</option>
                      <option value="light">Яркость</option>
                      <option value="combined">Глубина + детали</option>
                    </select>
                  </label>
                  {s.signal === 'combined' && slider('detail', 'Детализация', 0, 2)}
                  {slider('smooth', 'Сглаживание', 0, 1)}
                  {slider('radius', 'Радиус, мм', 0, 10)}
                  {slider('gamma', 'Гамма', 0.1, 4)}
                  {slider('contrast', 'Контраст', 0.1, 4)}
                  <label className="check">
                    <input
                      type="checkbox"
                      checked={s.invert}
                      onChange={(e) => change({ invert: e.target.checked })}
                    />
                    Инверсия высоты
                  </label>
                  <label className="check">
                    <input
                      type="checkbox"
                      checked={s.remove}
                      onChange={(e) => change({ remove: e.target.checked })}
                    />
                    Удалить фон
                  </label>
                  <label>
                    Порог маски <b>{fmt(s.threshold * 100)}%</b>
                    <input
                      disabled={!s.remove}
                      type="range"
                      min=".01"
                      max=".99"
                      step=".01"
                      value={s.threshold}
                      onChange={(e) => change({ threshold: +e.target.value })}
                    />
                  </label>
                </section>
              </details>
            </>
          )}
          <details>
            <summary>Станок и экспорт</summary>
            <section>
              <p>Рабочая зона, мм</p>
              <div className="pair">
                {machine('limitX', 'X')}
                {machine('limitY', 'Y')}
                {machine('limitZ', 'Z')}
              </div>
              <div className="pair">
                {machine('diameter', 'Ø фрезы')}
                {machine('maxDepth', 'Глубина')}
              </div>
              <label>
                Начало XY
                <select value={s.origin} onChange={(e) => change({ origin: e.target.value })}>
                  <option value="center">Центр</option>
                  <option value="corner">Левый нижний угол</option>
                </select>
              </label>
            </section>
          </details>
          <div className="switch">
            <button onClick={savePreset}>Сохранить JSON</button>
            <button onClick={() => preset.current?.click()}>Загрузить JSON</button>
          </div>
          <input
            ref={preset}
            hidden
            type="file"
            accept=".json"
            onChange={(e) => {
              void loadPreset(e.target.files?.[0])
              e.target.value = ''
            }}
          />
        </fieldset>
        {source && !model && !busy && !dirty && (
          <button onClick={() => mark(true)}>Повторить построение</button>
        )}
        <button className="export" disabled={!model || busy || dirty} onClick={() => showReport(true)}>
          <Download />
          Проверка и экспорт
        </button>
      </aside>
      <footer>
        {model && !dirty ? (
          <>
            <strong>
              <CheckCircle2 />
              Замкнутая
            </strong>
            <span>{model.size.map(fmt).join(' × ')} мм</span>
            <span>{fmt(model.faces)} треугольников</span>
            <span>{fmt(model.volume / 1000)} см³</span>
          </>
        ) : (
          <span>
            {object3d ? s.engine : rounded ? 'Двусторонняя форма' : 'Рельеф'} ·{' '}
            {s.origin === 'center' ? 'Центр' : 'Угол'} XY · Z от 0 мм
          </span>
        )}
      </footer>
      {moving && model?.layout && (
        <MoveText
          id={model.id}
          layout={model.layout}
          initial={{ letterX: s.letterX, letterZ: s.letterZ, letterAnchor: s.letterAnchor }}
          close={() => setMoving(false)}
          apply={(offset) => {
            setMoving(false)
            if (
              offset.letterX !== s.letterX ||
              offset.letterZ !== s.letterZ ||
              offset.letterAnchor !== s.letterAnchor
            )
              change(offset)
          }}
        />
      )}
      {lettering && source && (
        <LetterBox
          initial={s.letterBox}
          src={url(source.id, 'photo')}
          close={() => pick(false)}
          apply={(letterBox) => {
            pick(false)
            change({ letterBox })
          }}
        />
      )}
      {editing && source && (
        <MaskEditor
          photo={url(source.id, 'photo')}
          mask={url(source.id, 'mask')}
          threshold={s.threshold}
          strokes={s.strokes}
          close={() => edit(false)}
          apply={(strokes) => {
            change({ strokes, remove: true })
            edit(false)
          }}
        />
      )}
      {report && model && (
        <div className="overlay" onClick={() => showReport(false)}>
          <section className="report" onClick={(e) => e.stopPropagation()}>
            <button className="close" onClick={() => showReport(false)}>
              <X />
            </button>
            <h2>Проверка перед экспортом</h2>
            <strong>
              <CheckCircle2 />
              Замкнутая · Нормали согласованы
            </strong>
            <p>Вырожденных граней нет · {fmt(model.faces)} граней</p>
            {model.mode === 'object' && <p>Самопересечения не обнаружены · проверен STL</p>}
            <b>
              {model.mode === 'object' && s.stand !== 'none' ? 'С подставкой: ' : ''}
              {model.size.map(fmt).join(' × ')} мм · XY: {model.origin === 'center' ? 'центр' : 'угол'}
            </b>
            {model.warnings.map((w) => (
              <p className="warning" key={w}>
                {w}
              </p>
            ))}
            <p>Предварительная оценка, не симуляция CAM. Проверьте траекторию и крепления отдельно.</p>
            <a download className="export" href={`/api/files/${model.id}/model.stl`}>
              <Download />
              Скачать STL · Binary
            </a>
            <div className="switch">
              {Object.entries({
                'ascii.stl': 'ASCII STL',
                'model.obj': 'OBJ',
                ...(model.mode === 'relief' ? { 'height.png': 'PNG 16 бит' } : {}),
              }).map(([key, label]) => (
                <a key={key} href={`/api/files/${model.id}/${key}`} download>
                  {label}
                </a>
              ))}
            </div>
          </section>
        </div>
      )}
      {expanded && source && (
        <div className="lightbox" onClick={() => expand('')}>
          <button>
            <X />
          </button>
          {expanded === 'mask' ? (
            <Mask src={url(source.id, expanded)} s={s} />
          ) : (
            <img src={url(source.id, expanded)} />
          )}
        </div>
      )}
    </main>
  )
}

createRoot(document.getElementById('root')!).render(<App />)
