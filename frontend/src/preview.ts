import * as T from 'three'

export function previewMesh(buffer: ArrayBuffer) {
  const n = new DataView(buffer).getUint32(0, true)
  const mesh = new T.BufferGeometry()
  mesh.setAttribute('position', new T.BufferAttribute(new Float32Array(buffer, 4, n * 3), 3))
  mesh.setIndex(new T.BufferAttribute(new Uint32Array(buffer, 4 + n * 12), 1))
  return mesh
}
