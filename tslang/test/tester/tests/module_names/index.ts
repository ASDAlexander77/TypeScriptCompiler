// re-exports only: it declares nothing of its own
export * from './one/extra'
export { name as nameOfOne, Kind as KindOfOne } from './one/index'
export { default as defaultOfTwo } from './two/index'
export * as two from './two/index'
