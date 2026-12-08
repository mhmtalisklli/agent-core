import { useId } from 'react'
import { num } from './format'
import { Empty } from './components'

export type Point = { label: string; value: number; extra?: number }

export function BarChart({ points, name, unit = '', stacked = false }: { points: Point[]; name: string; unit?: string; stacked?: boolean }) {
  const id = useId()
  if (!points.length) return <Empty text="Bu dönem için grafik verisi bulunamadı." />
  const width = 640, height = 200, left = 36, bottom = 173
  const max = Math.max(1, ...points.map(point => point.value + (stacked ? point.extra ?? 0 : 0)))
  const tick = max > 3 ? Math.ceil(max / 3) : 1
  const end = tick * 3
  const step = (width - left - 5) / points.length
  const band = Math.min(44, Math.max(4, step * 0.63))
  const showEvery = Math.max(1, Math.ceil(points.length / 8))
  const y = (value: number) => bottom - value / end * (bottom - 10)
  return <svg className="chart" viewBox={`0 0 ${width} ${height}`} role="img" aria-labelledby={id}>
    <title id={id}>{name}</title>
    {[0, 1, 2, 3].map(i => <g key={i}><line x1={left} x2={width - 5} y1={y(i * tick)} y2={y(i * tick)} />
      <text x={left - 8} y={y(i * tick) + 4} textAnchor="end">{num(i * tick)}</text></g>)}
    {points.map((point, i) => {
      const x = left + step * i + (step - band) / 2
      const total = point.value + (point.extra ?? 0)
      return <g key={`${i}-${point.label}`}><title>{`${point.label} · ${num(point.value)}${unit}${stacked ? ` · ${num(point.extra ?? 0)} hata` : ''}`}</title>
        <rect x={x} y={y(point.value)} width={band} height={Math.max(0, bottom - y(point.value))} rx={3} className="bar-primary" />
        {stacked && point.extra ? <rect x={x} y={y(total)} width={band} height={y(point.value) - y(total)} rx={3} className="bar-secondary" /> : null}
        {i % showEvery === 0 && <text x={x + band / 2} y={193} textAnchor="middle">{point.label}</text>}
      </g>
    })}
  </svg>
}

export function LineChart({ points, name, bounds }: { points: Point[]; name: string; bounds?: [number, number] }) {
  const id = useId()
  if (!points.length) return <Empty text="Bu seçim için ölçülmüş seri yok." />
  const width = 640, left = 44, right = 620, top = 12, bottom = 146
  const flat = points.flatMap(point => point.extra === undefined ? [point.value] : [point.value, point.extra])
  const low = bounds?.[0] ?? Math.min(0, ...flat)
  const high = bounds?.[1] ?? Math.max(0, ...flat)
  const range = Math.max(0.0001, high - low)
  const x = (i: number) => points.length === 1 ? (left + right) / 2 : left + i * (right - left) / (points.length - 1)
  const y = (value: number) => bottom - (value - low) / range * (bottom - top)
  return <svg className="chart line-chart" viewBox={`0 0 ${width} 176`} role="img" aria-labelledby={id}><title id={id}>{name}</title>
    {[0, 0.5, 1].map(step => <g key={step}><line x1={left} x2={right} y1={y(low + range * step)} y2={y(low + range * step)} />
      <text x={left - 7} y={y(low + range * step) + 4} textAnchor="end">{num(low + range * step, 3)}</text></g>)}
    <polyline points={points.map((point, i) => `${x(i)},${y(point.value)}`).join(' ')} className="line-primary" />
    {points.length > 1 && points.every(point => point.extra !== undefined) && <polyline points={points.map((point, i) => `${x(i)},${y(point.extra!)}`).join(' ')} className="line-secondary" />}
    {points.map((point, i) => <g key={`${point.label}-${i}`}><circle cx={x(i)} cy={y(point.value)} r={4} className="bar-primary" /><title>{point.label} · {num(point.value, 5)}</title>
      {i % Math.max(1, Math.ceil(points.length / 7)) === 0 && <text x={x(i)} y={169} textAnchor="middle">{point.label}</text>}
    </g>)}
  </svg>
}
