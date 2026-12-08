import { Activity, CalendarDays, ChartNoAxesCombined, CircleGauge, Database, FlaskConical, Layers3,
  ListTodo, Menu, Moon, Network, Settings2, Sun, X, Bot } from 'lucide-react'
import { StrictMode, useEffect, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { ActivityPage, AgentsPage, Overview, SystemPage, TasksPage, UsagePage } from './corePages'
import { CoveragePage, FootballPage } from './footballPages'
import { DiscoveryPage, FactorsPage, ModelsPage, PerformancePage } from './researchPages'
import { dateTime } from './format'
import './style.css'

const navigation = [
  { name: 'Platform', items: [
    { id: 'overview', label: 'Genel Bakış', icon: CircleGauge }, { id: 'agents', label: "Agent’lar", icon: Bot },
    { id: 'tasks', label: 'Görevler', icon: ListTodo },
  ] },
  { name: 'Futbol araştırması', items: [
    { id: 'football', label: 'Futbol', icon: CalendarDays }, { id: 'performance', label: 'Performans', icon: ChartNoAxesCombined },
    { id: 'factors', label: 'Faktörler', icon: Layers3 }, { id: 'discovery', label: 'Faktör Keşifleri', icon: FlaskConical },
    { id: 'models', label: 'Modeller', icon: Network }, { id: 'coverage', label: 'Veri Merkezi', icon: Database },
  ] },
  { name: 'İşletim', items: [
    { id: 'usage', label: 'API ve Kotalar', icon: CircleGauge }, { id: 'activity', label: 'Aktivite ve Loglar', icon: Activity },
    { id: 'system', label: 'Sistem', icon: Settings2 },
  ] },
]
const all = navigation.flatMap(group => group.items)

function readRoute() {
  const [head, query] = location.hash.slice(1).split('?')
  return { page: all.some(item => item.id === head) ? head : 'overview', params: new URLSearchParams(query) }
}

function App() {
  const [route, setRoute] = useState(readRoute)
  const [menu, setMenu] = useState(false)
  const [dark, setDark] = useState(() => {
    const stored = localStorage.getItem('agentcore:theme')
    return stored ? stored === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches
  })
  const [clock, setClock] = useState(Date.now())
  useEffect(() => {
    const update = () => { setRoute(readRoute()); setMenu(false) }
    window.addEventListener('hashchange', update)
    const timer = setInterval(() => setClock(Date.now()), 30_000)
    return () => { clearInterval(timer); window.removeEventListener('hashchange', update) }
  }, [])
  useEffect(() => {
    const close = (event: KeyboardEvent) => { if (event.key === 'Escape') setMenu(false) }
    window.addEventListener('keydown', close)
    return () => window.removeEventListener('keydown', close)
  }, [])
  useEffect(() => {
    document.documentElement.dataset.theme = dark ? 'dark' : 'light'
    localStorage.setItem('agentcore:theme', dark ? 'dark' : 'light')
  }, [dark])
  const page = all.find(item => item.id === route.page)!
  const param = (name: string) => route.params.get(name) ?? undefined
  const close = () => {
    const params = new URLSearchParams(route.params); params.delete('detail'); params.delete('forecast')
    location.hash = route.page + (params.size ? `?${params}` : '')
  }
  const props = { detail: param('detail'), close }
  const screen = (() => {
    switch (route.page) {
      case 'agents': return <AgentsPage {...props} />
      case 'tasks': return <TasksPage key={param('view') ?? 'default'} initialView={param('view')} {...props} />
      case 'football': return <FootballPage {...props} forecast={param('forecast')} />
      case 'performance': return <PerformancePage key={`${param('view')}:${param('category')}`} initialView={param('view')} initialCategory={param('category')} />
      case 'factors': return <FactorsPage key={param('model') ?? 'default'} initialModel={param('model')} {...props} />
      case 'discovery': return <DiscoveryPage {...props} />
      case 'models': return <ModelsPage {...props} />
      case 'coverage': return <CoveragePage {...props} />
      case 'usage': return <UsagePage {...props} />
      case 'activity': return <ActivityPage initialCorrelation={param('correlation')} {...props} />
      case 'system': return <SystemPage />
      default: return <Overview />
    }
  })()
  return <div className="shell">
    <a href="#main-content" className="skip-link" onClick={event => { event.preventDefault(); document.getElementById('main-content')?.focus() }}>İçeriğe geç</a>
    {menu && <button className="mobile-backdrop" aria-label="Menüyü kapat" onClick={() => setMenu(false)} />}
    <aside className={`sidebar ${menu ? 'mobile-open' : ''}`}>
      <div className="brand-row"><a className="brand" href="#overview"><span className="brand-mark"><Activity size={23} strokeWidth={2.4} /></span><span><b>AgentCore</b><small>Yerel Kontrol Merkezi</small></span></a>
        <button className="sidebar-close" aria-label="Menüyü kapat" onClick={() => setMenu(false)}><X size={19} /></button></div>
      <nav aria-label="Kontrol merkezi sayfaları">{navigation.map(group => <div className="nav-group" key={group.name}>
        <div className="nav-label">{group.name}</div>{group.items.map(item => <a key={item.id} href={`#${item.id}`} aria-current={route.page === item.id ? 'page' : undefined} className={route.page === item.id ? 'current' : ''}>
          <item.icon size={17} strokeWidth={1.65} />{item.label}
        </a>)}</div>)}</nav>
      <div className="sidebar-foot"><div className="local-mark"><i /></div><div><strong>Yerel ortam</strong><small>{location.host}</small></div></div>
    </aside>
    <div className="workspace">
      <header className="topbar"><div className="breadcrumb"><button className="icon-btn mobile-menu" aria-label="Menüyü aç" aria-expanded={menu} onClick={() => setMenu(!menu)}><Menu size={20} /></button>
        <span>Kontrol Merkezi</span><b>{page.label}</b></div><div className="top-actions"><time>{dateTime(clock)} TSİ</time>
        <button className="icon-btn" title={dark ? 'Açık tema' : 'Koyu tema'} aria-label={dark ? 'Açık tema' : 'Koyu tema'} onClick={() => setDark(!dark)}>{dark ? <Sun size={18} /> : <Moon size={18} />}</button></div>
      </header><main id="main-content" tabIndex={-1}>{screen}</main>
    </div>
  </div>
}

createRoot(document.getElementById('root')!).render(<StrictMode><App /></StrictMode>)
