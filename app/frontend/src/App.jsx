import { useEffect, useState } from 'react'
import { api } from './api'

const LABELS = { apple: 'Apple', banana: 'Banana', orange: 'Orange', tomato: 'Tomato', strawberry: 'Strawberry',
  lettuce: 'Lettuce', bell_pepper: 'Bell pepper', cucumber: 'Cucumber' }
const nice = (f) => LABELS[f] || f

function UploadPanel({ health, onResult }) {
  const [file, setFile] = useState(null)
  const [preview, setPreview] = useState(null)
  const [opts, setOpts] = useState({ storage_location: 'fridge', packaging: 'open', days_since_purchase: 1, food_override: '' })
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  const pick = (f) => { setFile(f); setPreview(f ? URL.createObjectURL(f) : null) }
  const set = (k) => (e) => setOpts({ ...opts, [k]: e.target.value })

  const submit = async (e) => {
    e.preventDefault()
    if (!file) return setError('Choose a photo first')
    setBusy(true); setError('')
    const form = new FormData()
    form.append('image', file)
    Object.entries(opts).forEach(([k, v]) => v !== '' && form.append(k, v))
    try { onResult(await api.analyze(form)) } catch (err) { setError(err.message) } finally { setBusy(false) }
  }

  return (
    <form className="card upload" onSubmit={submit}>
      <h2>1 · Scan a food item</h2>
      <label className={`drop ${preview ? 'has' : ''}`}>
        {preview ? <img src={preview} alt="preview" /> : <span>Click or drop a photo (JPG / PNG)</span>}
        <input type="file" accept="image/*" onChange={(e) => pick(e.target.files[0])} />
      </label>
      <div className="grid2">
        <label>Storage
          <select value={opts.storage_location} onChange={set('storage_location')}>
            {(health?.storage_locations || ['fridge']).map((s) => <option key={s}>{s}</option>)}
          </select>
        </label>
        <label>Packaging
          <select value={opts.packaging} onChange={set('packaging')}>
            {(health?.packaging || ['open']).map((s) => <option key={s} value={s}>{s.replace('_', ' ')}</option>)}
          </select>
        </label>
        <label>Days since purchase
          <input type="number" min="0" step="0.5" value={opts.days_since_purchase} onChange={set('days_since_purchase')} />
        </label>
        <label>Food (optional override)
          <select value={opts.food_override} onChange={set('food_override')}>
            <option value="">auto-detect</option>
            {(health?.foods || []).map((f) => <option key={f} value={f}>{nice(f)}</option>)}
          </select>
        </label>
      </div>
      <button disabled={busy}>{busy ? 'Analysing…' : 'Analyse freshness'}</button>
      {error && <p className="error">{error}</p>}
    </form>
  )
}

function ResultCard({ r }) {
  if (!r) return (
    <div className="card result empty"><h2>2 · Result</h2><p>Upload a photo to see the predicted freshness and remaining shelf life.</p></div>
  )
  return (
    <div className={`card result u-${r.urgency.level}`}>
      <h2>2 · Result</h2>
      <div className="big">{nice(r.food)} — <strong>{r.freshness}</strong></div>
      <div className="meter" aria-label={`P(fresh) ${Math.round(r.p_fresh * 100)} percent`}>
        <span style={{ width: `${r.p_fresh * 100}%` }} />
      </div>
      <p>P(fresh) = {(r.p_fresh * 100).toFixed(1)} % · confidence {(r.confidence * 100).toFixed(1)} %</p>
      <div className="days"><strong>{r.remaining_days}</strong> days of shelf life left</div>
      <span className={`badge ${r.urgency.level}`}>{r.urgency.label}</span>
      <p className="muted">Vision: {r.vision_mode} · Shelf life: {r.shelf_life_mode}</p>
    </div>
  )
}

function Inventory({ items, onRemove }) {
  return (
    <div className="card">
      <h2>3 · Consume first</h2>
      {items.length === 0 ? <p className="muted">Inventory is empty.</p> : (
        <table>
          <thead><tr><th>#</th><th>Item</th><th>Status</th><th>Days left</th><th>Priority</th><th></th></tr></thead>
          <tbody>
            {items.map((it, i) => (
              <tr key={it.id}>
                <td>{i + 1}</td>
                <td>{nice(it.food)}<div className="muted small">{it.storage_location}</div></td>
                <td>{it.freshness} ({Math.round(it.p_fresh * 100)}%)</td>
                <td>{it.remaining_days}</td>
                <td><span className={`badge ${it.urgency.level}`}>{it.urgency.label}</span></td>
                <td><button className="link" onClick={() => onRemove(it.id)} aria-label="remove">✕</button></td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </div>
  )
}

function Recipes({ recipes }) {
  return (
    <div className="card">
      <h2>4 · Recipe ideas</h2>
      {recipes.length === 0 ? <p className="muted">Add items to get suggestions.</p> : (
        <ul className="recipes">
          {recipes.map((r) => (
            <li key={r.name}>
              <strong>{r.name}</strong> <span className="muted small">· {r.minutes} min</span>
              <div className="small">Uses: {r.uses.map(nice).join(', ')}
                {r.missing.length > 0 && <span className="muted"> · also need: {r.missing.map(nice).join(', ')}</span>}
              </div>
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}

export default function App() {
  const [health, setHealth] = useState(null)
  const [result, setResult] = useState(null)
  const [items, setItems] = useState([])
  const [recipes, setRecipes] = useState([])
  const [offline, setOffline] = useState(false)

  const refresh = async () => {
    try {
      const [inv, rec] = await Promise.all([api.inventory(), api.recipes()])
      setItems(inv); setRecipes(rec); setOffline(false)
    } catch { setOffline(true) }
  }
  useEffect(() => { api.health().then(setHealth).catch(() => setOffline(true)); refresh() }, [])

  const onResult = (r) => { setResult(r); refresh() }
  return (
    <>
      <header>
        <div className="logo">FreshSense<span>.</span></div>
        <div className="actions">
          <button className="ghost" onClick={async () => { await api.seedDemo(); refresh() }}>Load demo items</button>
          <button className="ghost" onClick={async () => { await api.clear(); setResult(null); refresh() }}>Clear</button>
        </div>
      </header>
      {offline && <div className="banner error">Backend not reachable — start it with <code>uvicorn app.backend.main:app --port 8000</code></div>}
      {health?.vision_mode === 'demo-heuristic' && (
        <div className="banner">Demo mode: no trained CNN found in <code>models/</code>, freshness comes from a simple colour heuristic.</div>
      )}
      <main>
        <UploadPanel health={health} onResult={onResult} />
        <ResultCard r={result} />
        <Inventory items={items} onRemove={async (id) => { await api.remove(id); refresh() }} />
        <Recipes recipes={recipes} />
      </main>
      <footer>ITE351 AI &amp; Applications · FreshSense team · 2026</footer>
    </>
  )
}
