const j = async (r) => {
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText)
  return r.json()
}
export const api = {
  health: () => fetch('/api/health').then(j),
  inventory: () => fetch('/api/inventory').then(j),
  recipes: () => fetch('/api/recipes').then(j),
  seedDemo: () => fetch('/api/inventory/demo', { method: 'POST' }).then(j),
  clear: () => fetch('/api/inventory', { method: 'DELETE' }).then(j),
  remove: (id) => fetch(`/api/inventory/${id}`, { method: 'DELETE' }).then(j),
  analyze: (form) => fetch('/api/analyze', { method: 'POST', body: form }).then(j),
}
