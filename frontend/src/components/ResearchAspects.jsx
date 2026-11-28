import React, { useEffect, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import api from '../services/api'
import { CLASSES, LABELS, apiError } from '../utils/analysisUi'
import SentimentCharts from './SentimentCharts'
import { Badge, ErrorNotice, Loading, Pagination, TableWrap } from './AnalysisViews'

export const researchAspectLink = (aspect, sentiment) =>
  `/research?${new URLSearchParams({ tab: 'aspects', aspect, sentiment })}`

export default function ResearchAspects({ distribution }) {
  const [params, setParams] = useSearchParams()
  const [percentage, setPercentage] = useState(true)
  const [result, setResult] = useState(null)
  const aspect = params.get('aspect') || ''
  const sentiment = params.get('sentiment') || ''
  const search = params.get('search') || ''
  const page = Math.max(1, Number.parseInt(params.get('page'), 10) || 1)
  const [draft, setDraft] = useState(search)
  const filters = params.toString()

  useEffect(() => setDraft(search), [search])
  useEffect(() => {
    let active = true
    api.getResearchAspectReviews({ aspect, sentiment, search, page })
      .then(data => { if (active) setResult({ filters, data }) })
      .catch(e => { if (active) setResult({ filters, error: apiError(e) }) })
    return () => { active = false }
  }, [filters, aspect, sentiment, search, page])

  const update = (key, value) => {
    const next = new URLSearchParams(params)
    if (key !== 'page') next.delete('page')
    if (value) next.set(key, value)
    else next.delete(key)
    setParams(next)
  }

  const current = result?.filters === filters ? result : null
  return <section className="surface-panel space-y-5">
    <div>
      <h2 className="font-semibold">Sentimen per aspek penelitian</h2>
      <p className="mt-1 text-sm text-gray-600">Leksikon menilai teks yang terkait dengan tiap aspek. Satu ulasan dapat menyumbang ke beberapa aspek. Pilih segmen untuk membuka ulasan terkait.</p>
    </div>
    <label className="block text-sm"><input type="checkbox" checked={percentage} onChange={e => setPercentage(e.target.checked)} /> Tampilkan persentase per aspek</label>
    <SentimentCharts distribution={distribution} caption="Distribusi sentimen aspek" percentage={percentage}
      unit="pasangan ulasan–aspek" resultLink={researchAspectLink} />
    <div className="flex flex-wrap items-center gap-3 border-t pt-4">
      <label className="text-sm">Aspek <select className="rounded border p-2" value={aspect} onChange={e => update('aspect', e.target.value)}>
        <option value="">Semua</option>{Object.keys(distribution || {}).map(name => <option key={name}>{name}</option>)}
      </select></label>
      <label className="text-sm">Sentimen aspek <select className="rounded border p-2" value={sentiment} onChange={e => update('sentiment', e.target.value)}>
        <option value="">Semua</option>{CLASSES.map(label => <option key={label} value={label}>{LABELS[label]}</option>)}
      </select></label>
      <form className="flex flex-wrap gap-2" onSubmit={e => { e.preventDefault(); update('search', draft.trim()) }}>
        <input className="rounded border p-2 text-sm" aria-label="Cari ulasan aspek penelitian" placeholder="Cari ulasan…" value={draft} onChange={e => setDraft(e.target.value)} />
        <button className="rounded border px-3 text-sm">Cari</button>
      </form>
    </div>
    {!current ? <Loading /> : current.error ? <ErrorNotice>{current.error}</ErrorNotice> : <>
      <p className="text-sm text-gray-600" role="status">{current.data.pagination.total} pasangan ulasan–aspek sesuai filter</p>
      <TableWrap><table className="w-full text-left text-sm">
        <thead className="bg-gray-50"><tr>{['Aspek', 'Sentimen leksikon', 'Ulasan asli', 'Teks terkait aspek'].map(name =>
          <th key={name} className="p-3" scope="col">{name}</th>)}</tr></thead>
        <tbody>{current.data.data.map(row => <tr key={`${row.id}-${row.aspect}`} className="border-t align-top">
          <th scope="row" className="p-3">{row.aspect}</th><td className="p-3"><Badge value={row.sentiment} /></td>
          <td className="min-w-40 whitespace-pre-wrap break-words p-3">{row.original_content}</td>
          <td className="min-w-40 whitespace-pre-wrap break-words p-3">{row.aspect_text}</td>
        </tr>)}</tbody>
      </table></TableWrap>
      {!current.data.data.length && <p className="text-sm text-gray-600">Tidak ada ulasan yang cocok dengan filter.</p>}
      <Pagination pagination={current.data.pagination} onPage={next => update('page', next)} />
    </>}
  </section>
}
