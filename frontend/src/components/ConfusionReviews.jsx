import React, { useEffect, useState } from 'react'
import api from '../services/api'
import { LABELS, apiError } from '../utils/analysisUi'
import { ErrorNotice, Loading, Pagination } from './AnalysisViews'

export default function ConfusionReviews({ pair, analysisId, onReview }) {
  const [page, setPage] = useState(1)
  const [result, setResult] = useState(null)
  const [error, setError] = useState(null)
  useEffect(() => {
    let active = true
    api.getConfusionReviews(pair.actual, pair.predicted, page, analysisId)
      .then(value => { if (active) setResult({ page, value }) })
      .catch(e => { if (active) setError(apiError(e, 'Daftar ulasan tidak dapat dimuat.')) })
    return () => { active = false }
  }, [pair.actual, pair.predicted, analysisId, page])

  const data = result?.page === page ? result.value : null
  return <section className="space-y-3 rounded-lg border border-primary-200 bg-primary-50 p-4" aria-label="Ulasan dari sel terpilih">
    <h3 className="font-semibold">Aktual {LABELS[pair.actual]} → prediksi {LABELS[pair.predicted]}</h3>
    {error ? <ErrorNotice>{error}</ErrorNotice> : !data ? <Loading /> : <>
      <p className="text-sm text-gray-600" role="status">{data.pagination.total} ulasan pada sel ini</p>
      <ul className="grid gap-2">
        {data.data.map(row => <li key={row.id} className="rounded-lg border bg-white p-3">
          <p className="whitespace-pre-wrap break-words text-sm">{row.original_content}</p>
          <div className="mt-2 flex items-center justify-between gap-2">
            <span className="text-xs text-gray-600">{row.label_source ? `Label rujukan · ${row.label_source.toLowerCase() === 'expert' ? 'Pakar' : 'Leksikon'}` : ''}</span>
            <button className="text-sm font-medium text-primary-700 underline" onClick={() => onReview(row.id)}>Lihat Proses</button>
          </div>
        </li>)}
      </ul>
      <Pagination pagination={data.pagination} onPage={next => { setError(null); setPage(next) }} />
    </>}
  </section>
}
