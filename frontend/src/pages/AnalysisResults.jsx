import React, { useCallback, useEffect, useState } from 'react'
import { Link, useLocation, useParams, useSearchParams } from 'react-router-dom'
import SessionNav from '../components/SessionNav'
import ProcessDetails from '../components/ProcessDetails'
import ConfusionReviews from '../components/ConfusionReviews'
import UploadCoverage from '../components/UploadCoverage'
import apiService from '../services/api'
import { AspectView, ErrorNotice, EvaluationView, Loading, Pagination, PredictionView } from '../components/AnalysisViews'
import { apiError, CLASSES, LABELS, predicted, resultTab, versionLabel } from '../utils/analysisUi'

const noActualLabels = 'Evaluasi model belum tersedia karena dataset tidak memiliki label aktual. Silakan unggah dataset berlabel untuk menghitung metrik dan confusion matrix.'

export default function AnalysisResults() {
  const { id } = useParams()
  const { pathname } = useLocation()
  const tab = resultTab(pathname)
  const [analysis, setAnalysis] = useState(null)
  const [data, setData] = useState(null)
  const [busy, setBusy] = useState(true)
  const [error, setError] = useState(null)
  const [selected, setSelected] = useState(null)
  const [cell, setCell] = useState(null)
  const closeReview = useCallback(() => setSelected(null), [])
  const [params, setParams] = useSearchParams()
  const page = Math.max(1, Number.parseInt(params.get('page'), 10) || 1)
  const aspect = tab === 'aspects' ? params.get('aspect') || '' : ''
  const sentiment = params.get('sentiment') || ''
  const search = params.get('search') || ''
  const [draft, setDraft] = useState(search)
  const [refresh, setRefresh] = useState(0)
  useEffect(() => { setDraft(search); setSelected(null) }, [id, tab, search])
  useEffect(() => setCell(null), [id, tab])
  const changeFilter = (key, nextValue) => {
    const next = new URLSearchParams(params)
    if (nextValue) next.set(key, nextValue)
    else next.delete(key)
    next.delete('page')
    if (key === 'aspect' && nextValue === '__none__') next.delete('sentiment')
    setParams(next)
  }
  useEffect(() => {
    let active = true
    setBusy(true); setError(null)
    const fetchData = tab === 'aspects' ? apiService.getAspectsData(id, 1, 20)
      : tab === 'evaluation' ? apiService.getEvaluation(id) : apiService.getPredictions(id, page, 20, sentiment || null, search)
    Promise.all([apiService.getAnalysis(id), fetchData, tab === 'aspects' ? apiService.getAspectReviews(id, page, aspect, sentiment, search)
      : Promise.resolve(null)]).then(([a, result, reviewRows]) => {
      if (tab === 'aspects') result = { ...result, review_rows: reviewRows.data, flow: reviewRows.flow, pagination: reviewRows.pagination }
      if (active) { setAnalysis(a.analysis); setData({ id, tab, value: result }) }
    }).catch(err => { if (active) { setError(apiError(err)); setData(null) } }).finally(() => { if (active) setBusy(false) })
    return () => { active = false }
  }, [id, tab, page, aspect, sentiment, search, refresh])
  const value = data?.id === id && data?.tab === tab ? data.value : null
  const current = String(analysis?.id) === id ? analysis : null
  const runMissing = async () => {
    setBusy(true); setError(null)
    try { if (tab === 'aspects') await apiService.detectAspects(id); else if (tab === 'predictions') await apiService.predict(id); else await apiService.evaluate(id); setRefresh(x => x + 1) }
    catch (err) { setError(apiError(err)); setBusy(false) }
  }
  return <div className="space-y-4"><SessionNav id={id} analysis={current} />
    <Link className="text-primary-700 text-sm" to={`/analysis/${id}`}>← Kembali ke analisis</Link>
    <div><h1 className="text-xl font-bold">Hasil analisis{current ? `: ${current.name}` : ''}</h1><p className="text-sm text-gray-500">Versi model: {current ? versionLabel(current) : '…'}</p></div>
    {error && <ErrorNotice>{error}</ErrorNotice>}
    <nav className="flex border-b gap-1" aria-label="Hasil analisis">{[['predictions', 'Labeling SVM'], ['aspects', 'Aspek'], ['evaluation', 'Evaluasi']].filter(([key]) => key !== 'evaluation' || current?.has_actual_labels).map(([key, label]) => <Link aria-current={tab === key ? 'page' : undefined} className={`px-4 py-3 text-sm ${tab === key ? 'border-b-2 border-primary-600 text-primary-700 font-semibold' : 'text-gray-600'}`} key={key} to={`/analysis/${id}/results/${key}`}>{label}</Link>)}</nav>
    {busy ? <Loading /> : current && value && <section className="bg-white border rounded-xl p-4 space-y-4">
      {tab === 'evaluation' && <>
        <UploadCoverage analysis={current} />
        {!current.has_actual_labels ? <p>{noActualLabels}</p>
          : value.evaluation ? <EvaluationView evaluation={value.evaluation} matrixExportUrl={`/api/v1/analysis/${id}/export/confusion-matrix`}
            onCellSelect={setCell} selectedCell={cell}>
              {cell && <ConfusionReviews key={id + '-' + cell.actual + '-' + cell.predicted} pair={cell} analysisId={id} onReview={setSelected} />}
            </EvaluationView>
          : current.predictions_ready && current.flow.evaluable === 0 ? <p>Tidak ada ulasan dengan label aktual dan prediksi yang keduanya valid.</p>
          : current.flow.evaluable > 0 ? <button className="action-primary" onClick={runMissing}>Jalankan evaluasi</button>
          : <p>Jalankan prediksi SVM untuk menghitung metrik file ini.</p>}
      </>}
      {tab === 'predictions' && current.predictions_ready && !current.has_actual_labels && <p className="text-sm text-slate-600">{noActualLabels}</p>}
      {tab === 'evaluation' ? null
        : !predicted(current) ? <div className="space-y-3"><p>Belum ada label prediksi. Jalankan TF-IDF dan prediksi SVM; ulasan tanpa fitur dikenal dikecualikan.</p>{tab === 'predictions' && current.flow?.tfidf_ready ? <button onClick={runMissing} className="bg-primary-600 text-white rounded px-4 py-2">Jalankan Labeling SVM</button> : <Link className="text-primary-700 underline" to={`/analysis/${id}/tfidf`}>Buka TF-IDF</Link>}</div>

        : tab === 'aspects' && !value.ready ? <div><p>Analisis aspek belum dijalankan.</p>{current.predictions_ready && <button className="mt-3 px-4 py-2 bg-primary-600 text-white rounded" onClick={runMissing}>Jalankan analisis aspek</button>}</div>
        : <>
          <div className="flex flex-wrap gap-3 items-center">
            {tab === 'aspects' && <label className="text-sm">Filter aspek <select className="border rounded p-2" value={aspect} onChange={e => changeFilter('aspect', e.target.value)}><option value="">Semua</option>{Object.keys(value.distribution || {}).map(key => <option key={key}>{key}</option>)}<option value="__none__">Tanpa aspek</option></select></label>}
            <label className="text-sm">{tab === 'aspects' ? 'Sentimen aspek' : 'Filter sentimen'} <select className="border rounded p-2" disabled={aspect === '__none__'} value={sentiment} onChange={e => changeFilter('sentiment', e.target.value)}><option value="">Semua</option>{CLASSES.map(key => <option value={key} key={key}>{LABELS[key]}</option>)}</select></label>
            <form className="flex flex-wrap gap-2" onSubmit={e => { e.preventDefault(); changeFilter('search', draft.trim()) }}><input aria-label="Cari ulasan" className="border rounded p-2 text-sm" value={draft} onChange={e => setDraft(e.target.value)} placeholder="Cari ulasan…" /><button className="border rounded px-3 text-sm">Cari</button></form>
          </div>
          {tab === 'aspects' && <p className="text-sm text-slate-600">{value.pagination?.total ?? 0} ulasan sesuai filter. Grafik dan ringkasan mencakup seluruh sesi.</p>}
          {tab === 'aspects' ? <AspectView data={value} onReview={setSelected}
            resultLink={(aspectName, label) => `/analysis/${id}/results/aspects?${new URLSearchParams({ aspect: aspectName, sentiment: label })}`} />
            : <PredictionView data={value} onReview={setSelected} />}
          <Pagination pagination={value.pagination} onPage={nextPage => setParams({ ...Object.fromEntries(params), page: String(nextPage) })} disabled={busy} />
        </>}
      {current.model_identity_status === 'unknown' && <p className="text-sm text-amber-800">Versi prediksi lama tidak tercatat. Analisis ulang dari halaman analisis untuk memakai model aktif.</p>}
    </section>}
    {current?.predictions_ready && <div className="flex flex-wrap gap-3 text-sm"><a className="text-primary-700 underline" href={`/api/v1/analysis/${id}/export/${tab === 'aspects' ? 'aspects' : 'predictions'}`}>{tab === 'aspects' ? 'Unduh analisis aspek CSV' : 'Unduh prediksi CSV'}</a>{tab === 'predictions' && <Link className="text-primary-700 underline" to={`/analysis/${id}/results/aspects`}>Lanjut ke Analisis Aspek →</Link>}</div>}
    {selected !== null && <ProcessDetails id={id} reviewId={selected} onClose={closeReview} />}
  </div>
}
