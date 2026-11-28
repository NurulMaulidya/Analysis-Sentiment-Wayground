import React, { useEffect, useState } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import api from '../services/api'
import InferenceModelSelect from '../components/InferenceModelSelect'
import SessionNav from '../components/SessionNav'
import UploadCoverage from '../components/UploadCoverage'
import SentimentCharts from '../components/SentimentCharts'
import { ErrorNotice, Loading } from '../components/AnalysisViews'
import { apiError, versionLabel, statusLabel } from '../utils/analysisUi'

const analysisStages = ['Deduplikasi', 'Preprocessing', 'TF-IDF', 'Labeling SVM', 'Aspek', 'Evaluasi']

export default function AnalysisDetail() {
  const { id } = useParams(), navigate = useNavigate()
  const [analysis,setAnalysis] = useState(null), [error,setError] = useState(null), [busy,setBusy] = useState('')
  const reload = async () => setAnalysis((await api.getAnalysis(id)).analysis)
  useEffect(() => {
    let active = true
    setAnalysis(null)
    setError(null)
    api.getAnalysis(id).then(response => { if (active) setAnalysis(response.analysis) })
      .catch(error => { if (active) setError(apiError(error)) })
    return () => { active = false }
  }, [id])
  const [failedStage, setFailedStage] = useState('')
  const run = async () => {
    setError(null)
    setFailedStage('')
    let stage = ''
    const start = name => { stage = name; setBusy(name) }
    try {
      start('Deduplikasi');await api.deduplicate(id)
      start('Preprocessing');await api.preprocess(id)
      start('TF-IDF');await api.transformTfidf(id)
      start('Labeling SVM');const prediction = await api.predict(id)
      if (!prediction.predicted) {
        setFailedStage(stage)
        await reload()
        setError('Tidak ada ulasan dengan fitur TF-IDF yang dikenal. Periksa cakupan unggahan dan hasil preprocessing.')
        return
      }
      start('Aspek');await api.detectAspects(id)
      const predicted = (await api.getAnalysis(id)).analysis
      if (predicted.flow.evaluable > 0) {start('Evaluasi');await api.evaluate(id)}
      await reload()
    } catch(e) {setFailedStage(stage);setError(apiError(e));await reload().catch(()=>{})} finally {setBusy('')}
  }
  const remove = async () => {if(!window.confirm('Hapus sesi beserta hasil analisisnya?'))return;try{await api.deleteAnalysis(id);navigate('/history')}catch(e){setError(apiError(e))}}
  const currentStage = analysisStages.indexOf(busy || failedStage)
  const current = String(analysis?.id) === id ? analysis : null
  if (!current) return error ? <ErrorNotice>{error}</ErrorNotice> : <Loading/>
  const f=current.flow
  return <div className="space-y-5"><SessionNav id={id} analysis={current}/><header className="flex justify-between gap-3"><div><h1 className="text-2xl font-bold">{current.name}</h1><p className="text-sm text-gray-500">{current.filename} · {statusLabel(current.status)}</p></div><button className="text-red-700 border rounded px-3 disabled:opacity-40" disabled={!!busy} onClick={remove}>Hapus</button></header>{error && <ErrorNotice>{error}</ErrorNotice>}<section className="bg-white border border-slate-200 rounded-xl p-5 flex flex-wrap gap-4 justify-between items-center"><div><p className="font-semibold">Satu langkah untuk melihat gambaran ulasan Anda.</p><p className="text-sm text-gray-600">Analisis ulang memperbarui hasil pada sesi ini.</p><InferenceModelSelect /></div><button className="px-4 py-2 rounded bg-primary-600 text-white disabled:opacity-40" disabled={!!busy} onClick={run}>{busy ? `Memproses ${busy}…` : current.predictions_ready ? 'Analisis ulang' : 'Jalankan analisis lengkap'}</button></section>
    {currentStage >= 0 && <ol className="grid gap-2 sm:grid-cols-3" aria-label="Tahapan analisis" aria-live="polite">
      {analysisStages.filter(name => name !== 'Evaluasi' || current.has_actual_labels).map((name, index) => {
        const status = index < currentStage ? 'Selesai' : index > currentStage ? 'Menunggu' : failedStage ? 'Terhenti' : 'Berjalan'
        return <li key={name} aria-current={index === currentStage ? 'step' : undefined}
          className="rounded-lg border border-primary-100 bg-white p-3 text-sm">
          <span className="font-medium">{name}</span>
          <span className="block text-xs text-slate-600">{status}</span>
        </li>
      })}
    </ol>}
    <section className="grid grid-cols-2 lg:grid-cols-4 gap-4">{[['Ulasan dianalisis',f.predicted],['Positif',f.distribution.positif],['Negatif',f.distribution.negatif],['Netral',f.distribution.netral]].map(([k,v])=><div key={k} className="stat-tile"><p className="text-xs text-slate-500">{k}</p><p className="text-3xl font-semibold mt-3">{v}</p></div>)}</section><UploadCoverage analysis={current} />{!f.source_complete && <p className="text-amber-800 text-sm">Baris dengan teks awal kosong tidak masuk ke tabel ulasan.</p>}{current.predictions_ready && <section className="bg-white border rounded-xl p-4"><SentimentCharts distribution={{'Hasil sesi':f.distribution}} caption="Distribusi Labeling SVM"/></section>}<div className="flex flex-wrap gap-3"><Link className="action-primary" to={`/analysis/${id}/results/predictions`}>Lihat hasil sentimen →</Link><Link className="action-quiet" to={`/analysis/${id}/results/aspects`}>Lihat analisis aspek →</Link>{current.has_actual_labels && <Link className="action-quiet" to={`/analysis/${id}/results/evaluation`}>Evaluasi file ini →</Link>}</div><details className="surface-panel"><summary className="cursor-pointer font-semibold text-sm">Telusuri preprocessing dan model</summary><div className="mt-4 space-y-4"><div className="flex flex-wrap gap-4 text-sm">{[['data/original','Data awal'],['pipeline/preprocessing/cleaning','Tujuh tahap preprocessing'],['tfidf','Bobot TF-IDF']].map(([path,name])=><Link key={path} className="text-primary-700 underline" to={`/analysis/${id}/${path}`}>{name}</Link>)}</div><section className="bg-white border rounded-xl p-4"><p>Versi model hasil tersimpan: <strong>{versionLabel(current)}</strong></p>{current.preprocessing_signature && <p className="mt-1 break-all text-xs text-gray-500">Fingerprint preprocessing {current.preprocessing_signature}</p>}{current.predicted_at && <p className="text-sm text-gray-500 mt-1">{new Date(current.predicted_at).toLocaleString('id-ID',{timeZone:'Asia/Jakarta'})} WIB</p>}<p className="text-sm text-gray-500 mt-2">Ringkasan sesi ini mencakup seluruh data. Data upload tidak mengubah model penelitian.</p></section></div></details><section className="bg-white border rounded-xl p-4 space-y-3"><h2 className="font-semibold">Unduh hasil sesi</h2><div className="flex flex-wrap gap-3 text-sm">{['validation','preprocessing',...(current.predictions_ready ? ['predictions','aspects'] : []),...(current.evaluation_ready ? ['evaluation'] : [])].map(k=><a key={k} className="text-primary-700 underline" href={`/api/v1/analysis/${id}/export/${k}`}>{({validation:'Validasi',preprocessing:'Preprocessing',predictions:'Prediksi',aspects:'Aspek',evaluation:'Evaluasi'})[k]}</a>)}</div></section></div>
}
