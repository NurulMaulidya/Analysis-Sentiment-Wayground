import React, { useCallback, useEffect, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import api from '../services/api'
import ResearchExamples from '../components/ResearchExamples'
import ResearchDataset, { researchDatasetLink } from '../components/ResearchDataset'
import ResearchAspects from '../components/ResearchAspects'
import ResearchModelExperiments, { experimentLink } from '../components/ResearchModelExperiments'
import ResearchDiagnostics from '../components/ResearchDiagnostics'
import ConfusionReviews from '../components/ConfusionReviews'
import ProcessDetails from '../components/ProcessDetails'
import { ErrorNotice, EvaluationView, Loading, TableWrap } from '../components/AnalysisViews'
import { apiError, percent } from '../utils/analysisUi'

export default function Research() {
  const [data, setData] = useState(null), [error, setError] = useState(null)
  const [params] = useSearchParams()
  const tab = params.get('tab') || 'evaluation'
  const [cell, setCell] = useState(null), [selected, setSelected] = useState(null)
  const closeReview = useCallback(() => setSelected(null), [])
  useEffect(() => { let active = true; api.getResearch().then(r => { if (active) setData(r) }).catch(e => { if (active) setError(apiError(e)) }); return () => { active = false } }, [])
  const titles = { 1: 'Sensitivitas split', 2: 'Threshold labeling', 3: 'Konfigurasi TF-IDF', 4: 'Parameter SVM', 5: 'Penyeimbangan kelas', 6: 'OVO versus OVR', 7: 'Regularisasi dan gap train/CV' }
  const evaluation = data?.evaluation
  return <div className="space-y-5">
    <h1 className="text-xl font-bold">Penelitian & Evaluasi Model</h1>
    <p className="text-sm text-gray-600">Hasil penelitian tersimpan, terpisah dari evaluasi file upload pengguna. Membuka halaman ini tidak melatih atau mengevaluasi ulang model.</p>{error ? <ErrorNotice>{error}</ErrorNotice> : !data ? <Loading /> : <>
      <nav className="flex flex-wrap gap-2" aria-label="Penelitian">{[['evaluation', 'Evaluasi Tersimpan'], ['dataset', 'Dataset & Split'], ['model', 'TF-IDF & SVM'], ['examples', 'Contoh Proses'], ['experiments', 'Tujuh Eksperimen'], ['aspects', 'Aspek Penelitian'], ['diagnostics', 'Diagnostik Model']].map(([k, name]) => <Link key={k} to={k === 'evaluation' ? '/research' : `/research?tab=${k}`} aria-current={tab === k ? 'page' : undefined} className={`border rounded px-3 py-2 text-sm ${tab === k ? 'bg-primary-600 text-white' : 'bg-white'}`}>{name}</Link>)}</nav>
      {tab === 'aspects' && <ResearchAspects distribution={data.stats.aspect_sentiment} />}
      {tab === 'diagnostics' && <ResearchDiagnostics />}
      {tab === 'examples' && <ResearchExamples />}{tab === 'dataset' && <ResearchDataset />}
      {tab === 'experiments' && <section className="bg-white border rounded-xl p-5 space-y-4"><p>Hasil eksperimen memakai split Stage 5. Ambang leksikon diuji terhadap anotasi pakar di development.</p><p>Hasil konfigurasi terpilih: <strong>{percent(data.selection.development_cv?.f1_macro_mean)}</strong></p><TableWrap><table className="w-full text-sm text-left"><thead><tr><th className="p-3">No.</th><th>Percobaan</th><th>Bukti</th></tr></thead><tbody>{data.experiments.sort((a, b) => a.number - b.number).map(e => <tr className="border-t" key={e.number}><td className="p-3">{e.number}</td><td className="p-3"><Link className="text-primary-700 underline" to={experimentLink(e.number)}>{titles[e.number]}</Link></td><td className="p-3"><p className="font-medium">{e.result}</p><p className="mt-1">{percent(e.metric)} <span className="text-xs text-gray-500">{e.metric_label}</span></p>{e.note && <p className="text-xs text-amber-800 mt-1">{e.note}</p>}</td></tr>)}</tbody></table></TableWrap></section>}{tab === 'model' && <ResearchModelExperiments />}
      {tab === 'evaluation' && <section className="bg-white border rounded-xl p-5 space-y-4">
        <Link to={researchDatasetLink('holdout')} className="inline-block text-sm font-medium text-primary-700 underline">Telusuri dataset holdout</Link>
        <EvaluationView evaluation={{ metrics: evaluation.holdout_metrics, classification_report: evaluation.per_class, confusion_matrix: evaluation.confusion_matrix, confusion_matrix_labels: evaluation.confusion_matrix_labels, correct_count: evaluation.confusion_matrix.reduce((n, row, i) => n + row[i], 0), incorrect_count: evaluation.dataset.holdout_samples - evaluation.confusion_matrix.reduce((n, row, i) => n + row[i], 0) }} scope="research" onCellSelect={setCell} selectedCell={cell}>
        {cell && <ConfusionReviews key={cell.actual + '-' + cell.predicted} pair={cell} onReview={setSelected} />}
      </EvaluationView></section>}
      {selected !== null && <ProcessDetails research reviewId={selected} onClose={closeReview} />}
    </>}
  </div>
}
