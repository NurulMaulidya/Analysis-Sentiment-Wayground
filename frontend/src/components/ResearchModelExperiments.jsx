import React, { useEffect, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import api from '../services/api'
import { LABELS, apiError } from '../utils/analysisUi'
import { ErrorNotice, Loading, Pagination, TableWrap } from './AnalysisViews'

const number = new Intl.NumberFormat('id-ID', { maximumFractionDigits: 4 })
const decimal = new Intl.NumberFormat('id-ID', { minimumFractionDigits: 2, maximumFractionDigits: 2 })
const pct = value => value == null ? '—' : decimal.format(value * 100) + '%'
const pp = value => value == null ? '—' : decimal.format(value * 100) + ' pp'
const titles = ['Porsi latih per fold', 'Ambang Netral', 'TF-IDF', 'SVM', 'Penyeimbangan kelas', 'OvO dan OvR', 'Regularisasi']
const parameters = {
  train_ratio: 'Porsi latih per fold', threshold: 'Ambang Netral', max_features: 'Batas fitur',
  ngram_range: 'N-gram', sublinear_tf: 'TF sublinear', min_df: 'min_df', max_df: 'max_df',
  kernel: 'Kernel', C: 'C', gamma: 'Gamma', class_weight: 'Bobot kelas', method: 'Metode',
  strategy: 'Strategi', implementation: 'Implementasi',
}
const methods = { none: 'Tanpa penyeimbangan', class_weight_balanced: 'Bobot kelas seimbang',
  random_over: 'Random oversampling', random_under: 'Random undersampling', smote: 'SMOTE' }
const strategies = { ovo: 'One-vs-One (OvO)', ovr: 'One-vs-Rest (OvR)' }
const metricColumns = {
  1: ['f1', 'std'],
  2: ['f1', 'accuracy', 'precision', 'recall', 'neutral'],
  3: ['f1', 'std', 'vocabulary', 'seconds'],
  4: ['f1', 'std', 'seconds'],
  5: ['f1', 'std', 'seconds'],
  6: ['f1', 'std', 'accuracy', 'precision', 'recall', 'weighted', 'neutral'],
  7: ['train', 'f1', 'std', 'neutral', 'gap', 'gap_pass'],
}
const metricLabels = {
  f1: 'Macro F1 validasi', std: 'Simpangan baku F1', accuracy: 'Akurasi', precision: 'Precision macro',
  recall: 'Recall macro', neutral: 'F1 Netral', vocabulary: 'Kosakata aktual', seconds: 'Waktu (detik)',
  weighted: 'F1 tertimbang', train: 'Macro F1 latih', gap: 'Gap latih–validasi', gap_pass: 'Di bawah target gap',
}
const rules = [
  'Urutkan berdasarkan Macro F1 tertinggi, lalu simpangan baku terkecil. Semua kandidat memakai fold validasi yang sama.',
  'Pilih Macro F1 pakar tertinggi. Jika skornya sama, bandingkan akurasi lalu pilih ambang yang lebih kecil.',
  'Pilih Macro F1 tertinggi, lalu simpangan baku terkecil. Jika keduanya seri, lanjutkan ke batas fitur, min_df, n-gram, dan TF sublinear sesuai urutan pemeringkatan.',
  'Gunakan TF-IDF dari Eksperimen 3. Pilih Macro F1 tertinggi, lalu simpangan baku terkecil. Jika keduanya seri, prioritaskan kernel yang lebih sederhana, lalu C yang lebih kecil.',
  'Gunakan TF-IDF dan SVM terpilih. Urutkan metode berdasarkan Macro F1, lalu simpangan baku. Resampling diterapkan pada bagian latih setiap fold.',
  'Uji OvO dan OvR dengan parameter dari Eksperimen 3–5. Pilih Macro F1 tertinggi, lalu simpangan baku terkecil.',
  'Ubah C saja. Kandidat diagnostik perlu menurunkan gap sambil mempertahankan Macro F1 dan F1 Netral minimal setara dengan referensi.',
]

export const experimentLink = number => `/research?tab=model&experiment=${number}`
const parameterKeys = values => Object.keys(parameters).filter(key => Object.hasOwn(values, key))
const formatParameter = (key, value) => {
  if (key === 'train_ratio' || key === 'max_df') return pct(value)
  if (Array.isArray(value)) return value.join('–')
  if (typeof value === 'boolean') return value ? 'Aktif' : 'Nonaktif'
  if (typeof value === 'number') return number.format(value)
  if (key === 'method') return methods[value] ?? value
  if (key === 'strategy') return strategies[value] ?? value
  return value ?? 'Tanpa bobot'
}
const formatMetric = (key, value) => {
  if (key === 'gap_pass') return value ? 'Ya' : 'Tidak'
  if (key === 'std' || key === 'gap') return pp(value)
  if (key === 'vocabulary' || key === 'seconds') return number.format(value)
  return pct(value)
}

function Scores({ headers, rows }) {
  return <TableWrap><table className="w-full text-left text-sm">
    <thead className="bg-slate-50"><tr>{headers.map((label, i) => <th scope="col" className="p-2" key={i}>{label}</th>)}</tr></thead>
    <tbody>{rows.map((row, i) => <tr key={i} className="border-t">
      <th scope="row" className="whitespace-nowrap p-2 font-medium">{row[0]}</th>
      {row.slice(1).map((value, j) => <td key={j} className="whitespace-nowrap p-2 tabular-nums">{value}</td>)}
    </tr>)}</tbody>
  </table></TableWrap>
}

function CandidateDetails({ candidate }) {
  const { folds, per_class: classes, matrix, matrix_labels: labels } = candidate.detail
  const foldMetrics = [['train', 'Ulasan latih'], ['validation', 'Ulasan validasi'], ['accuracy', 'Akurasi'],
    ['precision_macro', 'Precision macro'], ['recall_macro', 'Recall macro'], ['f1_macro', 'Macro F1'],
    ['f1_weighted', 'F1 tertimbang']].filter(([key]) => folds?.[0]?.[key] != null)
  return <details className="min-w-28">
    <summary className="cursor-pointer text-primary-700 underline">{folds ? 'Skor per fold' : 'Metrik per kelas'}</summary>
    <div className="mt-2 space-y-3">
      {folds && <Scores headers={['Fold', ...foldMetrics.map(([, label]) => label)]}
        rows={folds.map(row => [row.fold, ...foldMetrics.map(([key]) =>
          ['train', 'validation'].includes(key) ? number.format(row[key]) : pct(row[key]))])} />}
      {classes && <Scores headers={['Kelas', 'Precision', 'Recall', 'F1', 'Jumlah ulasan']}
        rows={labels.map(key => [LABELS[key], pct(classes[key].precision), pct(classes[key].recall),
          pct(classes[key]['f1-score']), number.format(classes[key].support)])} />}
      {matrix && <>
        <p className="text-xs text-slate-600">Baris menunjukkan label rujukan. Kolom menunjukkan prediksi.</p>
        <Scores headers={['Confusion matrix', ...labels.map(label => LABELS[label])]}
          rows={matrix.map((row, i) => [LABELS[labels[i]], ...row.map(n => number.format(n))])} />
      </>}
    </div>
  </details>
}

function ExperimentDecision({ experiment, winner }) {
  const { number: step, candidates } = experiment
  const target = experiment.gap_threshold
  const belowTarget = candidates.filter(row => row.metrics.gap_pass)
  return <div className="space-y-2 rounded-lg bg-primary-50 p-4 text-sm">
    <p className="font-semibold">{step === 7 && experiment.selection_status === 'REFERENCE_RETAINED' ? 'C referensi dipertahankan' : step === 7 ? 'Kandidat diagnostik terpilih' : 'Kandidat terpilih'}</p>
    <p>{parameterKeys(winner.parameters).map(key => `${parameters[key]} ${formatParameter(key, winner.parameters[key])}`).join(' · ')} · Macro F1 <strong>{pct(winner.metrics.f1)}</strong></p>
    {step === 1 && <p>Rasio ini hanya mengatur porsi latih di dalam fold development. Partisi final tetap mengikuti Stage 5.</p>}
    {step === 2 && <p>{number.format(experiment.expert_rows)} ulasan pakar di development. Sebanyak {number.format(experiment.expert_holdout_rows)} anotasi pakar di holdout disisihkan. Ambang pembanding {number.format(experiment.comparison_threshold)}.</p>}
    {step === 3 && <p>SVM pembanding memakai kernel {experiment.baseline_svm.kernel} dengan C {number.format(experiment.baseline_svm.C)}. Kosakata aktual dihitung pada seluruh development untuk audit.</p>}
    {step === 4 && <p>Gamma dicantumkan sesuai artefak dan memengaruhi kernel nonlinier.</p>}
    {step === 6 && <p>F1 Netral pada tabel dihitung dari gabungan prediksi out-of-fold.</p>}
    {step === 7 && <>
      <p>{belowTarget.length} dari {candidates.length} kandidat memiliki gap bertanda di bawah {pp(target)}. Gap dihitung sebagai Macro F1 latih dikurangi Macro F1 validasi pada fold yang sama.</p>
      {belowTarget.length > 0 && <p>Macro F1 validasi tertinggi di antara kandidat yang mencapai target adalah {pct(Math.max(...belowTarget.map(row => row.metrics.f1)))}.</p>}
      <p>Referensi Eksperimen 4 memakai C {number.format(experiment.reference_C)}. Eksperimen ini berperan sebagai diagnostik generalisasi.
        {experiment.selection_status === 'REFERENCE_RETAINED' && ' Belum ada kandidat yang memenuhi syarat perbaikan terhadap referensi.'}</p>
    </>}
  </div>
}

function CandidateTable({ experiment }) {
  const { number: step, candidates, winner_id: winnerId } = experiment
  const [filter, setFilter] = useState('')
  const [page, setPage] = useState(1)
  const filterKey = { 3: 'ngram_range', 4: 'kernel' }[step]
  const displayFilter = value => formatParameter(filterKey, value.parameters[filterKey])
  const options = filterKey ? [...new Set(candidates.map(displayFilter))] : []
  const filtered = filter ? candidates.filter(row => displayFilter(row) === filter) : candidates
  const limit = 12
  const visible = filtered.slice((page - 1) * limit, page * limit)
  const keys = parameterKeys(candidates[0].parameters)
  const metrics = metricColumns[step]
  const ranked = candidates[0].rank != null
  const winner = candidates.find(row => row.id === winnerId)
  return <section className="surface-panel min-w-0 space-y-4" aria-label="Hasil eksperimen">
    <div>
      <h2 className="font-semibold">Eksperimen {step} · {titles[step - 1]}</h2>
      <p className="mt-1 text-xs text-slate-600">{experiment.artifact}</p>
    </div>
    <p className="text-sm text-slate-600">{rules[step - 1]}</p>
    <ExperimentDecision experiment={experiment} winner={winner} />
    <div className="flex flex-wrap items-center gap-3 text-sm">
      <p role="status">{number.format(filtered.length)} dari {number.format(candidates.length)} kandidat</p>
      {filterKey && <label>Filter {parameters[filterKey]} <select className="rounded border p-2"
        value={filter} onChange={e => { setFilter(e.target.value); setPage(1) }}>
        <option value="">Semua</option>{options.map(value => <option key={value}>{value}</option>)}
      </select></label>}
    </div>
    <TableWrap><table className="w-full text-left text-sm">
      <thead className="bg-slate-50"><tr>
        {ranked && <th scope="col" className="p-3">Peringkat</th>}
        {keys.map(key => <th scope="col" className="p-3" key={key}>{parameters[key]}</th>)}
        {metrics.map(key => <th scope="col" className="p-3" key={key}>{key === 'neutral' && step === 6 ? 'F1 Netral OOF' : metricLabels[key]}</th>)}
        <th scope="col" className="p-3">Keputusan</th><th scope="col" className="p-3">Rincian</th>
      </tr></thead>
      <tbody>{visible.map(row => <tr key={row.id} className={`border-t align-top ${row.selected ? 'bg-primary-50' : ''}`}>
        {ranked && <td className="p-3 tabular-nums">{row.rank}</td>}
        {keys.map(key => <td className="whitespace-nowrap p-3" key={key}>{formatParameter(key, row.parameters[key])}</td>)}
        {metrics.map(key => <td className="whitespace-nowrap p-3 tabular-nums" key={key}>{formatMetric(key, row.metrics[key])}</td>)}
        <td className="min-w-32 space-y-1 p-3 text-xs">
          {row.selected && <p className="font-semibold text-primary-800">{step === 7 ? 'Hasil diagnostik' : 'Terpilih'}</p>}
          {row.active && <p>{step === 2 ? 'Dipakai pelabelan' : 'Dipakai model'}</p>}
          {step === 7 && row.parameters.C === experiment.reference_C && <p>Referensi</p>}
          {step === 2 && row.parameters.threshold === experiment.comparison_threshold && <p>Pembanding</p>}
        </td>
        <td className="p-3"><CandidateDetails candidate={row} /></td>
      </tr>)}</tbody>
    </table></TableWrap>
    <Pagination pagination={{ page, total: filtered.length, total_pages: Math.ceil(filtered.length / limit) }} onPage={setPage} />
  </section>
}

function FinalConfiguration({ data }) {
  const sources = [
    [2, 'Pelabelan', { threshold: data.threshold }],
    [3, 'TF-IDF', data.model.tfidf], [4, 'SVM', data.model.svm],
    [5, 'Penyeimbangan kelas', data.model.imbalance], [6, 'Multiclass', data.model.multiclass],
  ]
  return <section className="surface-panel space-y-4">
    <div>
      <h2 className="font-semibold">Konfigurasi model final</h2>
      <p className="mt-1 text-sm text-slate-600">Model {data.model_version}{data.run ? ` · Run eksperimen ${data.run}` : ''}</p>
    </div>
    <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-3">
      {sources.map(([step, label, values]) => {
        const evidence = data.experiments[step - 1]
        const winner = evidence.candidates?.find(row => row.id === evidence.winner_id)
        return <div key={step} className="space-y-2 rounded-lg border p-3">
          <h3 className="font-semibold">{label}</h3>
          <dl className="space-y-1 text-sm">{parameterKeys(values).map(key =>
            <div key={key} className="flex flex-wrap justify-between gap-x-3">
              <dt className="text-slate-600">{parameters[key]}</dt><dd className="font-medium">{formatParameter(key, values[key])}</dd>
            </div>)}</dl>
          <p className="text-xs text-slate-600">{winner?.active ? 'Sesuai kandidat terpilih' : winner ? 'Parameter terkunci berbeda dari kandidat terpilih' : 'Bukti eksperimen belum tersedia'}</p>
          <Link className="text-sm text-primary-700 underline" to={experimentLink(step)}>Lihat Eksperimen {step}</Link>
        </div>
      })}
    </div>
    <div className="grid gap-3 sm:grid-cols-2">
      <div className="rounded-lg bg-primary-50 p-4">
        <h3 className="font-semibold">Validasi silang development</h3>
        <p className="mt-1 text-sm">Macro F1 <strong>{pct(data.cv.f1_macro.mean)}</strong> · Simpangan baku {pp(data.cv_std)}</p>
        <p className="mt-1 text-sm">Akurasi {pct(data.cv.accuracy.mean)}</p>
      </div>
      <div className="rounded-lg bg-primary-50 p-4">
        <h3 className="font-semibold">Evaluasi final pada holdout</h3>
        <p className="mt-1 text-sm">Macro F1 <strong>{pct(data.holdout.f1_macro)}</strong> · Akurasi {pct(data.holdout.accuracy)}</p>
        <Link to="/research" className="mt-1 inline-block text-sm text-primary-700 underline">Buka evaluasi tersimpan</Link>
      </div>
    </div>
  </section>
}

export default function ResearchModelExperiments() {
  const [params] = useSearchParams()
  const requested = Number(params.get('experiment'))
  const step = Number.isInteger(requested) && requested >= 1 && requested <= titles.length ? requested : 3
  const [data, setData] = useState(null)
  const [error, setError] = useState(null)
  useEffect(() => {
    let active = true
    api.getResearchModelExperiments()
      .then(value => { if (active) setData(value) })
      .catch(e => { if (active) setError(apiError(e)) })
    return () => { active = false }
  }, [])
  if (error) return <ErrorNotice>{error}</ErrorNotice>
  if (!data) return <Loading />
  const experiment = data.experiments[step - 1]
  return <div className="space-y-5">
    <section className="surface-panel space-y-3">
      <h2 className="font-semibold">Pengujian dan pemilihan TF-IDF &amp; SVM</h2>
      <p className="text-sm text-slate-600">{number.format(data.development_rows)} ulasan development · {data.cv_folds} fold · Seed {data.random_state}. {data.holdout_used_for_selection ? 'Holdout ikut dalam pemilihan.' : `Holdout berisi ${number.format(data.holdout_rows)} ulasan yang disisihkan untuk evaluasi final.`}</p>
      <nav aria-label="Tahap eksperimen model" className="flex flex-wrap gap-2">
        {titles.map((label, index) => <Link key={label} to={experimentLink(index + 1)}
          aria-current={step === index + 1 ? 'page' : undefined}
          className={`rounded border px-3 py-2 text-sm ${step === index + 1 ? 'bg-primary-600 text-white' : 'bg-white hover:bg-primary-50'}`}>
          {index + 1}. {label}
        </Link>)}
      </nav>
    </section>
    {experiment.error ? <ErrorNotice>{experiment.error}</ErrorNotice> : <CandidateTable key={step} experiment={experiment} />}
    <FinalConfiguration data={data} />
  </div>
}
