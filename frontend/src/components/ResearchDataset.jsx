import React, { useEffect, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import api from '../services/api'
import { apiError, CLASSES, LABELS } from '../utils/analysisUi'
import { Badge, ErrorNotice, Loading, Pagination, TableWrap } from './AnalysisViews'

const number = new Intl.NumberFormat('id-ID')
const percentage = new Intl.NumberFormat('id-ID', {
  style: 'percent', minimumFractionDigits: 1, maximumFractionDigits: 1,
})
const date = new Intl.DateTimeFormat('id-ID', {
  year: 'numeric', month: 'long', day: 'numeric', timeZone: 'Asia/Jakarta',
})
const formatDate = value => date.format(new Date(value + 'T00:00:00+07:00'))
const titles = {
  raw: 'Ulasan terkumpul', indonesian: 'Lolos filter bahasa', period: 'Dalam periode penelitian',
  scraped: 'Lolos seleksi scraping', preprocessing: 'Hasil preprocessing', cleaned: 'Lolos cleaning',
  lexicon: 'Label otomatis', canonical: 'Dataset final', development: 'Development', holdout: 'Holdout',
}
const groups = [
  ['Scraping', ['raw', 'indonesian', 'period', 'scraped']],
  ['Preprocessing', ['preprocessing', 'cleaned']],
  ['Pelabelan', ['lexicon', 'canonical']],
  ['Split dataset final', ['development', 'holdout']],
]
const processedStages = ['preprocessing', 'cleaned', 'lexicon', 'canonical', 'development', 'holdout']
const finalStages = ['canonical', 'development', 'holdout']
const statusLabels = {
  KEEP_FINAL: 'Lolos scraping', DROP_INVALID_RATING: 'Rating tidak valid', DROP_LANGUAGE: 'Tidak lolos filter bahasa',
  DROP_PERIOD: 'Di luar periode', DROP_EMPTY_CONTENT: 'Teks awal kosong', DROP_DUPLICATE_CONTENT: 'Duplikat teks mentah',
  KEEP_CLEANED: 'Lolos cleaning', DROP_EMPTY_AFTER_PREPROCESSING: 'Kosong setelah preprocessing',
  DROP_DUPLICATE_PROCESSED_TEXT: 'Duplikat hasil preprocessing',
}
const preprocessingSteps = {
  '1_cleaning': 'Cleaning teks', '2_case_folding': 'Case folding', '3_tokenizing': 'Tokenisasi',
  '4_normalization': 'Normalisasi', '5_negation': 'Penanganan negasi', '6_stopwords': 'Stopword removal',
  '7_stemming': 'Stemming',
}

export const researchDatasetLink = stage => `/research?tab=dataset&stage=${stage}`

function SummaryTable({ caption, rows, columns }) {
  return <TableWrap><table className="w-full text-left text-sm">
    <caption className="p-3 text-left font-semibold">{caption}</caption>
    <thead className="bg-gray-50"><tr><th scope="col" className="p-3">Tahap</th>
      {columns.map(([key, title]) => <th key={key} scope="col" className="p-3 text-right">{title}</th>)}
    </tr></thead>
    <tbody>{rows.map(row => <tr key={row.key} className="border-t">
      <th scope="row" className="p-3 font-normal">{preprocessingSteps[row.key] || row.key}</th>
      {columns.map(([key]) => <td key={key} className="p-3 text-right tabular-nums">{number.format(row[key])}</td>)}
    </tr>)}</tbody>
  </table></TableWrap>
}

function DatasetRows({ data, stage }) {
  const processed = processedStages.includes(stage)
  const labeled = stage === 'lexicon' || finalStages.includes(stage)
  const audit = stage === 'raw' || stage === 'preprocessing'
  const columns = ['Tanggal dan ID ulasan', 'Rating', 'Ulasan asli', ...(processed ? ['Hasil preprocessing'] : []),
    ...(labeled ? [stage === 'lexicon' ? 'Label leksikon' : 'Label rujukan'] : []), ...(audit ? ['Hasil seleksi'] : [])]
  return <TableWrap><table className="w-full text-left text-sm">
    <thead className="bg-gray-50"><tr>{columns.map(label => <th key={label} scope="col" className="p-3">{label}</th>)}</tr></thead>
    <tbody>{data.map(row => <tr key={row.index} className="border-t align-top">
      <td className="min-w-44 p-3"><div>{row.date || '—'}</div>
        {row.review_id && <div className="mt-1 break-all text-xs text-slate-600">{row.review_id}</div>}
        {['development', 'holdout'].includes(stage) && <div className="mt-1 text-xs text-slate-600">Indeks dataset {row.index}</div>}
      </td>
      <td className="p-3">{row.rating || '—'}</td>
      <td className="min-w-52 whitespace-pre-wrap break-words p-3">{row.original || <span className="text-slate-500">Teks kosong</span>}</td>
      {processed && <td className="min-w-44 whitespace-pre-wrap break-words p-3">{row.processed || <span className="text-slate-500">Teks kosong</span>}</td>}
      {labeled && <td className="min-w-32 p-3">
        <Badge value={row.sentiment} />
        {stage !== 'lexicon' && <div className="mt-1 text-xs text-slate-600">
          {row.label_source?.toLowerCase() === 'expert' ? 'Pakar' : 'Leksikon'}
          {row.lexicon_label && row.lexicon_label !== row.sentiment && <div className="mt-1">Label otomatis {LABELS[row.lexicon_label]}</div>}
        </div>}
      </td>}
      {audit && <td className="min-w-40 p-3"><div className="font-medium">{statusLabels[row.status] || row.status}</div>
        <div className="mt-1 text-xs text-slate-600">{row.reason}</div>
      </td>}
    </tr>)}
    {!data.length && <tr><td colSpan={columns.length} className="p-4 text-slate-600">Tidak ada ulasan yang cocok dengan filter.</td></tr>}
    </tbody>
  </table></TableWrap>
}

function SplitSummary({ overview }) {
  const total = overview.stages.canonical.count
  const { random_state, stratify, test_size } = overview.split
  return <section className="surface-panel space-y-3">
    <h2 className="font-semibold">Distribusi Development dan Holdout</h2>
    <p className="text-sm text-slate-600">
      Target split {percentage.format(1 - test_size)} development dan {percentage.format(test_size)} holdout.
      {' '}{stratify && 'Split terstratifikasi berdasarkan label final. '}Seed {random_state}.
      {' '}Development dipakai untuk pelatihan dan validasi silang. Holdout dipakai untuk evaluasi model final.
    </p>
    <TableWrap><table className="w-full text-left text-sm">
      <thead className="bg-gray-50"><tr>{['Dataset', 'Jumlah ulasan', ...CLASSES.map(key => LABELS[key]), 'Label pakar'].map(label =>
        <th key={label} scope="col" className="p-3">{label}</th>)}</tr></thead>
      <tbody>{finalStages.map(stage => {
        const row = overview.stages[stage]
        return <tr key={stage} className="border-t">
          <th scope="row" className="p-3"><Link className="text-primary-700 underline" to={researchDatasetLink(stage)}>{titles[stage]}</Link></th>
          <td className="p-3">{number.format(row.count)} <span className="whitespace-nowrap text-xs text-slate-500">({percentage.format(row.count / total)})</span></td>
          {CLASSES.map(label => <td className="p-3" key={label}>{number.format(row.sentiment[label])}</td>)}
          <td className="p-3">{number.format(row.expert)}</td>
        </tr>
      })}</tbody>
    </table></TableWrap>
    <p className="text-sm text-slate-600">Analisis aspek menggunakan dataset final yang sama. Satu ulasan bisa muncul pada beberapa aspek. <Link className="text-primary-700 underline" to="/research?tab=aspects">Lihat data per aspek</Link></p>
  </section>
}

export default function ResearchDataset() {
  const [params, setParams] = useSearchParams()
  const requestedStage = params.get('stage')
  const stage = Object.hasOwn(titles, requestedStage) ? requestedStage : 'raw'
  const search = params.get('search') || ''
  const sentiment = params.get('sentiment') || ''
  const status = params.get('status') || ''
  const page = Math.max(1, Number.parseInt(params.get('page'), 10) || 1)
  const [draft, setDraft] = useState(search)
  const [overview, setOverview] = useState(null)
  const [result, setResult] = useState(null)
  const query = params.toString()

  useEffect(() => {
    let active = true
    api.getResearchDataset()
      .then(data => { if (active) setOverview({ data }) })
      .catch(e => { if (active) setOverview({ error: apiError(e) }) })
    return () => { active = false }
  }, [])
  useEffect(() => setDraft(search), [stage, search])
  useEffect(() => {
    let active = true
    api.getResearchDatasetStage(stage, { search, sentiment, status, page })
      .then(data => { if (active) setResult({ query, stage, data }) })
      .catch(e => { if (active) setResult({ query, error: apiError(e) }) })
    return () => { active = false }
  }, [stage, search, sentiment, status, page, query])

  const update = (key, value) => {
    const next = new URLSearchParams(params)
    if (key !== 'page') next.delete('page')
    if (value) next.set(key, value)
    else next.delete(key)
    setParams(next)
  }
  const current = result?.query === query ? result : null
  const data = overview?.data
  const statusOptions = result?.stage === stage ? result.data?.statuses ?? [] : []
  const selectionColumns = [['masuk', 'Masuk'], ['dikeluarkan', 'Dikeluarkan'], ['tersisa', 'Tersisa']]

  return <div className="space-y-5">
    {overview?.error && <ErrorNotice>{overview.error}</ErrorNotice>}
    <section className="surface-panel space-y-4">
      <div>
        <h2 className="font-semibold">Alur dataset penelitian</h2>
        {data && <p className="mt-1 text-sm text-slate-600">Periode penelitian {formatDate(data.period.start)} hingga {formatDate(data.period.end_inclusive)} WIB.</p>}
      </div>
      <nav aria-label="Tahap dataset penelitian" className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        {groups.map(([name, stages]) => <div key={name} className="space-y-2 rounded-lg border p-3">
          <h3 className="text-sm font-semibold">{name}</h3>
          {stages.map(key => <Link key={key} to={researchDatasetLink(key)} aria-current={stage === key ? 'page' : undefined}
            className={`flex flex-wrap items-center justify-between gap-x-2 rounded px-2 py-2 text-sm hover:bg-primary-100 ${stage === key ? 'bg-primary-100 font-semibold text-primary-900' : 'bg-slate-50'}`}>
            <span>{titles[key]}</span>
            {data && <span className="font-semibold tabular-nums">{number.format(data.stages[key].count)}</span>}
          </Link>)}
        </div>)}
      </nav>
    </section>
    <section className="surface-panel min-w-0 space-y-4" aria-label="Tabel dataset penelitian">
      <div>
        <h2 className="font-semibold">{titles[stage]}</h2>
        {data && <p className="mt-1 break-all text-xs text-slate-600">{data.stages[stage].file}</p>}
      </div>
      <div className="flex flex-wrap items-center gap-3">
        <form className="flex flex-wrap gap-2" onSubmit={e => { e.preventDefault(); update('search', draft.trim()) }}>
          <input aria-label="Cari teks atau ID ulasan" className="rounded border p-2 text-sm" placeholder="Cari teks atau ID ulasan…" value={draft} onChange={e => setDraft(e.target.value)} />
          <button className="rounded border px-3 py-2 text-sm">Cari</button>
        </form>
        {(stage === 'raw' || stage === 'preprocessing') && <label className="text-sm">Status seleksi <select className="rounded border p-2" value={status} onChange={e => update('status', e.target.value)}>
          <option value="">Semua</option>{statusOptions.map(key => <option key={key} value={key}>{statusLabels[key] || key}</option>)}
        </select></label>}
        {(stage === 'lexicon' || finalStages.includes(stage)) && <label className="text-sm">Sentimen <select className="rounded border p-2" value={sentiment} onChange={e => update('sentiment', e.target.value)}>
          <option value="">Semua</option>{CLASSES.map(key => <option key={key} value={key}>{LABELS[key]}</option>)}
        </select></label>}
        {(search || status || sentiment) && <Link className="text-sm text-primary-700 underline" to={researchDatasetLink(stage)}>Reset filter</Link>}
      </div>
      {!current ? <Loading /> : current.error ? <ErrorNotice>{current.error}</ErrorNotice> : <>
        <p role="status" className="text-sm text-slate-600">{number.format(current.data.pagination.total)} ulasan sesuai filter</p>
        <DatasetRows data={current.data.data} stage={stage} />
        <Pagination pagination={current.data.pagination} onPage={next => update('page', next)} />
      </>}
    </section>
    {data && <>
      <SplitSummary overview={data} />
      <details className="surface-panel space-y-4">
        <summary className="cursor-pointer font-semibold">Rincian seleksi dan preprocessing</summary>
        <SummaryTable caption="Seleksi scraping" rows={data.scraping_selection} columns={selectionColumns} />
        <SummaryTable caption={`Preprocessing ${data.preprocessing_version}`} rows={data.preprocessing}
          columns={[[ 'masuk', 'Teks masuk'], ['teks_berubah', 'Teks berubah'], ['menjadi_kosong', 'Menjadi kosong'], ['tersisa', 'Teks tersisa']]} />
        <SummaryTable caption="Cleaning setelah preprocessing" rows={data.cleaning_selection} columns={selectionColumns} />
      </details>
    </>}
  </div>
}
