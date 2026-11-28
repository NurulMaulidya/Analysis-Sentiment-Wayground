import React, { useEffect, useState } from 'react'
import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import api from '../services/api'
import { apiError, percent } from '../utils/analysisUi'
import { ErrorNotice, Loading, TableWrap } from './AnalysisViews'

const pp = value => value == null ? '—' : `${(value * 100).toFixed(2)} pp`
const projections = { pca: 'PCA 2D', tsne: 't-SNE 2D' }

export default function ResearchDiagnostics() {
  const [data, setData] = useState(null)
  const [error, setError] = useState(null)
  useEffect(() => {
    let active = true
    api.getResearchDiagnostics()
      .then(value => { if (active) setData(value) })
      .catch(e => { if (active) setError(apiError(e)) })
    return () => { active = false }
  }, [])

  if (error) return <ErrorNotice>{error}</ErrorNotice>
  if (!data) return <Loading />
  return <div className="space-y-5">
    <section className="surface-panel space-y-3">
      <h2 className="font-semibold">Diagnostik model pada data development</h2>
      <div className="grid gap-3 sm:grid-cols-3">
        {[
          ['Macro F1 validasi silang', percent(data.cv_f1)],
          ['Rata-rata gap latih–validasi per fold', pp(data.gap)],
          ['Cakupan fitur TF-IDF pada OOF', percent(data.coverage)],
        ].map(([label, value]) => <div key={label} className="rounded-lg bg-primary-50 p-3">
          <p className="text-sm text-gray-700">{label}</p><p className="mt-1 text-2xl font-bold">{value}</p>
        </div>)}
      </div>
      <p className="text-sm text-gray-600">{data.cv_folds} fold · Model {data.model_version}. Gap mengukur selisih Macro F1 antara data latih dan validasi di fold yang sama.</p>
    </section>
    <section className="surface-panel space-y-4">
      <h2 className="font-semibold">Kurva belajar</h2>
      <p className="text-sm text-gray-600">Tiap titik menunjukkan perubahan F1 saat jumlah sampel latih pada fold bertambah.</p>
      <div className="h-72 min-w-0" role="img" aria-label="Kurva belajar. Nilai juga tersedia dalam tabel.">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={data.curve} margin={{ top: 10, right: 15, bottom: 12, left: 0 }}>
            <CartesianGrid strokeDasharray="4 4" vertical={false} />
            <XAxis dataKey="samples" type="number" domain={['dataMin', 'dataMax']} tickCount={6} />
            <YAxis domain={[0, 1]} tickFormatter={v => `${Math.round(v * 100)}%`} />
            <Tooltip formatter={value => percent(value)} labelFormatter={samples => `${samples} ulasan latih per fold`} />
            <Legend />
            <Line type="linear" dataKey="train" name="Macro F1 latih" stroke="#803874" strokeWidth={2} />
            <Line type="linear" dataKey="cv" name="Macro F1 validasi" stroke="#1d4ed8" strokeWidth={2} />
            <Line type="linear" dataKey="neutral" name="F1 Netral validasi" stroke="#15803d" strokeWidth={2} />
          </LineChart>
        </ResponsiveContainer>
      </div>
      <details>
        <summary className="cursor-pointer text-sm text-primary-800">Lihat nilai kurva</summary>
        <TableWrap><table className="w-full text-left text-sm">
          <thead><tr>{['Sampel latih per fold', 'Macro F1 latih', 'Macro F1 validasi', 'F1 Netral validasi'].map(label => <th key={label} scope="col" className="p-3">{label}</th>)}</tr></thead>
          <tbody>{data.curve.map(row => <tr key={row.fraction} className="border-t">
            <th scope="row" className="p-3">{row.samples}</th>{['train', 'cv', 'neutral'].map(key => <td key={key} className="p-3">{percent(row[key])}</td>)}
          </tr>)}</tbody>
        </table></TableWrap>
      </details>
    </section>
    <section className="surface-panel space-y-3">
      <h2 className="font-semibold">Perbandingan OvO dan OvR</h2>
      <TableWrap><table className="w-full text-left text-sm">
        <thead><tr>{['Strategi', 'Macro F1 validasi silang', 'Simpangan baku F1', 'F1 Netral OOF'].map(label =>
          <th key={label} scope="col" className="p-3">{label}</th>)}</tr></thead>
        <tbody>{data.strategies.map(row => <tr key={row.strategy} className="border-t">
          <th scope="row" className="p-3">{row.strategy === 'ovo' ? 'OvO' : 'OvR'}{row.strategy === data.winner && <span className="ml-2 text-xs font-normal text-primary-700">CV terbaik</span>}</th>
          <td className="p-3">{percent(row.cv_f1)}</td><td className="p-3">{pp(row.std)}</td>
          <td className="p-3">{percent(row.neutral)}</td>
        </tr>)}</tbody>
      </table></TableWrap>
    </section>
    <details className="surface-panel">
      <summary className="cursor-pointer font-semibold">Proyeksi PCA dan t-SNE</summary>
      <p className="my-3 text-sm text-gray-600">Proyeksi dua dimensi dari fitur TF-IDF data development untuk melihat sebaran kelas.</p>
      {Object.keys(data.projections).length ? <div className="grid gap-3 lg:grid-cols-2">
        {Object.entries(projections).filter(([key]) => data.projections[key]).map(([key, label]) => <figure key={key}>
          <img className="h-auto w-full rounded border" src={data.projections[key]} alt={`Sebaran kelas data development pada ${label}`} loading="lazy" />
          <figcaption className="mt-2 text-sm text-gray-600">{label}</figcaption>
        </figure>)}
      </div> : <p className="text-sm text-gray-600">Gambar proyeksi untuk model aktif belum tersedia.</p>}
    </details>
  </div>
}
