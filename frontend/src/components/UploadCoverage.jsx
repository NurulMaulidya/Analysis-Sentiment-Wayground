import React from 'react'

const count = value => value == null ? 'Belum tersedia' : value.toLocaleString('id-ID')

export default function UploadCoverage({ analysis }) {
  const flow = analysis.flow
  const stages = [
    ['Diunggah', flow.uploaded],
    ['Lolos seleksi awal', analysis.dedup_ready ? flow.after_dedup : null],
    ['Diprediksi SVM', flow.prediction_run ? flow.predicted : null],
    ['Dapat dievaluasi', flow.prediction_run ? flow.evaluable : null],
  ]
  const excluded = [
    ['Teks awal kosong', flow.empty_source],
    ['Ulasan duplikat', analysis.dedup_ready ? flow.duplicates : null],
    ['Kosong setelah preprocessing', analysis.preprocessing_ready ? flow.empty_processed : null],
    ['Tanpa fitur TF-IDF yang dikenal', flow.zero_vectors],
    ['Prediksi tanpa label aktual yang valid', flow.prediction_run ? flow.predicted_without_label : null],
  ]

  return <section className="surface-panel space-y-4" aria-label="Cakupan unggahan">
    <h2 className="font-semibold">Cakupan unggahan</h2>
    <ol className="grid grid-cols-2 gap-3 lg:grid-cols-4">
      {stages.map(([name, value]) => <li key={name} className="space-y-2 rounded-lg bg-primary-50 p-3">
        <p className="text-xs font-medium text-primary-900">{name}</p>
        <p className={value == null ? 'text-sm text-gray-600' : 'text-2xl font-bold tabular-nums'}>{count(value)}</p>
        {value != null && flow.uploaded > 0 && <progress className="h-2 w-full accent-primary-600"
          aria-label={name + ' dari semua baris unggahan'} max={flow.uploaded} value={value} />}
      </li>)}
    </ol>
    <p className="text-sm text-gray-600">Seleksi awal mencakup teks kosong dan duplikat. Evaluasi memakai ulasan yang memiliki prediksi dan label aktual yang valid.</p>
    <dl className="grid gap-x-5 gap-y-2 text-sm md:grid-cols-2">
      {excluded.map(([name, value]) => <div key={name} className="flex justify-between gap-2 border-b pb-2">
        <dt className="text-gray-600">{name}</dt><dd className="whitespace-nowrap font-medium tabular-nums">{count(value)}</dd>
      </div>)}
    </dl>
  </section>
}
