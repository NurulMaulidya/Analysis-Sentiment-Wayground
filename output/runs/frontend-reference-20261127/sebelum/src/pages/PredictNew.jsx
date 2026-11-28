import React, { useState } from 'react'
import { Send, Sparkles, CheckCircle, Loader, RotateCcw } from 'lucide-react'
import apiService from '../services/api'

const PredictNew = () => {
  const [text, setText] = useState('')
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState(null)
  const [error, setError] = useState(null)

  const handleSubmit = async (e) => {
    e.preventDefault()
    if (!text.trim()) { setError('Masukkan teks review'); return }

    setLoading(true)
    setError(null)

    try {
      const response = await apiService.predictSingle(text)
      if (response.success) setResult(response)
      else setError(response.error || 'Prediksi gagal')
    } catch (err) {
      setError(err.response?.data?.error || 'Gagal')
    } finally {
      setLoading(false)
    }
  }

  const handleReset = () => { setText(''); setResult(null); setError(null) }

  const getSentimentConfig = (sentiment) => {
    const configs = {
      positif: { emoji: '😊', bg: 'bg-green-100', border: 'border-green-300', text: 'text-green-800' },
      netral: { emoji: '😐', bg: 'bg-blue-100', border: 'border-blue-300', text: 'text-blue-800' },
      negatif: { emoji: '😞', bg: 'bg-red-100', border: 'border-red-300', text: 'text-red-800' }
    }
    return configs[sentiment] || configs.netral
  }

  const stages = [
    { key: 'cleaning', name: 'Clean', desc: 'URL, emoji, angka' },
    { key: 'case_folding', name: 'Case', desc: 'Huruf kecil' },
    { key: 'tokenizing', name: 'Token', desc: 'Pecah kata' },
    { key: 'normalization', name: 'Norm', desc: 'Singkatan' },
    { key: 'negation', name: 'Neg', desc: 'tidak_bagus' },
    { key: 'stopwords', name: 'Stop', desc: 'Hapus umum' },
    { key: 'stemming', name: 'Stem', desc: 'Akar kata' },
    { key: 'final', name: 'Final', desc: 'Siap' }
  ]

  return (
    <div className="max-w-4xl mx-auto space-y-4">
      {/* Header */}
      <div className="text-center">
        <h1 className="text-xl font-bold text-gray-900">Prediksi Cepat</h1>
        <p className="text-sm text-gray-500">Masukkan satu review untuk dianalisis</p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {/* Input */}
        <div className="space-y-3">
          <div className="bg-white rounded-lg border border-gray-200 p-4">
            <textarea
              value={text}
              onChange={(e) => setText(e.target.value)}
              placeholder="Ketik review di sini..."
              rows={4}
              className="w-full p-3 border border-gray-300 rounded-lg focus:ring-2 focus:ring-blue-500 focus:border-blue-500 resize-none text-sm"
            />
            {error && <div className="mt-2 p-2 bg-red-50 border border-red-200 rounded text-red-700 text-xs">{error}</div>}
            <div className="mt-3 flex gap-2">
              <button onClick={handleSubmit} disabled={loading || !text.trim()} className="flex-1 flex items-center justify-center gap-2 px-3 py-2 bg-blue-600 text-white rounded-lg hover:bg-blue-700 disabled:opacity-50 text-sm font-medium">
                {loading ? <><Loader className="h-4 w-4 animate-spin" /> Proses...</> : <><Send className="h-4 w-4" /> Analisis</>}
              </button>
              {result && (
                <button onClick={handleReset} className="px-3 py-2 border border-gray-300 rounded-lg hover:bg-gray-50">
                  <RotateCcw className="h-4 w-4 text-gray-600" />
                </button>
              )}
            </div>
          </div>

          {/* Quick Examples */}
          <div className="bg-gray-50 rounded-lg p-3">
            <p className="text-xs font-medium text-gray-700 mb-2">Contoh:</p>
            <div className="flex flex-wrap gap-1">
              <button onClick={() => setText('Aplikasi ini sangat bagus dan membantu!')} className="px-2 py-1 bg-green-100 text-green-800 rounded text-xs hover:bg-green-200">😊 Positif</button>
              <button onClick={() => setText('Aplikasi ini biasa saja')} className="px-2 py-1 bg-blue-100 text-blue-800 rounded text-xs hover:bg-blue-200">😐 Netral</button>
              <button onClick={() => setText('Aplikasi ini sangat buruk, error mulu!')} className="px-2 py-1 bg-red-100 text-red-800 rounded text-xs hover:bg-red-200">😞 Negatif</button>
            </div>
          </div>
        </div>

        {/* Results */}
        <div className="space-y-3">
          {result ? (
            <>
              {/* Prediction */}
              <div className="bg-white rounded-lg border border-gray-200 p-4 text-center">
                {(() => {
                  if (!result.predicted_label) {
                    return <p className="text-sm font-medium text-gray-700">{
                      result.prediction_status === 'empty_after_preprocessing'
                        ? 'Teks kosong setelah preprocessing'
                        : 'Kosakata ulasan belum dikenali model'
                    }</p>
                  }
                  const config = getSentimentConfig(result.predicted_label)
                  return (
                    <div className={`inline-block px-6 py-3 rounded-xl text-xl font-bold border-2 ${config.bg} ${config.border} ${config.text}`}>
                      {config.emoji} {result.predicted_label.toUpperCase()}
                    </div>
                  )
                })()}
                <p className="text-xs text-gray-500 mt-2 flex items-center justify-center gap-1">
                  <Sparkles className="h-3 w-3" /> SVM Linear
                </p>
              </div>

              {/* Aspects */}
              {result.detected_aspects?.length > 0 && (
                <div className="bg-white rounded-lg border border-gray-200 p-3">
                  <p className="text-xs font-medium text-gray-700 mb-2">Aspek:</p>
                  <div className="flex flex-wrap gap-1">
                    {result.detected_aspects.map((a) => (
                      <span key={a} className="px-2 py-0.5 bg-purple-100 text-purple-800 rounded text-xs">{a}</span>
                    ))}
                  </div>
                </div>
              )}

              {/* Preprocessing */}
              <div className="bg-white rounded-lg border border-gray-200 p-3">
                <p className="text-xs font-medium text-gray-700 mb-2">Preprocessing:</p>
                <div className="space-y-1.5">
                  <div className="p-2 bg-gray-50 rounded text-xs">
                    <span className="text-gray-500">ORI: </span>
                    <span className="text-gray-700 truncate block">{result.original}</span>
                  </div>
                  <div className="p-2 bg-green-50 rounded text-xs">
                    <span className="text-green-600 font-medium">FIN: </span>
                    <span className="text-green-800">{result.preprocessing_steps?.final || '-'}</span>
                  </div>
                </div>
              </div>
            </>
          ) : (
            <div className="bg-white rounded-lg border border-gray-200 p-8 text-center">
              <Sparkles className="h-8 w-8 text-gray-300 mx-auto mb-2" />
              <p className="text-sm text-gray-500">Hasil akan muncul di sini</p>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}

export default PredictNew
