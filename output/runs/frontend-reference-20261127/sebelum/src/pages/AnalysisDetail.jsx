import React, { useState, useEffect } from 'react'
import { useParams, Link, useNavigate } from 'react-router-dom'
import {
  ArrowLeft,
  CheckCircle,
  Loader,
  FileText,
  Sparkles,
  Play,
  Trash2,
  Clock,
  TrendingUp,
  GitCompare,
  BarChart3,
  Target,
  ClipboardCheck,
  ArrowRight
} from 'lucide-react'
import apiService from '../services/api'

const AnalysisDetail = () => {
  const { id } = useParams()
  const navigate = useNavigate()
  const [analysis, setAnalysis] = useState(null)
  const [loading, setLoading] = useState(true)
  const [processing, setProcessing] = useState(null)
  const [error, setError] = useState(null)

  useEffect(() => {
    loadAnalysis()
  }, [id])

  const loadAnalysis = async () => {
    try {
      const result = await apiService.getAnalysis(id)
      if (result.success) setAnalysis(result.analysis)
    } catch (err) {
      setError('Gagal memuat analisis')
    } finally {
      setLoading(false)
    }
  }

  const runPipeline = async () => {
    setProcessing('all')
    setError(null)
    try {
      await apiService.deduplicate(id)
      await apiService.preprocess(id)
      await apiService.predict(id)
      await apiService.detectAspects(id)
      if (analysis?.has_actual_labels) await apiService.evaluate(id)
      await loadAnalysis()
    } catch (err) {
      setError('Pipeline gagal')
    } finally {
      setProcessing(null)
    }
  }

  const handleDelete = async () => {
    if (!confirm('Yakin menghapus analisis ini?')) return
    try {
      await apiService.deleteAnalysis(id)
      navigate('/')
    } catch (err) {
      setError('Gagal menghapus')
    }
  }

  if (loading) {
    return (
      <div className="flex items-center justify-center h-64">
        <Loader className="h-8 w-8 animate-spin text-blue-600" />
      </div>
    )
  }

  if (!analysis) {
    return (
      <div className="text-center py-12">
        <p className="text-gray-500">Analisis tidak ditemukan</p>
        <Link to="/" className="text-blue-600 hover:underline">Kembali</Link>
      </div>
    )
  }

  const workflow = [
    { step: 1, name: 'Data Awal', icon: FileText, done: true },
    { step: 2, name: 'Dedup', icon: analysis.dedup_count > 0 ? CheckCircle : FileText, done: analysis.dedup_count >= 0 },
    { step: 3, name: 'Preprocess', icon: Sparkles, done: ['preprocessed', 'predicted', 'completed'].includes(analysis.status) },
    { step: 4, name: 'Prediksi', icon: TrendingUp, done: ['predicted', 'completed'].includes(analysis.status) },
    { step: 5, name: 'Selesai', icon: CheckCircle, done: analysis.status === 'completed' }
  ]

  const isPredicted = ['predicted', 'completed'].includes(analysis.status)
  const canRun = !['predicted', 'completed'].includes(analysis.status)

  return (
    <div className="space-y-4">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-3">
          <Link to="/" className="p-1.5 hover:bg-gray-100 rounded-lg">
            <ArrowLeft className="h-5 w-5 text-gray-600" />
          </Link>
          <div>
            <h1 className="text-lg font-bold text-gray-900">{analysis.name}</h1>
            <p className="text-xs text-gray-500">{analysis.filename}</p>
          </div>
        </div>
        <button onClick={handleDelete} className="p-1.5 text-red-600 hover:bg-red-50 rounded-lg" title="Hapus">
          <Trash2 className="h-5 w-5" />
        </button>
      </div>

      {/* Error */}
      {error && (
        <div className="p-3 bg-red-50 border border-red-200 rounded-lg text-red-700 text-sm">{error}</div>
      )}

      {/* Info Bar */}
      <div className="bg-white rounded-lg border border-gray-200 p-3">
        <div className="grid grid-cols-4 gap-4 text-center">
          <div>
            <p className="text-lg font-bold text-gray-900">{analysis.original_count}</p>
            <p className="text-xs text-gray-500">Total</p>
          </div>
          <div>
            <p className="text-lg font-bold text-orange-600">{analysis.dedup_count}</p>
            <p className="text-xs text-gray-500">Duplikat</p>
          </div>
          <div>
            <p className="text-lg font-bold text-green-600">{analysis.after_dedup_count}</p>
            <p className="text-xs text-gray-500">Bersih</p>
          </div>
          <div>
            <p className={`text-lg font-bold ${analysis.has_actual_labels ? 'text-purple-600' : 'text-gray-400'}`}>
              {analysis.has_actual_labels ? '✓ Ada' : '✗ Tidak'}
            </p>
            <p className="text-xs text-gray-500">Label</p>
          </div>
        </div>
      </div>

      {/* Workflow */}
      <div className="bg-slate-800 rounded-xl p-4 text-white">
        <h2 className="text-sm font-semibold mb-3 flex items-center gap-2">
          <Clock className="h-4 w-4" />
          Alur Analisis
        </h2>
        <div className="flex items-center justify-between">
          {workflow.map((item, idx) => {
            const Icon = item.icon
            return (
              <React.Fragment key={item.step}>
                <div className="flex flex-col items-center">
                  <div className={`w-10 h-10 rounded-full flex items-center justify-center ${
                    item.done ? 'bg-green-500' : 'bg-white/20'
                  }`}>
                    {item.done ? (
                      <CheckCircle className="h-5 w-5" />
                    ) : (
                      <span className="text-sm font-medium">{item.step}</span>
                    )}
                  </div>
                  <p className="text-xs mt-1">{item.name}</p>
                </div>
                {idx < workflow.length - 1 && (
                  <div className={`flex-1 h-0.5 mx-2 ${workflow[idx + 1].done ? 'bg-green-500' : 'bg-white/20'}`} />
                )}
              </React.Fragment>
            )
          })}
        </div>
      </div>

      {/* Run Pipeline Button */}
      {canRun && (
        <div className="bg-blue-600 rounded-xl p-4 text-white flex items-center justify-between">
          <div>
            <h3 className="font-semibold">Jalankan Analisis Lengkap</h3>
            <p className="text-blue-100 text-sm">Dedup → Preprocess → Prediksi → Aspek</p>
          </div>
          <button
            onClick={runPipeline}
            disabled={processing !== null}
            className="flex items-center gap-2 px-4 py-2 bg-white text-blue-600 rounded-lg hover:bg-blue-50 font-medium disabled:opacity-50 text-sm"
          >
            {processing ? (
              <>
                <Loader className="h-4 w-4 animate-spin" />
                Memproses...
              </>
            ) : (
              <>
                <Play className="h-4 w-4" />
                Mulai
              </>
            )}
          </button>
        </div>
      )}

      {/* Quick Actions */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
        <Link
          to={`/analysis/${id}/pipeline/preprocessing`}
          className="bg-white rounded-lg border border-gray-200 p-3 hover:border-purple-300 transition-colors"
        >
          <div className="flex items-center gap-2">
            <div className="p-2 bg-purple-100 rounded">
              <Sparkles className="h-4 w-4 text-purple-600" />
            </div>
            <div>
              <p className="text-sm font-medium text-gray-900">Preprocessing</p>
              <p className="text-xs text-gray-500">7 tahap</p>
            </div>
          </div>
        </Link>

        <Link
          to={`/analysis/${id}/results/predictions`}
          className="bg-white rounded-lg border border-gray-200 p-3 hover:border-green-300 transition-colors"
        >
          <div className="flex items-center gap-2">
            <div className="p-2 bg-green-100 rounded">
              <BarChart3 className="h-4 w-4 text-green-600" />
            </div>
            <div>
              <p className="text-sm font-medium text-gray-900">Prediksi</p>
              <p className="text-xs text-gray-500">Hasil</p>
            </div>
          </div>
        </Link>

        <Link
          to={`/analysis/${id}/results/aspects`}
          className="bg-white rounded-lg border border-gray-200 p-3 hover:border-blue-300 transition-colors"
        >
          <div className="flex items-center gap-2">
            <div className="p-2 bg-blue-100 rounded">
              <Target className="h-4 w-4 text-blue-600" />
            </div>
            <div>
              <p className="text-sm font-medium text-gray-900">Aspek</p>
              <p className="text-xs text-gray-500">Deteksi</p>
            </div>
          </div>
        </Link>

        {analysis.has_actual_labels && (
          <Link
            to={`/analysis/${id}/results/evaluation`}
            className="bg-white rounded-lg border border-gray-200 p-3 hover:border-orange-300 transition-colors"
          >
            <div className="flex items-center gap-2">
              <div className="p-2 bg-orange-100 rounded">
                <ClipboardCheck className="h-4 w-4 text-orange-600" />
              </div>
              <div>
                <p className="text-sm font-medium text-gray-900">Evaluasi</p>
                <p className="text-xs text-gray-500">Akurasi</p>
              </div>
            </div>
          </Link>
        )}
      </div>

      {/* Quick Predict */}
      <div className="bg-white rounded-lg border border-gray-200 p-3">
        <div className="flex items-center justify-between">
          <div>
            <p className="text-sm font-medium text-gray-900">Coba Prediksi Cepat</p>
            <p className="text-xs text-gray-500">Analisis satu review</p>
          </div>
          <Link to="/predict-new" className="px-3 py-1.5 bg-blue-600 text-white rounded-lg hover:bg-blue-700 text-xs font-medium">
            Prediksi Baru
          </Link>
        </div>
      </div>
    </div>
  )
}

export default AnalysisDetail
