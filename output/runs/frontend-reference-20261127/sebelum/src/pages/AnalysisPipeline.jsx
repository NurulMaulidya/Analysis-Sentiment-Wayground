import React, { useState, useEffect } from 'react'
import { useParams, Link } from 'react-router-dom'
import { ArrowLeft, CheckCircle, Loader, Sparkles, GitCompare, ArrowRight } from 'lucide-react'
import apiService from '../services/api'

const AnalysisPipeline = () => {
  const { id, stage } = useParams()
  const [analysis, setAnalysis] = useState(null)
  const [loading, setLoading] = useState(true)
  const [processing, setProcessing] = useState(null)

  useEffect(() => { loadAnalysis() }, [id])

  const loadAnalysis = async () => {
    try {
      const result = await apiService.getAnalysis(id)
      if (result.success) setAnalysis(result.analysis)
    } catch (err) { console.error(err) }
    finally { setLoading(false) }
  }

  const runStep = async () => {
    setProcessing(true)
    try {
      await apiService.preprocess(id)
      await loadAnalysis()
    } catch (err) { console.error(err) }
    finally { setProcessing(false) }
  }

  if (loading) {
    return <div className="flex items-center justify-center h-64"><Loader className="h-8 w-8 animate-spin text-blue-600" /></div>
  }

  if (!analysis) {
    return <div className="text-center py-12"><p className="text-gray-500">Analisis tidak ditemukan</p></div>
  }

  const isDone = ['preprocessed', 'predicted', 'completed'].includes(analysis.status)
  const canRun = ['deduplicated', 'uploaded'].includes(analysis.status)

  return (
    <div className="space-y-4">
      {/* Header */}
      <div className="flex items-center gap-3">
        <Link to={`/analysis/${id}`} className="p-1.5 hover:bg-gray-100 rounded-lg">
          <ArrowLeft className="h-5 w-5 text-gray-600" />
        </Link>
        <div>
          <h1 className="text-lg font-bold text-gray-900">Pipeline</h1>
          <p className="text-xs text-gray-500">{analysis.name}</p>
        </div>
      </div>

      {/* Cards */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
        {/* Preprocessing */}
        <div className={`bg-white rounded-lg border-2 p-4 ${isDone ? 'border-green-200 bg-green-50' : 'border-gray-200'}`}>
          <div className="flex items-center justify-between mb-2">
            <div className="flex items-center gap-2">
              <div className={`p-1.5 rounded ${isDone ? 'bg-green-100' : 'bg-purple-100'}`}>
                <Sparkles className={`h-5 w-5 ${isDone ? 'text-green-600' : 'text-purple-600'}`} />
              </div>
              <h3 className="font-semibold text-gray-900">Preprocessing</h3>
            </div>
            {isDone && <CheckCircle className="h-5 w-5 text-green-500" />}
          </div>
          <p className="text-sm text-gray-500 mb-3">7 tahap preprocessing teks</p>
          {isDone && (
            <Link to={`/analysis/${id}/pipeline/preprocessing/cleaning`} className="block text-center py-2 bg-green-600 text-white rounded-lg hover:bg-green-700 text-sm font-medium">
              Lihat Detail
            </Link>
          )}
        </div>

        {/* Compare */}
        <div className={`bg-white rounded-lg border-2 p-4 ${isDone ? 'border-blue-200 hover:border-blue-400 cursor-pointer' : 'border-gray-200 opacity-50'}`}>
          {isDone ? (
            <Link to={`/analysis/${id}/pipeline/compare`} className="block">
              <div className="flex items-center justify-between mb-2">
                <div className="flex items-center gap-2">
                  <div className="p-1.5 bg-blue-100 rounded">
                    <GitCompare className="h-5 w-5 text-blue-600" />
                  </div>
                  <h3 className="font-semibold text-gray-900">Bandingkan</h3>
                </div>
                <ArrowRight className="h-4 w-4 text-gray-400" />
              </div>
              <p className="text-sm text-gray-500">Lihat semua tahapan</p>
            </Link>
          ) : (
            <div className="flex items-center justify-between mb-2">
              <div className="flex items-center gap-2">
                <div className="p-1.5 bg-gray-100 rounded">
                  <GitCompare className="h-5 w-5 text-gray-400" />
                </div>
                <h3 className="font-semibold text-gray-400">Bandingkan</h3>
              </div>
            </div>
          )}
          {!isDone && <p className="text-sm text-gray-400">Jalankan preprocessing dulu</p>}
        </div>
      </div>

      {/* Run Button */}
      {canRun && (
        <div className="bg-blue-600 rounded-xl p-4 flex items-center justify-between">
          <div>
            <h3 className="font-semibold text-white">Jalankan Preprocessing</h3>
            <p className="text-blue-100 text-sm">Bersihkan teks untuk prediksi</p>
          </div>
          <button onClick={runStep} disabled={processing} className="flex items-center gap-2 px-4 py-2 bg-white text-blue-600 rounded-lg hover:bg-blue-50 font-medium text-sm disabled:opacity-50">
            {processing ? <><Loader className="h-4 w-4 animate-spin" /> Memproses...</> : <><Sparkles className="h-4 w-4" /> Jalankan</>}
          </button>
        </div>
      )}
    </div>
  )
}

export default AnalysisPipeline
