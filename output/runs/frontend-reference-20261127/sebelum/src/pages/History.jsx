import React, { useState, useEffect } from 'react'
import { Link } from 'react-router-dom'
import { Clock, Trash2, FileText, CheckCircle, ArrowRight, Loader, Upload, BarChart3 } from 'lucide-react'
import apiService from '../services/api'

const History = () => {
  const [analyses, setAnalyses] = useState([])
  const [loading, setLoading] = useState(true)

  useEffect(() => { loadAnalyses() }, [])

  const loadAnalyses = async () => {
    try {
      const result = await apiService.getAnalyses()
      if (result.success) setAnalyses(result.analyses)
    } catch (err) { console.error(err) }
    finally { setLoading(false) }
  }

  const handleDelete = async (id, e) => {
    e.preventDefault()
    if (!confirm('Yakin hapus?')) return
    try {
      await apiService.deleteAnalysis(id)
      setAnalyses(prev => prev.filter(a => a.id !== id))
    } catch (err) { console.error(err) }
  }

  const getStatusConfig = (status) => {
    const configs = {
      completed: { color: 'bg-green-100 text-green-700', icon: CheckCircle, label: 'Selesai' },
      predicted: { color: 'bg-blue-100 text-blue-700', icon: BarChart3, label: 'Diprediksi' },
      preprocessed: { color: 'bg-yellow-100 text-yellow-700', icon: Clock, label: 'Preprocessed' },
      deduplicated: { color: 'bg-orange-100 text-orange-700', icon: Clock, label: 'Dedup' },
      uploaded: { color: 'bg-gray-100 text-gray-700', icon: Clock, label: 'Baru' }
    }
    return configs[status] || configs.uploaded
  }

  const formatDate = (dateStr) => {
    if (!dateStr) return '-'
    return new Date(dateStr).toLocaleDateString('id-ID', { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' })
  }

  if (loading) {
    return <div className="flex items-center justify-center h-64"><Loader className="h-8 w-8 animate-spin text-blue-600" /></div>
  }

  return (
    <div className="space-y-4">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-xl font-bold text-gray-900">Riwayat Analisis</h1>
          <p className="text-sm text-gray-500">{analyses.length} analisis</p>
        </div>
        <Link to="/new-analysis" className="flex items-center gap-2 px-4 py-2 bg-blue-600 text-white rounded-lg hover:bg-blue-700 text-sm font-medium">
          <Upload className="h-4 w-4" />
          Baru
        </Link>
      </div>

      {/* Stats */}
      <div className="grid grid-cols-3 gap-3">
        <div className="bg-white rounded-lg border border-gray-200 p-3 text-center">
          <p className="text-xl font-bold text-gray-900">{analyses.length}</p>
          <p className="text-xs text-gray-500">Total</p>
        </div>
        <div className="bg-white rounded-lg border border-gray-200 p-3 text-center">
          <p className="text-xl font-bold text-green-600">{analyses.filter(a => a.status === 'completed').length}</p>
          <p className="text-xs text-gray-500">Selesai</p>
        </div>
        <div className="bg-white rounded-lg border border-gray-200 p-3 text-center">
          <p className="text-xl font-bold text-blue-600">{analyses.filter(a => a.status !== 'completed').length}</p>
          <p className="text-xs text-gray-500">Berlangsung</p>
        </div>
      </div>

      {/* List */}
      {analyses.length > 0 ? (
        <div className="space-y-2">
          {analyses.map((analysis) => {
            const statusConfig = getStatusConfig(analysis.status)
            const StatusIcon = statusConfig.icon

            return (
              <div key={analysis.id} className="bg-white rounded-lg border border-gray-200 p-3 hover:shadow-sm transition-shadow">
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-3 flex-1 min-w-0">
                    <div className={`p-1.5 rounded ${statusConfig.color}`}>
                      <StatusIcon className="h-4 w-4" />
                    </div>
                    <div className="flex-1 min-w-0">
                      <p className="text-sm font-medium text-gray-900 truncate">{analysis.name}</p>
                      <p className="text-xs text-gray-500 truncate">{analysis.filename}</p>
                    </div>
                  </div>
                  <div className="flex items-center gap-3 ml-4">
                    <div className="text-right hidden sm:block">
                      <p className="text-xs font-medium text-gray-900">{analysis.original_count} review</p>
                      <p className="text-xs text-gray-500">{formatDate(analysis.created_at)}</p>
                    </div>
                    <Link to={`/analysis/${analysis.id}`} className="px-3 py-1 bg-blue-600 text-white rounded hover:bg-blue-700 text-xs font-medium">
                      Buka
                    </Link>
                    <button onClick={(e) => handleDelete(analysis.id, e)} className="p-1 text-red-600 hover:bg-red-50 rounded">
                      <Trash2 className="h-4 w-4" />
                    </button>
                  </div>
                </div>
              </div>
            )
          })}
        </div>
      ) : (
        <div className="bg-white rounded-lg border border-gray-200 p-8 text-center">
          <FileText className="h-10 w-10 text-gray-300 mx-auto mb-3" />
          <p className="text-sm text-gray-500 mb-4">Belum ada analisis</p>
          <Link to="/new-analysis" className="inline-flex items-center gap-2 px-4 py-2 bg-blue-600 text-white rounded-lg hover:bg-blue-700 text-sm">
            <Upload className="h-4 w-4" />
            Mulai Analisis
          </Link>
        </div>
      )}
    </div>
  )
}

export default History
