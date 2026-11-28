import React, { useState, useEffect } from 'react'
import { Link } from 'react-router-dom'
import {
  BarChart3,
  Upload,
  FileText,
  TrendingUp,
  Clock,
  ArrowRight,
  CheckCircle,
  Loader,
} from 'lucide-react'
import apiService from '../services/api'

const Dashboard = () => {
  const [stats, setStats] = useState(null)
  const [analyses, setAnalyses] = useState([])
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    loadDashboard()
  }, [])

  const loadDashboard = async () => {
    try {
      const [statsRes, analysesRes] = await Promise.all([
        apiService.getStats(),
        apiService.getAnalyses()
      ])
      if (statsRes.success) setStats(statsRes.stats)
      if (analysesRes.success) setAnalyses(analysesRes.analyses)
    } catch (error) {
      console.error('Error:', error)
    } finally {
      setLoading(false)
    }
  }

  const getStatusConfig = (status) => {
    const configs = {
      completed: { color: 'bg-green-100 text-green-700', icon: CheckCircle, label: 'Selesai' },
      predicted: { color: 'bg-blue-100 text-blue-700', icon: BarChart3, label: 'Diprediksi' },
      preprocessed: { color: 'bg-yellow-100 text-yellow-700', icon: Loader, label: 'Preprocessed' },
      deduplicated: { color: 'bg-orange-100 text-orange-700', icon: Loader, label: 'Dedup' },
      uploaded: { color: 'bg-gray-100 text-gray-700', icon: Clock, label: 'Baru' }
    }
    return configs[status] || configs.uploaded
  }

  const formatDate = (dateStr) => {
    if (!dateStr) return '-'
    const date = new Date(dateStr)
    return date.toLocaleDateString('id-ID', { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' })
  }

  const inProgressAnalysis = analyses.find(a => a.status !== 'completed' && a.status !== 'uploaded')

  if (loading) {
    return (
      <div className="flex items-center justify-center h-64">
        <Loader className="h-8 w-8 animate-spin text-blue-600" />
      </div>
    )
  }

  return (
    <div className="space-y-4">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-xl font-bold text-gray-900">Dashboard</h1>
          <p className="text-sm text-gray-500">Sentiment Analysis Wayground</p>
        </div>
        <Link
          to="/new-analysis"
          className="flex items-center gap-2 px-4 py-2 bg-blue-600 text-white rounded-lg hover:bg-blue-700 text-sm font-medium"
        >
          <Upload className="h-4 w-4" />
          Analisis Baru
        </Link>
      </div>

      {/* Continue Banner */}
      {inProgressAnalysis && (
        <div className="bg-blue-600 rounded-xl p-4 text-white flex items-center justify-between">
          <div>
            <div className="flex items-center gap-2 mb-1">
              <div className="w-2 h-2 bg-white rounded-full animate-pulse" />
              <span className="text-xs font-medium text-blue-100">Analisis Sedang Berlangsung</span>
            </div>
            <h2 className="text-lg font-bold">{inProgressAnalysis.name}</h2>
            <p className="text-blue-100 text-sm">{inProgressAnalysis.original_count} review</p>
          </div>
          <Link
            to={`/analysis/${inProgressAnalysis.id}`}
            className="flex items-center gap-2 px-4 py-2 bg-white text-blue-600 rounded-lg hover:bg-blue-50 text-sm font-medium"
          >
            Lanjutkan
            <ArrowRight className="h-4 w-4" />
          </Link>
        </div>
      )}

      {/* Stats Row */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
        <div className="bg-white rounded-lg border border-gray-200 p-3">
          <div className="flex items-center gap-2">
            <div className="p-1.5 bg-blue-100 rounded">
              <FileText className="h-4 w-4 text-blue-600" />
            </div>
            <div>
              <p className="text-xl font-bold text-gray-900">{stats?.total_analyses || 0}</p>
              <p className="text-xs text-gray-500">Analisis</p>
            </div>
          </div>
        </div>

        <div className="bg-white rounded-lg border border-gray-200 p-3">
          <div className="flex items-center gap-2">
            <div className="p-1.5 bg-green-100 rounded">
              <TrendingUp className="h-4 w-4 text-green-600" />
            </div>
            <div>
              <p className="text-xl font-bold text-gray-900">{stats?.total_reviews || 0}</p>
              <p className="text-xs text-gray-500">Review</p>
            </div>
          </div>
        </div>

        <div className="bg-white rounded-lg border border-gray-200 p-3">
          <div className="flex items-center gap-2">
            <div className="p-1.5 bg-purple-100 rounded">
              <CheckCircle className="h-4 w-4 text-purple-600" />
            </div>
            <div>
              <p className="text-xl font-bold text-gray-900">{stats?.completed_analyses || 0}</p>
              <p className="text-xs text-gray-500">Selesai</p>
            </div>
          </div>
        </div>

        <div className="bg-white rounded-lg border border-gray-200 p-3">
          <div className="flex items-center gap-2">
            <div className="p-1.5 bg-orange-100 rounded">
              <BarChart3 className="h-4 w-4 text-orange-600" />
            </div>
            <div>
              <p className="text-xl font-bold text-gray-900">{stats?.distribution?.positif || 0}</p>
              <p className="text-xs text-gray-500">Positif</p>
            </div>
          </div>
        </div>
      </div>

      {/* Distribution & Quick Actions Row */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        {/* Distribution */}
        {stats?.distribution && (
          <div className="bg-white rounded-lg border border-gray-200 p-4">
            <h2 className="text-sm font-semibold text-gray-900 mb-3">Distribusi Sentimen</h2>
            <div className="grid grid-cols-3 gap-2">
              <div className="text-center p-2 bg-green-50 rounded">
                <p className="text-lg font-bold text-green-600">{stats.distribution.positif || 0}</p>
                <p className="text-xs text-green-700">😊 Pos</p>
              </div>
              <div className="text-center p-2 bg-blue-50 rounded">
                <p className="text-lg font-bold text-blue-600">{stats.distribution.netral || 0}</p>
                <p className="text-xs text-blue-700">😐 Net</p>
              </div>
              <div className="text-center p-2 bg-red-50 rounded">
                <p className="text-lg font-bold text-red-600">{stats.distribution.negatif || 0}</p>
                <p className="text-xs text-red-700">😞 Neg</p>
              </div>
            </div>
          </div>
        )}

        {/* Quick Actions */}
        <div className="lg:col-span-2 bg-white rounded-lg border border-gray-200 p-4">
          <h2 className="text-sm font-semibold text-gray-900 mb-3">Aksi Cepat</h2>
          <div className="grid grid-cols-3 gap-2">
            <Link to="/new-analysis" className="flex items-center gap-2 p-2 bg-blue-50 rounded-lg hover:bg-blue-100 transition-colors">
              <Upload className="h-4 w-4 text-blue-600" />
              <span className="text-sm font-medium text-blue-700">Upload</span>
            </Link>
            <Link to="/predict-new" className="flex items-center gap-2 p-2 bg-green-50 rounded-lg hover:bg-green-100 transition-colors">
              <TrendingUp className="h-4 w-4 text-green-600" />
              <span className="text-sm font-medium text-green-700">Prediksi</span>
            </Link>
            <Link to="/history" className="flex items-center gap-2 p-2 bg-purple-50 rounded-lg hover:bg-purple-100 transition-colors">
              <Clock className="h-4 w-4 text-purple-600" />
              <span className="text-sm font-medium text-purple-700">Riwayat</span>
            </Link>
          </div>
        </div>
      </div>

      {/* Recent Analyses */}
      <div className="bg-white rounded-lg border border-gray-200">
        <div className="p-3 border-b border-gray-200 flex items-center justify-between">
          <h2 className="text-sm font-semibold text-gray-900">Analisis Terbaru</h2>
          <Link to="/history" className="text-blue-600 hover:text-blue-800 text-xs font-medium">Lihat Semua</Link>
        </div>

        {analyses.length > 0 ? (
          <div className="divide-y divide-gray-100 max-h-64 overflow-y-auto">
            {analyses.slice(0, 5).map((analysis) => {
              const statusConfig = getStatusConfig(analysis.status)
              const StatusIcon = statusConfig.icon

              return (
                <Link
                  key={analysis.id}
                  to={`/analysis/${analysis.id}`}
                  className="flex items-center justify-between p-3 hover:bg-gray-50 transition-colors"
                >
                  <div className="flex items-center gap-3 flex-1 min-w-0">
                    <div className={`p-1.5 rounded ${statusConfig.color}`}>
                      <StatusIcon className="h-4 w-4" />
                    </div>
                    <div className="flex-1 min-w-0">
                      <p className="text-sm font-medium text-gray-900 truncate">{analysis.name}</p>
                      <p className="text-xs text-gray-500">{analysis.filename}</p>
                    </div>
                  </div>
                  <div className="flex items-center gap-3 ml-4">
                    <div className="text-right hidden sm:block">
                      <p className="text-xs font-medium text-gray-900">{analysis.original_count} review</p>
                      <p className="text-xs text-gray-500">{formatDate(analysis.created_at)}</p>
                    </div>
                    <ArrowRight className="h-4 w-4 text-gray-400" />
                  </div>
                </Link>
              )
            })}
          </div>
        ) : (
          <div className="p-6 text-center">
            <FileText className="h-8 w-8 text-gray-300 mx-auto mb-2" />
            <p className="text-sm text-gray-500 mb-3">Belum ada analisis</p>
            <Link to="/new-analysis" className="inline-flex items-center gap-2 px-3 py-1.5 bg-blue-600 text-white rounded-lg hover:bg-blue-700 text-sm">
              <Upload className="h-4 w-4" />
              Mulai
            </Link>
          </div>
        )}
      </div>
    </div>
  )
}

export default Dashboard
