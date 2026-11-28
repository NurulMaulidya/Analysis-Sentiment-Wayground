import React, { useState, useEffect } from 'react'
import { useParams, Link } from 'react-router-dom'
import { ArrowLeft, BarChart3, Target, ClipboardCheck, Loader } from 'lucide-react'
import apiService from '../services/api'

const AnalysisResults = () => {
  const { id } = useParams()
  const [analysis, setAnalysis] = useState(null)
  const [loading, setLoading] = useState(true)
  const [activeTab, setActiveTab] = useState('predictions')
  const [data, setData] = useState(null)

  useEffect(() => { loadAnalysis() }, [id])

  useEffect(() => {
    if (activeTab === 'predictions' && !data) loadData()
  }, [activeTab])

  const loadAnalysis = async () => {
    try {
      const result = await apiService.getAnalysis(id)
      if (result.success) setAnalysis(result.analysis)
    } catch (err) { console.error(err) }
    finally { setLoading(false) }
  }

  const loadData = async () => {
    try {
      const result = await apiService.getPredictions(id, 1, 10)
      if (result.success) setData(result)
    } catch (err) { console.error(err) }
  }

  if (loading) {
    return <div className="flex items-center justify-center h-64"><Loader className="h-8 w-8 animate-spin text-blue-600" /></div>
  }

  if (!analysis) {
    return <div className="text-center py-12"><p className="text-gray-500">Analisis tidak ditemukan</p></div>
  }

  const isAvailable = ['predicted', 'completed'].includes(analysis.status)
  const tabs = [
    { id: 'predictions', name: 'Prediksi', icon: BarChart3 },
    { id: 'aspects', name: 'Aspek', icon: Target },
    { id: 'evaluation', name: 'Evaluasi', icon: ClipboardCheck, condition: analysis.has_actual_labels },
  ]

  return (
    <div className="space-y-4">
      {/* Header */}
      <div className="flex items-center gap-3">
        <Link to={`/analysis/${id}`} className="p-1.5 hover:bg-gray-100 rounded-lg">
          <ArrowLeft className="h-5 w-5 text-gray-600" />
        </Link>
        <div>
          <h1 className="text-lg font-bold text-gray-900">Hasil</h1>
          <p className="text-xs text-gray-500">{analysis.name}</p>
        </div>
      </div>

      {/* Tabs */}
      <div className="bg-white rounded-lg border border-gray-200 overflow-hidden">
        <div className="flex">
          {tabs.filter(t => !t.condition || t.condition).map((tab) => {
            const Icon = tab.icon
            const isActive = activeTab === tab.id
            return (
              <button
                key={tab.id}
                onClick={() => setActiveTab(tab.id)}
                className={`flex-1 flex items-center justify-center gap-1.5 px-4 py-3 font-medium text-sm transition-colors ${
                  isActive ? 'text-blue-600 border-b-2 border-blue-600 bg-blue-50' : 'text-gray-600 hover:bg-gray-50'
                }`}
              >
                <Icon className="h-4 w-4" />
                {tab.name}
              </button>
            )
          })}
        </div>

        {/* Content */}
        <div className="p-4">
          {activeTab === 'predictions' && (
            <div className="space-y-3">
              {data?.distribution && (
                <div className="grid grid-cols-3 gap-2">
                  <div className="bg-green-50 rounded-lg p-3 text-center">
                    <p className="text-xl font-bold text-green-600">{data.distribution.positif || 0}</p>
                    <p className="text-xs text-green-700">😊 Positif</p>
                  </div>
                  <div className="bg-blue-50 rounded-lg p-3 text-center">
                    <p className="text-xl font-bold text-blue-600">{data.distribution.netral || 0}</p>
                    <p className="text-xs text-blue-700">😐 Netral</p>
                  </div>
                  <div className="bg-red-50 rounded-lg p-3 text-center">
                    <p className="text-xl font-bold text-red-600">{data.distribution.negatif || 0}</p>
                    <p className="text-xs text-red-700">😞 Negatif</p>
                  </div>
                </div>
              )}
              {!isAvailable && <p className="text-center text-gray-500 py-4">Jalankan preprocessing & prediksi terlebih dahulu</p>}
            </div>
          )}

          {activeTab === 'aspects' && (
            <div className="text-center py-4 text-gray-500">
              {!isAvailable ? 'Jalankan prediksi terlebih dahulu' : 'Fitur aspek dalam pengembangan'}
            </div>
          )}

          {activeTab === 'evaluation' && (
            <div className="text-center py-4">
              {!analysis.has_actual_labels ? (
                <p className="text-gray-500">Dataset tidak memiliki label untuk evaluasi</p>
              ) : (
                <p className="text-gray-500">Jalankan evaluasi terlebih dahulu</p>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  )
}

export default AnalysisResults
