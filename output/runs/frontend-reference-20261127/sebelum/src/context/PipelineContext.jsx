/**
 * Pipeline Context - Tahap demi tahap manual
 */

import React, { createContext, useContext, useReducer, useCallback, useState } from 'react'
import apiService from '../services/api'

export const STEP_STATUS = {
  PENDING: 'pending',
  RUNNING: 'running',
  COMPLETED: 'completed',
  ERROR: 'error'
}

export const PIPELINE_STEPS = [
  { key: 'upload', label: 'Upload Data', description: 'Upload file CSV/Excel' },
  { key: 'dedup', label: 'Remove Duplicate', description: 'Hapus data duplikat' },
  { key: 'preprocess', label: 'Preprocessing', description: '7 tahap pembersihan teks' },
  { key: 'aspects', label: 'Deteksi Aspek', description: 'Deteksi aspek pembelajaran' },
  { key: 'label', label: 'Pelabelan', description: 'InSet Lexicon scoring' },
  { key: 'split', label: 'Split Data', description: '80:20 stratified' },
  { key: 'tfidf', label: 'TF-IDF', description: 'Ekstraksi fitur' },
  { key: 'train', label: 'Training Model', description: 'SVM classifier' },
  { key: 'evaluasi', label: 'Evaluasi', description: 'Metrik & visualisasi' },
  { key: 'prediksi', label: 'Prediksi', description: 'Prediksi teks baru' },
  { key: 'analisis_aspek', label: 'Analisis Aspek', description: 'Sentimen per aspek' },
  { key: 'export', label: 'Export', description: 'Export hasil' }
]

const initialState = {
  steps: Object.fromEntries(
    PIPELINE_STEPS.map(s => [s.key, { status: STEP_STATUS.PENDING, data: null, error: null }])
  ),
  allData: [],
  deduplicatedData: [],
  preprocessedData: [],
  labeledData: [],
  currentStep: null
}

function pipelineReducer(state, action) {
  switch (action.type) {
    case 'SET_RUNNING':
      return {
        ...state,
        steps: {
          ...state.steps,
          [action.step]: { status: STEP_STATUS.RUNNING, data: null, error: null }
        },
        currentStep: action.step
      }

    case 'SET_COMPLETED':
      return {
        ...state,
        steps: {
          ...state.steps,
          [action.step]: { status: STEP_STATUS.COMPLETED, data: action.data, error: null }
        },
        currentStep: null
      }

    case 'SET_ERROR':
      return {
        ...state,
        steps: {
          ...state.steps,
          [action.step]: { status: STEP_STATUS.ERROR, data: null, error: action.error }
        },
        currentStep: action.step
      }

    case 'SET_DATA':
      return { ...state, allData: action.data }

    case 'SET_DEDUP_DATA':
      return { ...state, deduplicatedData: action.data, allData: action.data }

    case 'SET_PREPROCESSED_DATA':
      return { ...state, preprocessedData: action.data, allData: action.data }

    case 'SET_LABELED_DATA':
      return { ...state, labeledData: action.data, allData: action.data }

    case 'RESET_ALL':
      return initialState

    default:
      return state
  }
}

const PipelineContext = createContext(null)

export function PipelineProvider({ children }) {
  const [state, dispatch] = useReducer(pipelineReducer, initialState)
  const [isProcessing, setIsProcessing] = useState(false)

  const runStep = useCallback(async (stepKey, data = null) => {
    setIsProcessing(true)
    dispatch({ type: 'SET_RUNNING', step: stepKey })

    try {
      const result = await executeStep(stepKey, data, state)
      dispatch({ type: 'SET_COMPLETED', step: stepKey, data: result.data })

      if (result.dataKey) {
        dispatch({ type: result.dataKey, data: result.newData })
      }

      setIsProcessing(false)
      return { success: true, data: result.data }
    } catch (err) {
      const msg = err.response?.data?.error || err.message || 'Error tidak diketahui'
      dispatch({ type: 'SET_ERROR', step: stepKey, error: msg })
      setIsProcessing(false)
      return { success: false, error: msg }
    }
  }, [state])

  const resetAll = useCallback(() => {
    dispatch({ type: 'RESET_ALL' })
    setIsProcessing(false)
  }, [])

  const isPreviousStepCompleted = useCallback((stepKey) => {
    const idx = PIPELINE_STEPS.findIndex(s => s.key === stepKey)
    if (idx <= 0) return true
    const prevStep = PIPELINE_STEPS[idx - 1]
    return state.steps[prevStep.key]?.status === STEP_STATUS.COMPLETED
  }, [state.steps])

  const getCompletedCount = useCallback(() => {
    return Object.values(state.steps).filter(s => s.status === STEP_STATUS.COMPLETED).length
  }, [state.steps])

  const getCurrentStep = useCallback(() => {
    if (state.currentStep) {
      return PIPELINE_STEPS.find(s => s.key === state.currentStep)
    }
    return null
  }, [state.currentStep])

  const getProgress = useCallback(() => {
    const completed = getCompletedCount()
    return Math.round((completed / PIPELINE_STEPS.length) * 100)
  }, [getCompletedCount])

  return (
    <PipelineContext.Provider value={{
      state,
      isProcessing,
      runStep,
      resetAll,
      isPreviousStepCompleted,
      getCompletedCount,
      getCurrentStep,
      getProgress,
      PIPELINE_STEPS,
      STEP_STATUS
    }}>
      {children}
    </PipelineContext.Provider>
  )
}

async function executeStep(stepKey, data, state) {
  switch (stepKey) {
    case 'upload': {
      if (!data?.file) throw new Error('File diperlukan')

      const fileData = await parseFileLocally(data.file)
      if (!fileData || fileData.length === 0) {
        throw new Error('Tidak dapat membaca file atau file kosong')
      }

      return {
        data: {
          rows: fileData.length,
          columns: Object.keys(fileData[0] || {}),
          column_count: Object.keys(fileData[0] || {}).length,
          filename: data.file.name
        },
        dataKey: 'SET_DATA',
        newData: fileData
      }
    }

    case 'dedup': {
      const allData = state.allData || []
      if (allData.length === 0) throw new Error('Tidak ada data')

      const seen = new Set()
      const deduplicated = allData.filter(item => {
        const key = (item.content || item.text || '').toLowerCase().trim()
        if (!key) return true
        if (seen.has(key)) return false
        seen.add(key)
        return true
      })

      return {
        data: { original: allData.length, after: deduplicated.length, removed: allData.length - deduplicated.length },
        dataKey: 'SET_DEDUP_DATA',
        newData: deduplicated
      }
    }

    case 'preprocess': {
      const dataToProcess = state.deduplicatedData?.length > 0 ? state.deduplicatedData : state.allData
      if (!dataToProcess || dataToProcess.length === 0) throw new Error('Tidak ada data')

      const texts = dataToProcess.map(r => r.content || r.text || '')
      const resp = await apiService.preprocess(texts)
      if (!resp.results) throw new Error('Preprocessing gagal')

      const processed = resp.results.map((r, i) => ({
        ...dataToProcess[i],
        processed_text: r.processed || '',
        original_text: dataToProcess[i].content || dataToProcess[i].text || ''
      }))

      return {
        data: { count: processed.length },
        dataKey: 'SET_PREPROCESSED_DATA',
        newData: processed
      }
    }

    case 'aspects': {
      const dataToProcess = state.preprocessedData?.length > 0 ? state.preprocessedData : state.allData
      if (!dataToProcess || dataToProcess.length === 0) throw new Error('Tidak ada data')

      const texts = dataToProcess.map(r => r.original_text || r.content || r.text || '')
      const resp = await apiService.detectAspects(texts)

      const withAspects = dataToProcess.map((item, i) => ({
        ...item,
        aspects: resp.results?.[i]?.aspects || {}
      }))

      const aspectCounts = { 'Kemudahan Akses': 0, 'Gamifikasi': 0, 'Materi/Konten': 0, 'Performa Teknis': 0 }
      withAspects.forEach(item => {
        Object.keys(item.aspects || {}).forEach(aspect => {
          if (aspectCounts.hasOwnProperty(aspect)) {
            aspectCounts[aspect]++
          }
        })
      })

      return {
        data: { count: withAspects.length, aspect_counts: aspectCounts },
        dataKey: 'SET_PREPROCESSED_DATA',
        newData: withAspects
      }
    }

    case 'label': {
      const dataToProcess = state.preprocessedData?.length > 0 ? state.preprocessedData : state.allData
      if (!dataToProcess || dataToProcess.length === 0) throw new Error('Tidak ada data')

      const texts = dataToProcess.map(r => r.processed_text || r.original_text || r.content || r.text || '')
      const resp = await apiService.labelSentiment(texts)
      if (!resp.results) throw new Error('Pelabelan gagal')

      const labeled = dataToProcess.map((item, i) => ({
        ...item,
        sentiment_label: resp.results[i]?.sentiment_label || 'Netral',
        sentiment_score: resp.results[i]?.sentiment_score || 0,
        sentiment_normalized: resp.results[i]?.sentiment_normalized || 0
      }))

      return {
        data: { count: labeled.length, distribution: resp.distribution },
        dataKey: 'SET_LABELED_DATA',
        newData: labeled
      }
    }

    case 'split': {
      // Split dilakukan saat training, tidak perlu action di sini
      // Config split diambil dari API (final_config.py)
      return {
        data: { note: 'Split dilakukan saat training sesuai konfigurasi model' }
      }
    }

    case 'tfidf': {
      // Config TF-IDF diambil dari API (final_config.py)
      // max_features=3000, ngram_range=(1,2), sublinear_tf=True
      return {
        data: { note: 'TF-IDF config dari API' }
      }
    }

    case 'train': {
      const dataToTrain = state.labeledData?.length > 0 ? state.labeledData : state.allData
      if (!dataToTrain || dataToTrain.length < 10) throw new Error('Minimal 10 data')

      const texts = dataToTrain.map(r => r.processed_text || r.original_text || r.content || r.text || '')
      const labels = dataToTrain.map(r => r.sentiment_label || 'Netral')

      console.log('Training with', texts.length, 'samples')

      // Ambil config dari API untuk parameter training
      // Config diambil dari backend (metadata model aktual)

      console.log('Train response:', resp)

      if (!resp.success) throw new Error(resp.error || 'Training gagal')

      // Ensure metrics have the expected format
      const metrics = {
        accuracy: resp.metrics?.accuracy || 0,
        precision_macro: resp.metrics?.precision_macro || resp.metrics?.precision || 0,
        recall_macro: resp.metrics?.recall_macro || resp.metrics?.recall || 0,
        f1_macro: resp.metrics?.f1_macro || 0
      }

      return { data: metrics }
    }

    case 'evaluasi': {
      const statsResp = await apiService.getStats()
      return { data: statsResp.stats || {} }
    }

    default:
      return { data: {} }
  }
}

async function parseFileLocally(file) {
  return new Promise((resolve) => {
    const reader = new FileReader()
    reader.onload = (e) => {
      try {
        const text = e.target.result
        const lines = text.split('\n').filter(line => line.trim())
        if (lines.length < 2) { resolve([]); return }

        const headers = parseCSVLine(lines[0])
        const data = []

        for (let i = 1; i < lines.length; i++) {
          const cols = parseCSVLine(lines[i])
          if (cols.length === 0 || !cols.some(c => c.trim())) continue

          const row = {}
          headers.forEach((header, idx) => {
            row[header] = cols[idx] || ''
          })

          // Use first column as content if no standard column found
          const possibleNames = ['content', 'text', 'review', 'ulasan', 'komentar', 'teks']
          const contentCol = headers.find(h => possibleNames.includes(h.toLowerCase()))
          row.content = row[contentCol] || cols[0] || ''
          row.id = i

          data.push(row)
        }
        resolve(data)
      } catch (err) {
        console.error('Parse error:', err)
        resolve([])
      }
    }
    reader.onerror = () => resolve([])
    reader.readAsText(file)
  })
}

function parseCSVLine(line) {
  const result = []
  let current = ''
  let inQuotes = false
  for (let i = 0; i < line.length; i++) {
    const char = line[i]
    if (char === '"') inQuotes = !inQuotes
    else if (char === ',' && !inQuotes) { result.push(current.trim()); current = '' }
    else current += char
  }
  result.push(current.trim())
  return result
}

export function usePipeline() {
  const ctx = useContext(PipelineContext)
  if (!ctx) throw new Error('Gunakan usePipeline dalam <PipelineProvider>')
  return ctx
}
