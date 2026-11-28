/**
 * Analysis Context - State Management for Sentiment Analysis Pipeline
 * Menyimpan state analisis sepanjang alur: Upload → Preprocessing → Label → Split → Training → Evaluasi
 */

import React, { createContext, useContext, useReducer, useEffect } from 'react'
import apiService from '../services/api'

// Initial state
const initialState = {
  // Raw data
  rawData: null,
  rawFileName: null,

  // Preprocessed data
  processedData: [],

  // Labeled data
  labeledData: [],
  distribution: {
    Positif: 0,
    Netral: 0,
    Negatif: 0
  },

  // Split info
  splitRatio: '80:20',
  trainData: [],
  testData: [],

  // Model info
  modelTrained: false,
  modelMetrics: null,

  // Loading states
  loading: {
    upload: false,
    preprocess: false,
    label: false,
    train: false
  },

  // Error states
  errors: {},

  // API stats (for dashboard)
  stats: null
}

// Action types
const ActionTypes = {
  SET_RAW_DATA: 'SET_RAW_DATA',
  SET_PROCESSED_DATA: 'SET_PROCESSED_DATA',
  SET_LABELED_DATA: 'SET_LABELED_DATA',
  SET_DISTRIBUTION: 'SET_DISTRIBUTION',
  SET_SPLIT: 'SET_SPLIT',
  SET_TRAIN_DATA: 'SET_TRAIN_DATA',
  SET_TEST_DATA: 'SET_TEST_DATA',
  SET_MODEL_TRAINED: 'SET_MODEL_TRAINED',
  SET_MODEL_METRICS: 'SET_MODEL_METRICS',
  SET_LOADING: 'SET_LOADING',
  SET_ERROR: 'SET_ERROR',
  SET_STATS: 'SET_STATS',
  CLEAR_DATA: 'CLEAR_DATA',
  CLEAR_ALL: 'CLEAR_ALL'
}

// Reducer
function analysisReducer(state, action) {
  switch (action.type) {
    case ActionTypes.SET_RAW_DATA:
      return { ...state, rawData: action.payload.data, rawFileName: action.payload.fileName }

    case ActionTypes.SET_PROCESSED_DATA:
      return { ...state, processedData: action.payload }

    case ActionTypes.SET_LABELED_DATA:
      return { ...state, labeledData: action.payload }

    case ActionTypes.SET_DISTRIBUTION:
      return { ...state, distribution: action.payload }

    case ActionTypes.SET_SPLIT:
      return { ...state, splitRatio: action.payload }

    case ActionTypes.SET_TRAIN_DATA:
      return { ...state, trainData: action.payload }

    case ActionTypes.SET_TEST_DATA:
      return { ...state, testData: action.payload }

    case ActionTypes.SET_MODEL_TRAINED:
      return { ...state, modelTrained: action.payload }

    case ActionTypes.SET_MODEL_METRICS:
      return { ...state, modelMetrics: action.payload }

    case ActionTypes.SET_LOADING:
      return { ...state, loading: { ...state.loading, [action.payload.key]: action.payload.value } }

    case ActionTypes.SET_ERROR:
      return { ...state, errors: { ...state.errors, [action.payload.key]: action.payload.value } }

    case ActionTypes.SET_STATS:
      return { ...state, stats: action.payload }

    case ActionTypes.CLEAR_DATA:
      return {
        ...state,
        processedData: [],
        labeledData: [],
        distribution: initialState.distribution,
        trainData: [],
        testData: [],
        modelTrained: false,
        modelMetrics: null,
        errors: {}
      }

    case ActionTypes.CLEAR_ALL:
      return initialState

    default:
      return state
  }
}

// Create context
const AnalysisContext = createContext(null)

// Provider component
export function AnalysisProvider({ children }) {
  const [state, dispatch] = useReducer(analysisReducer, initialState)

  // Load stats function (defined before useEffect so it can be called on mount)
  const loadStats = async () => {
    try {
      const response = await apiService.getStats()
      if (response.success) {
        dispatch({ type: ActionTypes.SET_STATS, payload: response.stats })
        if (response.stats.model_loaded) {
          dispatch({ type: ActionTypes.SET_MODEL_TRAINED, payload: true })
        }
      }
    } catch (err) {
      console.error('Failed to load stats:', err)
    }
  }

  // Load from localStorage on mount
  useEffect(() => {
    const saved = localStorage.getItem('analysis_state')
    if (saved) {
      try {
        const parsed = JSON.parse(saved)
        // Only restore non-sensitive data
        dispatch({ type: ActionTypes.SET_STATS, payload: parsed.stats })
        dispatch({ type: ActionTypes.SET_MODEL_TRAINED, payload: parsed.modelTrained })
        dispatch({ type: ActionTypes.SET_DISTRIBUTION, payload: parsed.distribution || initialState.distribution })
      } catch (e) {
        console.error('Failed to restore analysis state:', e)
      }
    }

    // Fetch fresh stats from API
    loadStats()
  }, [])

  // Save to localStorage on state change (debounced)
  useEffect(() => {
    const timeout = setTimeout(() => {
      const toSave = {
        stats: state.stats,
        modelTrained: state.modelTrained,
        distribution: state.distribution
      }
      localStorage.setItem('analysis_state', JSON.stringify(toSave))
    }, 1000)
    return () => clearTimeout(timeout)
  }, [state.stats, state.modelTrained, state.distribution])

  // Actions
  const actions = {
    // Load stats for dashboard
    loadStats,

    // Upload file
    uploadFile: async (file) => {
      // IMPORTANT: Clear previous data before uploading new dataset
      // This prevents mixing results from different datasets
      dispatch({ type: ActionTypes.CLEAR_DATA })
      dispatch({ type: ActionTypes.SET_LOADING, payload: { key: 'upload', value: true } })
      dispatch({ type: ActionTypes.SET_ERROR, payload: { key: 'upload', value: null } })

      try {
        const response = await apiService.uploadDataset(file)
        if (response.dataset) {
          dispatch({
            type: ActionTypes.SET_RAW_DATA,
            payload: { data: response.dataset, fileName: file.name }
          })
          return response.dataset
        }
      } catch (err) {
        dispatch({
          type: ActionTypes.SET_ERROR,
          payload: { key: 'upload', value: err.message || 'Upload failed' }
        })
        throw err
      } finally {
        dispatch({ type: ActionTypes.SET_LOADING, payload: { key: 'upload', value: false } })
      }
    },

    // Preprocess texts
    preprocessTexts: async (texts) => {
      dispatch({ type: ActionTypes.SET_LOADING, payload: { key: 'preprocess', value: true } })
      dispatch({ type: ActionTypes.SET_ERROR, payload: { key: 'preprocess', value: null } })

      try {
        const response = await apiService.preprocess(texts)
        if (response.results) {
          dispatch({ type: ActionTypes.SET_PROCESSED_DATA, payload: response.results })
          return response.results
        }
      } catch (err) {
        dispatch({
          type: ActionTypes.SET_ERROR,
          payload: { key: 'preprocess', value: err.message || 'Preprocessing failed' }
        })
        throw err
      } finally {
        dispatch({ type: ActionTypes.SET_LOADING, payload: { key: 'preprocess', value: false } })
      }
    },

    // Label sentiment
    labelSentiments: async (texts) => {
      dispatch({ type: ActionTypes.SET_LOADING, payload: { key: 'label', value: true } })
      dispatch({ type: ActionTypes.SET_ERROR, payload: { key: 'label', value: null } })

      try {
        const response = await apiService.labelSentiment(texts)
        if (response.results) {
          dispatch({ type: ActionTypes.SET_LABELED_DATA, payload: response.results })
          if (response.distribution) {
            dispatch({ type: ActionTypes.SET_DISTRIBUTION, payload: response.distribution })
          }
          return response.results
        }
      } catch (err) {
        dispatch({
          type: ActionTypes.SET_ERROR,
          payload: { key: 'label', value: err.message || 'Labeling failed' }
        })
        throw err
      } finally {
        dispatch({ type: ActionTypes.SET_LOADING, payload: { key: 'label', value: false } })
      }
    },

    // Train model

    // Set split ratio
    setSplitRatio: (ratio) => {
      dispatch({ type: ActionTypes.SET_SPLIT, payload: ratio })
    },

    // Clear current analysis data
    clearData: () => {
      dispatch({ type: ActionTypes.CLEAR_DATA })
    },

    // Clear all data
    clearAll: () => {
      dispatch({ type: ActionTypes.CLEAR_ALL })
      localStorage.removeItem('analysis_state')
    }
  }

  return (
    <AnalysisContext.Provider value={{ state, actions }}>
      {children}
    </AnalysisContext.Provider>
  )
}

// Custom hook to use the context
export function useAnalysis() {
  const context = useContext(AnalysisContext)
  if (!context) {
    throw new Error('useAnalysis must be used within AnalysisProvider')
  }
  return context
}

// Export context for advanced usage
export { AnalysisContext }
