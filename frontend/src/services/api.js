import axios from 'axios'

const API_BASE = '/api/v1'

const apiClient = axios.create({
  baseURL: API_BASE,
  headers: {
    'Content-Type': 'application/json'
  }
})

// Helper to unwrap axios response data
const unwrap = (response) => response.data

const HISTORY_KEY = 'wayground:single-predictions'
const readHistory = () => {
  try {
    const saved = JSON.parse(localStorage.getItem(HISTORY_KEY) || '[]')
    return Array.isArray(saved) ? saved : []
  } catch {
    return []
  }
}
const writeHistory = rows => localStorage.setItem(HISTORY_KEY, JSON.stringify(rows))
const storePrediction = prediction => {
  const result = { ...prediction, id: crypto.randomUUID(), created_at: new Date().toISOString() }
  try {
    writeHistory([result, ...readHistory()].slice(0, 100))
    return result
  } catch {
    return { ...result, history_unavailable: true }
  }
}

// API service functions for the redesigned website
export const apiService = {
  // ==========================================
  // HEALTH & STATS
  // ==========================================

  healthCheck: () => apiClient.get('/health').then(unwrap),
  getStats: () => apiClient.get('/stats').then(unwrap).then(result => ({
    ...result, stats: { ...result.stats, single_predictions: readHistory().length },
  })),
  getStages: () => apiClient.get('/stages').then(unwrap),

  // ==========================================
  // ANALYSIS MANAGEMENT
  // ==========================================

  // Get all analyses
  getAnalyses: () => apiClient.get('/analysis').then(unwrap),

  // Get single analysis
  getAnalysis: (id) => apiClient.get(`/analysis/${id}`).then(unwrap),

  // Delete analysis
  deleteAnalysis: (id) => apiClient.delete(`/analysis/${id}`).then(unwrap),

  // Upload new analysis
  inspectUpload: (file) => {
    const form = new FormData(); form.append('file', file)
    return apiClient.post('/analysis/inspect', form, { headers: { 'Content-Type': 'multipart/form-data' } }).then(unwrap)
  },
  uploadAnalysis: (file, name = null, contentColumn = '', labelColumn = '') => {
    const formData = new FormData()
    formData.append('file', file)
    if (name) formData.append('name', name)
    if (contentColumn) formData.append('content_column', contentColumn)
    if (labelColumn) formData.append('label_column', labelColumn)
    return apiClient.post('/analysis/upload', formData, {
      headers: { 'Content-Type': 'multipart/form-data' }
    }).then(unwrap)
  },

  // ==========================================
  // PIPELINE OPERATIONS
  // ==========================================

  // Deduplicate
  deduplicate: (analysisId) =>
    apiClient.post(`/analysis/${analysisId}/deduplicate`).then(unwrap),

  // Preprocess
  preprocess: (analysisId) =>
    apiClient.post(`/analysis/${analysisId}/preprocess`).then(unwrap),

  // Detect aspects
  detectAspects: (analysisId) =>
    apiClient.post(`/analysis/${analysisId}/aspects`).then(unwrap),

  // Predict
  predict: analysisId =>
    apiClient.post(`/analysis/${analysisId}/predict`).then(unwrap),

  // Evaluate
  evaluate: (analysisId) =>
    apiClient.post(`/analysis/${analysisId}/evaluate`).then(unwrap),

  // ==========================================
  // DATA RETRIEVAL
  // ==========================================

  // Original dataset
  getOriginalData: (analysisId, page = 1, limit = 50, search = '', status = '') => {
    const params = { page, limit }
    if (search) params.search = search
    if (status) params.status = status
    return apiClient.get(`/analysis/${analysisId}/original`, { params }).then(unwrap)
  },

  // Deduplicated dataset
  getDeduplicatedData: (analysisId, page = 1, limit = 50, showDuplicates = false) => {
    const params = { page, limit, show_duplicates: showDuplicates }
    return apiClient.get(`/analysis/${analysisId}/deduplicated`, { params }).then(unwrap)
  },

  // Preprocessing stage data
  getPreprocessingStage: (analysisId, stage, page = 1, limit = 50, search = '') => {
    const params = { page, limit }
    if (search) params.search = search
    return apiClient.get(`/analysis/${analysisId}/preprocessing/${stage}`, { params }).then(unwrap)
  },

  // Compare preprocessing for single review
  getReviewComparison: (analysisId, reviewId) =>
    apiClient.get(`/analysis/${analysisId}/compare/${reviewId}`).then(unwrap),

  // Aspects data
  getAspectsData: (analysisId, page = 1, limit = 50, aspect = null) => {
    const params = { page, limit }
    if (aspect) params.aspect = aspect
    return apiClient.get(`/analysis/${analysisId}/aspects`, { params }).then(unwrap)
  },

  // Predictions data
  getPredictions: (analysisId, page = 1, limit = 50, sentiment = null, search = '') => {
    const params = { page, limit }
    if (sentiment) params.sentiment = sentiment
    if (search) params.search = search
    return apiClient.get(`/analysis/${analysisId}/predictions`, { params }).then(unwrap)
  },

  // Evaluation data
  getEvaluation: (analysisId) =>
    apiClient.get(`/analysis/${analysisId}/evaluation`).then(unwrap),

  // ==========================================
  // SINGLE REVIEW PREDICTION
  // ==========================================

  predictSingle: text =>
    apiClient.post('/predict-single', { text }).then(unwrap).then(storePrediction),
  getTfidf: (id, page = 1) => apiClient.get(`/analysis/${id}/tfidf`, { params: { page, limit: 20 } }).then(unwrap),
  transformTfidf: id => apiClient.post(`/analysis/${id}/tfidf`).then(unwrap),
  getFeatures: (id, review) => apiClient.get(`/analysis/${id}/features/${review}`).then(unwrap),
  getAspectReviews: (id, page = 1, aspect = '', sentiment = '', search = '') => apiClient.get(`/analysis/${id}/aspect-reviews`, { params: { page, limit: 20, aspect, sentiment, search } }).then(unwrap),
  getSingleHistory: async (page = 1, search = '', order = 'newest') => {
    const limit = 20
    const normalized = search.trim().toLocaleLowerCase('id-ID')
    const rows = readHistory().filter(row => row.original.toLocaleLowerCase('id-ID').includes(normalized))
    if (order === 'oldest') rows.reverse()
    const totalPages = Math.ceil(rows.length / limit)
    const current = Math.max(1, Math.min(page, totalPages))
    return {
      data: rows.slice((current - 1) * limit, current * limit),
      pagination: { page: current, limit, total: rows.length, total_pages: totalPages },
    }
  },
  getSingle: async id => {
    const prediction = readHistory().find(row => row.id === id)
    if (!prediction) throw new Error('Prediksi ini tidak ditemukan di riwayat browser.')
    return { prediction }
  },
  deleteSingle: async id => writeHistory(readHistory().filter(row => row.id !== id)),
  getResearch: () => apiClient.get('/research').then(unwrap),
  getResearchExamples: () => apiClient.get('/research/examples').then(unwrap),
  getConfusionReviews: (actual, predicted, page, analysisId) =>
    apiClient.get(`${analysisId == null ? '/research' : `/analysis/${analysisId}`}/confusion-reviews`,
      { params: { actual, predicted, page } }).then(unwrap),
  getResearchHoldoutFeatures: id => apiClient.get(`/research/holdout/${id}/features`).then(unwrap),
  getResearchAspectReviews: params => apiClient.get('/research/aspect-reviews', { params }).then(unwrap),
  getResearchDiagnostics: () => apiClient.get('/research/diagnostics').then(unwrap),
  getResearchModelExperiments: () => apiClient.get('/research/model-experiments').then(unwrap),
  getResearchDataset: () => apiClient.get('/research/dataset').then(unwrap),
  getResearchDatasetStage: (stage, params) =>
    apiClient.get(`/research/dataset/${stage}`, { params }).then(unwrap),

  // ==========================================
  // PIPELINE STAGES INFO
  // ==========================================

  getPreprocessingStages: () => apiClient.get('/stages').then(unwrap),
}

export default apiService
