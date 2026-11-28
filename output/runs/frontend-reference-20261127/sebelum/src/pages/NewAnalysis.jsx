import React, { useState, useRef } from 'react'
import { useNavigate } from 'react-router-dom'
import { Upload, X, CheckCircle, AlertCircle, ArrowRight, FileCheck, Loader } from 'lucide-react'
import apiService from '../services/api'

const NewAnalysis = () => {
  const navigate = useNavigate()
  const fileInputRef = useRef(null)
  const [dragActive, setDragActive] = useState(false)
  const [file, setFile] = useState(null)
  const [uploading, setUploading] = useState(false)
  const [error, setError] = useState(null)
  const [success, setSuccess] = useState(null)

  const handleDrag = (e) => {
    e.preventDefault()
    e.stopPropagation()
    if (e.type === 'dragenter' || e.type === 'dragover') setDragActive(true)
    else if (e.type === 'dragleave') setDragActive(false)
  }

  const handleDrop = (e) => {
    e.preventDefault()
    e.stopPropagation()
    setDragActive(false)
    if (e.dataTransfer.files && e.dataTransfer.files[0]) handleFile(e.dataTransfer.files[0])
  }

  const handleChange = (e) => {
    if (e.target.files && e.target.files[0]) handleFile(e.target.files[0])
  }

  const handleFile = (selectedFile) => {
    const allowedTypes = ['.csv', '.xlsx', '.xls']
    const extension = '.' + selectedFile.name.split('.').pop().toLowerCase()

    if (!allowedTypes.includes(extension)) {
      setError('Format file tidak valid')
      return
    }
    if (selectedFile.size > 5 * 1024 * 1024) {
      setError('Ukuran file > 5MB')
      return
    }
    setFile(selectedFile)
    setError(null)
    setSuccess(null)
  }

  const removeFile = () => {
    setFile(null)
    setError(null)
    setSuccess(null)
    if (fileInputRef.current) fileInputRef.current.value = ''
  }

  const handleUpload = async () => {
    if (!file) return
    setUploading(true)
    setError(null)
    setSuccess(null)

    try {
      const result = await apiService.uploadAnalysis(file)
      if (result.success) {
        setSuccess({ message: 'Berhasil!', rowsSaved: result.rows_saved })
        setTimeout(() => navigate(`/analysis/${result.analysis.id}`), 1000)
      } else {
        setError(result.error || 'Upload gagal')
      }
    } catch (err) {
      setError(err.response?.data?.error || 'Gagal upload')
    } finally {
      setUploading(false)
    }
  }

  return (
    <div className="max-w-xl mx-auto space-y-4">
      {/* Header */}
      <div className="text-center">
        <h1 className="text-xl font-bold text-gray-900">Analisis Baru</h1>
        <p className="text-sm text-gray-500">Upload dataset untuk analisis sentimen</p>
      </div>

      {/* Steps */}
      <div className="flex items-center justify-center gap-4 text-sm">
        <div className="flex items-center gap-2">
          <div className="w-6 h-6 bg-blue-600 text-white rounded-full flex items-center justify-center font-medium">1</div>
          <span className="font-medium text-gray-900">Upload</span>
        </div>
        <div className="w-8 h-0.5 bg-gray-200" />
        <div className="flex items-center gap-2">
          <div className={`w-6 h-6 ${file ? 'bg-blue-600 text-white' : 'bg-gray-200 text-gray-500'} rounded-full flex items-center justify-center font-medium`}>2</div>
          <span className={file ? 'font-medium text-gray-900' : 'text-gray-500'}>Proses</span>
        </div>
        <div className="w-8 h-0.5 bg-gray-200" />
        <div className="flex items-center gap-2">
          <div className="w-6 h-6 bg-gray-200 text-gray-500 rounded-full flex items-center justify-center font-medium">3</div>
          <span className="text-gray-500">Hasil</span>
        </div>
      </div>

      {/* Upload Area */}
      <div
        className={`border-2 border-dashed rounded-xl p-8 text-center transition-colors ${
          dragActive ? 'border-blue-500 bg-blue-50' : file ? 'border-green-500 bg-green-50' : 'border-gray-300 hover:border-gray-400'
        }`}
        onDragEnter={handleDrag}
        onDragLeave={handleDrag}
        onDragOver={handleDrag}
        onDrop={handleDrop}
      >
        <input ref={fileInputRef} type="file" accept=".csv,.xlsx,.xls" onChange={handleChange} className="hidden" />

        {file ? (
          <div className="flex flex-col items-center">
            <div className="p-3 bg-green-100 rounded-full mb-3">
              <FileCheck className="h-8 w-8 text-green-600" />
            </div>
            <p className="text-sm font-medium text-gray-900">{file.name}</p>
            <p className="text-xs text-gray-500">{(file.size / 1024 / 1024).toFixed(2)} MB</p>
            <button onClick={removeFile} className="mt-2 flex items-center gap-1 text-red-600 hover:text-red-800 text-xs font-medium">
              <X className="h-3 w-3" /> Hapus
            </button>
          </div>
        ) : (
          <div className="flex flex-col items-center">
            <div className="p-3 bg-gray-100 rounded-full mb-3">
              <Upload className="h-8 w-8 text-gray-400" />
            </div>
            <p className="text-sm font-medium text-gray-900">Seret file ke sini atau klik</p>
            <p className="text-xs text-gray-500 mb-4">CSV, XLSX, XLS (maks. 5MB)</p>
            <button onClick={() => fileInputRef.current?.click()} className="px-4 py-2 bg-blue-600 text-white rounded-lg hover:bg-blue-700 text-sm font-medium">
              Pilih File
            </button>
          </div>
        )}
      </div>

      {/* Error/Success */}
      {error && (
        <div className="flex items-center gap-2 p-3 bg-red-50 border border-red-200 rounded-lg text-red-700 text-sm">
          <AlertCircle className="h-4 w-4 flex-shrink-0" />
          <p>{error}</p>
        </div>
      )}
      {success && (
        <div className="flex items-center gap-2 p-3 bg-green-50 border border-green-200 rounded-lg text-green-700 text-sm">
          <CheckCircle className="h-4 w-4 flex-shrink-0" />
          <p className="font-medium">{success.message}</p>
        </div>
      )}

      {/* Actions */}
      <div className="flex justify-between">
        <button onClick={() => navigate('/')} className="px-4 py-2 border border-gray-300 text-gray-700 rounded-lg hover:bg-gray-50 text-sm font-medium">
          Batal
        </button>
        <button onClick={handleUpload} disabled={!file || uploading} className="flex items-center gap-2 px-4 py-2 bg-blue-600 text-white rounded-lg hover:bg-blue-700 disabled:opacity-50 text-sm font-medium">
          {uploading ? <><Loader className="h-4 w-4 animate-spin" /> Mengupload...</> : <><ArrowRight className="h-4 w-4" /> Upload & Lanjutkan</>}
        </button>
      </div>

      {/* Format */}
      <div className="bg-gray-50 rounded-lg p-4 text-xs">
        <p className="font-medium text-gray-700 mb-2">Format:</p>
        <div className="space-y-1 text-gray-600">
          <p><code className="bg-white px-1 rounded">content</code> atau <code className="bg-white px-1 rounded">text</code> (wajib)</p>
          <p><code className="bg-white px-1 rounded">label</code> atau <code className="bg-white px-1 rounded">sentiment</code> (opsional)</p>
        </div>
      </div>
    </div>
  )
}

export default NewAnalysis
