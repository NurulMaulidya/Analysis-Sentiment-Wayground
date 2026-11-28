import React from 'react'
import { Bell } from 'lucide-react'

const Header = ({ onMenuClick }) => {
  return (
    <header className="h-12 bg-white border-b border-gray-200 flex items-center justify-between px-4">
      <div className="flex items-center gap-3">
        <button onClick={onMenuClick} className="p-1.5 hover:bg-gray-100 rounded-lg lg:hidden">
          <svg className="w-5 h-5 text-gray-600" fill="none" viewBox="0 0 24 24" stroke="currentColor">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M4 6h16M4 12h16M4 18h16" />
          </svg>
        </button>
        <div>
          <h1 className="text-sm font-semibold text-gray-800">Sentiment Analysis</h1>
          <p className="text-xs text-gray-500">Wayground</p>
        </div>
      </div>

      <div className="flex items-center gap-2">
        <button className="p-1.5 hover:bg-gray-100 rounded-lg relative">
          <Bell className="w-4 h-4 text-gray-600" />
          <span className="absolute top-1 right-1 w-1.5 h-1.5 bg-red-500 rounded-full" />
        </button>
        <div className="w-7 h-7 bg-gradient-to-br from-blue-500 to-purple-600 rounded-full flex items-center justify-center ml-1">
          <span className="text-white text-xs font-medium">R</span>
        </div>
      </div>
    </header>
  )
}

export default Header
