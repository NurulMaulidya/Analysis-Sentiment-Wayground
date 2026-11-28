import React from 'react'
import { NavLink, useLocation } from 'react-router-dom'
import {
  LayoutDashboard,
  Upload,
  History,
  MessageSquare,
} from 'lucide-react'

const menuItems = [
  { path: '/', icon: LayoutDashboard, label: 'Dashboard' },
  { path: '/new-analysis', icon: Upload, label: 'Analisis Baru' },
  { path: '/predict-new', icon: MessageSquare, label: 'Prediksi' },
  { path: '/history', icon: History, label: 'Riwayat' },
]

const Sidebar = ({ isOpen, onToggle }) => {
  const location = useLocation()

  const isActive = (path) => {
    if (path === '/') return location.pathname === '/'
    return location.pathname.startsWith(path)
  }

  return (
    <aside
      className={`fixed left-0 top-0 h-screen bg-slate-800 text-white z-40 transition-all duration-200 ${
        isOpen ? 'w-56' : 'w-14'
      }`}
    >
      {/* Logo */}
      <div className="h-12 flex items-center px-3 border-b border-slate-700/50">
        <div className="flex items-center gap-2">
          <div className="w-8 h-8 bg-gradient-to-br from-blue-500 to-purple-600 rounded-lg flex items-center justify-center flex-shrink-0">
            <span className="text-white font-bold text-xs">SA</span>
          </div>
          {isOpen && (
            <span className="text-sm font-bold">Wayground</span>
          )}
        </div>
      </div>

      {/* Menu */}
      <nav className="p-2 h-[calc(100vh-3rem)] overflow-y-auto">
        <ul className="space-y-0.5">
          {menuItems.map((item) => {
            const Icon = item.icon
            const active = isActive(item.path)

            return (
              <li key={item.path}>
                <NavLink
                  to={item.path}
                  className={`flex items-center gap-2 px-2 py-2 rounded-lg transition-colors ${
                    active
                      ? 'bg-blue-600 text-white'
                      : 'text-slate-300 hover:bg-slate-700 hover:text-white'
                  }`}
                >
                  <Icon className="w-5 h-5 flex-shrink-0" />
                  {isOpen && (
                    <span className="text-sm font-medium truncate">{item.label}</span>
                  )}
                  {!isOpen && (
                    <div className="absolute left-full ml-2 px-2 py-1 bg-slate-900 text-white text-xs rounded opacity-0 group-hover:opacity-100 whitespace-nowrap z-50 pointer-events-none hidden">
                      {item.label}
                    </div>
                  )}
                </NavLink>
              </li>
            )
          })}
        </ul>
      </nav>

      {/* Toggle */}
      <button
        onClick={onToggle}
        className="absolute -right-3 top-14 w-6 h-6 bg-white border border-slate-200 rounded-full flex items-center justify-center shadow hover:bg-slate-50"
      >
        <svg className={`w-3 h-3 text-slate-600 transition-transform ${isOpen ? '' : 'rotate-180'}`} fill="none" viewBox="0 0 24 24" stroke="currentColor">
          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M15 19l-7-7 7-7" />
        </svg>
      </button>
    </aside>
  )
}

export default Sidebar
