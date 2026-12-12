import React from 'react';
import { Routes, Route, Navigate, NavLink } from 'react-router-dom';
import { useStore } from './store';
import {
  Login,
  Dashboard,
  Upload,
  GraphExplorer,
  Investigations,
  InvestigationDetail,
  Alerts,
  ModelManager,
  Settings,
  PipelineArchitecture
} from './pages';

const NAV_ITEMS = [
  ['/', 'Dashboard'],
  ['/pipeline', 'System Pipeline'],
  ['/graph', 'Graph Explorer'],
  ['/investigations', 'Investigations'],
  ['/alerts', 'Alerts Queue'],
  ['/model', 'Model Manager'],
  ['/upload', 'Data Ingestion'],
  ['/settings', 'Settings']
];

export default function App() {
  const { user } = useStore();

  if (!user) {
    return (
      <Routes>
        <Route path="*" element={<Login />} />
      </Routes>
    );
  }

  return (
    <div className="min-h-screen md:flex bg-[#080b11] text-white relative selection:bg-lime selection:text-black">
      {/* Ambient Glow Orbs */}
      <div className="fixed inset-0 pointer-events-none overflow-hidden z-0">
        <div className="absolute -top-32 -left-32 w-96 h-96 bg-[#10f576]/10 rounded-full blur-[130px] animate-pulse"></div>
        <div className="absolute top-1/3 -right-40 w-[28rem] h-[28rem] bg-[#10f576]/5 rounded-full blur-[140px]"></div>
        <div className="absolute -bottom-32 left-1/3 w-96 h-96 bg-white/[0.03] rounded-full blur-[120px]"></div>
      </div>

      {/* Sidebar Navigation */}
      <nav className="md:w-64 md:min-h-screen glass-panel rounded-none border-y-0 border-l-0 border-r border-white/10 p-4 flex md:flex-col gap-1.5 overflow-x-auto shrink-0 bg-[#080b11]/70 backdrop-blur-xl relative z-10">
        <div className="flex items-center gap-3 px-3 py-2 md:mb-6">
          <div className="w-8 h-8 rounded-xl bg-lime flex items-center justify-center text-black font-black text-base shadow-[0_0_15px_rgba(16,245,118,0.4)] border border-white/40">
            G
          </div>
          <div>
            <div className="font-extrabold text-white text-base tracking-tight leading-tight">GraphShield</div>
            <div className="text-[10px] text-lime font-mono uppercase tracking-widest font-bold">Fraud Intelligence</div>
          </div>
        </div>

        <div className="flex md:flex-col gap-1 flex-1">
          {NAV_ITEMS.map(([to, label]) => (
            <NavLink
              key={to}
              to={to}
              end={to === '/'}
              className={({ isActive }) =>
                `px-3.5 py-2.5 rounded-lg text-xs font-semibold whitespace-nowrap transition-all duration-200 flex items-center justify-between ${
                  isActive
                    ? 'bg-lime/15 text-lime border-l-2 border-lime shadow-[inset_0_0_12px_rgba(16,245,118,0.15)] font-bold'
                    : 'text-sec hover:bg-white/5 hover:text-white'
                }`
              }
            >
              <span>{label}</span>
            </NavLink>
          ))}
        </div>

        <div className="hidden md:block pt-4 border-t border-white/10 mt-auto">
          <div className="px-3 py-2 text-xs">
            <div className="text-sec text-[10px] uppercase font-bold tracking-wider">Signed in as:</div>
            <div className="font-bold text-white truncate mt-0.5">{user.email || 'Lead Analyst'}</div>
          </div>
        </div>
      </nav>

      {/* Main Content Area */}
      <main className="flex-1 p-4 md:p-8 max-w-7xl mx-auto w-full relative z-10 overflow-y-auto">
        <Routes>
          <Route path="/" element={<Dashboard />} />
          <Route path="/pipeline" element={<PipelineArchitecture />} />
          <Route path="/upload" element={<Upload />} />
          <Route path="/graph" element={<GraphExplorer />} />
          <Route path="/investigations" element={<Investigations />} />
          <Route path="/investigations/:id" element={<InvestigationDetail />} />
          <Route path="/alerts" element={<Alerts />} />
          <Route path="/model" element={<ModelManager />} />
          <Route path="/settings" element={<Settings />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </main>
    </div>
  );
}
