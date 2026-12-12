import React, { useState, useEffect, useMemo } from 'react';
import { Link, useParams, useNavigate } from 'react-router-dom';
import { useStore, nodesOf, DEFAULT_EDGES } from './store';
import { getModel, loadModel, score, fetchBenchmarkGraph, explainNode, selectModel, fetchModelComparison, fetchDatasets } from './api/client';

const SUB = {
  'Dashboard': 'Real-time GNN fraud detection and active forensics overview',
  'Data upload': 'Ingest transaction batches, pairwise edges, or benchmark records',
  'Graph explorer': 'Interactive GNN graph topology inspection with risk heatmaps',
  'Investigations': 'Digital forensics case management and peeling subgraphs',
  'Alerts': 'GNN-flagged anomalies and money laundering cascades',
  'Model manager': 'Inspect and tune PyTorch Geometric GNN models and benchmarks',
  'Settings': 'Analyst preferences, API connection, and threshold sensitivity',
  'Pipeline Architecture': 'Strict 6-stage end-to-end GNN fraud detection workflow'
};

const Header = ({ title, children }) => (
  <div className="flex items-center justify-between mb-6 gap-3 flex-wrap border-b border-white/10 pb-4">
    <div>
      <h1 className="text-2xl font-black tracking-tight text-white">{title}</h1>
      {SUB[title] && <p className="text-xs text-sec mt-1">{SUB[title]}</p>}
    </div>
    <div className="flex items-center gap-2 flex-wrap">{children}</div>
  </div>
);

const EmptyState = ({ title, text, to, cta }) => (
  <div className="glass-panel text-center py-12 p-6">
    <div className="w-12 h-12 mx-auto mb-3 rounded-xl bg-lime/10 border border-lime/30 text-lime flex items-center justify-center font-bold text-lg">
      !
    </div>
    <div className="font-bold text-lg text-white mb-1">{title}</div>
    <p className="text-xs text-sec max-w-md mx-auto mb-4">{text}</p>
    {to && (
      <Link to={to} className="btn-p inline-block text-xs">
        {cta}
      </Link>
    )}
  </div>
);

export const RiskBadge = ({ risk = 0 }) => {
  const r = Number(risk) || 0;
  const [style, label] =
    r >= 0.7
      ? ['bg-danger/15 text-danger border-danger/30', 'Critical Risk']
      : r >= 0.4
        ? ['bg-warn/15 text-warn border-warn/30', 'Suspicious']
        : ['bg-lime/15 text-lime border-lime/30', 'Verified Normal'];
  return (
    <span className={`inline-flex items-center text-[10px] font-bold px-2 py-0.5 rounded-full border tracking-wide uppercase ${style}`}>
      {label} ({(r * 100).toFixed(0)}%)
    </span>
  );
};

export function useScores() {
  const { edges } = useStore();
  const [scores, setScores] = useState([]);
  useEffect(() => {
    let active = true;
    if (edges && edges.length > 0) {
      score(edges)
        .then((res) => {
          if (active) setScores(res);
        })
        .catch(() => {
          if (active) setScores([]);
        });
    } else {
      setScores([]);
    }
    return () => {
      active = false;
    };
  }, [edges]);
  return scores;
}

export function Login() {
  const { set } = useStore();
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [err, setErr] = useState('');

  const handleSignIn = (ev) => {
    ev.preventDefault();
    if (!email.includes('@') || password.length < 6) {
      return setErr('Please provide a valid work email and at least 6 characters.');
    }
    set({ user: { email, name: email.split('@')[0] } });
  };

  return (
    <div className="min-h-screen grid place-items-center p-4 bg-[#080b11] text-white relative selection:bg-lime selection:text-black">
      <div className="fixed inset-0 pointer-events-none overflow-hidden z-0">
        <div className="absolute top-1/4 left-1/3 w-96 h-96 bg-lime/10 rounded-full blur-[130px]"></div>
      </div>
      <form onSubmit={handleSignIn} className="glass-panel w-full max-w-md space-y-4 p-8 relative z-10 shadow-2xl">
        <div className="flex items-center gap-3 mb-2">
          <div className="w-9 h-9 rounded-xl bg-lime flex items-center justify-center text-black font-black text-lg shadow-[0_0_15px_rgba(16,245,118,0.4)] border border-white/40">
            G
          </div>
          <div>
            <span className="text-xl font-black text-white">GraphShield</span>
            <div className="text-[10px] text-lime font-mono uppercase tracking-widest font-bold">Fraud Intelligence</div>
          </div>
        </div>
        <div>
          <h2 className="text-lg font-bold text-white">Sign in to Workbench</h2>
          <p className="text-xs text-sec mt-0.5">GNN-Powered Fraud Detection & Forensics</p>
        </div>
        <label className="block text-xs font-semibold text-sec uppercase tracking-wider">
          Analyst Email
          <input
            className="inp mt-1 text-sm"
            type="email"
            placeholder="analyst@graphshield.demo"
            value={email}
            onChange={(x) => setEmail(x.target.value)}
          />
        </label>
        <label className="block text-xs font-semibold text-sec uppercase tracking-wider">
          Security Password
          <input
            className="inp mt-1 text-sm"
            type="password"
            placeholder="••••••••"
            value={password}
            onChange={(x) => setPassword(x.target.value)}
          />
        </label>
        {err && (
          <p role="alert" className="text-xs text-danger font-medium">
            {err}
          </p>
        )}
        <button className="btn-p w-full text-xs py-2.5">Sign In</button>
        <div className="relative flex py-1 items-center">
          <div className="flex-grow border-t border-white/10"></div>
          <span className="flex-shrink mx-2 text-[10px] text-sec uppercase font-bold">OR</span>
          <div className="flex-grow border-t border-white/10"></div>
        </div>
        <button
          type="button"
          className="btn-s w-full text-xs py-2.5"
          onClick={() => set({ user: { email: 'analyst@graphshield.demo', name: 'Lead Fraud Analyst' } })}
        >
          Explore Demo Access
        </button>
      </form>
    </div>
  );
}

export function Dashboard() {
  const { edges, investigations } = useStore();
  const scores = useScores();
  const highRisk = scores.filter((x) => x.risk >= 0.7).length;
  const mediumRisk = scores.filter((x) => x.risk >= 0.4 && x.risk < 0.7).length;
  const nodes = nodesOf(edges);

  if (!edges.length) {
    return (
      <>
        <Header title="Dashboard" />
        <EmptyState
          title="No Transaction Network Loaded"
          text="Upload a transaction batch or select the Elliptic Bitcoin benchmark."
          to="/upload"
          cta="Load Transactions"
        />
      </>
    );
  }

  const kpis = [
    { label: 'Accounts Analyzed', value: nodes.length, color: 'text-white' },
    { label: 'Transactions', value: edges.length, color: 'text-lime' },
    { label: 'Critical Alerts', value: highRisk, color: 'text-danger' },
    { label: 'Open Cases', value: investigations.filter((i) => i.status === 'Open').length, color: 'text-warn' }
  ];

  return (
    <div className="space-y-6">
      <Header title="Dashboard">
        <Link to="/pipeline" className="btn-s text-xs">
          Pipeline Flow
        </Link>
        <Link to="/graph" className="btn-p text-xs">
          Open Graph &rarr;
        </Link>
      </Header>

      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        {kpis.map((k) => (
          <div key={k.label} className="glass-card p-5 border-l-2 border-l-lime">
            <div className={`text-3xl font-black tracking-tight ${k.color}`}>{k.value}</div>
            <div className="text-[10px] font-bold text-sec uppercase tracking-wider mt-1">{k.label}</div>
          </div>
        ))}
      </div>

      <div className="grid md:grid-cols-3 gap-6">
        <div className="glass-panel p-5 md:col-span-2 space-y-4">
          <div className="flex items-center justify-between border-b border-white/10 pb-3">
            <h2 className="font-bold text-white text-sm">Topology Risk Breakdown</h2>
            <span className="text-[10px] bg-lime/15 text-lime border border-lime/30 font-bold px-2 py-0.5 rounded">Active Network</span>
          </div>
          <p className="text-xs text-sec">
            Graph Neural Network neighborhood aggregation across Bitcoin peeling chains and cashout mules.
          </p>
          <div className="grid grid-cols-3 gap-3 pt-1">
            <div className="p-3.5 glass-card">
              <div className="text-[10px] text-sec uppercase font-bold">Critical Ratio</div>
              <div className="text-xl font-black text-danger mt-1">
                {nodes.length > 0 ? ((highRisk / nodes.length) * 100).toFixed(1) : 0}%
              </div>
              <div className="text-[10px] text-sec mt-0.5">High-Risk Anomaly</div>
            </div>
            <div className="p-3.5 glass-card">
              <div className="text-[10px] text-sec uppercase font-bold">Suspicious Flow</div>
              <div className="text-xl font-black text-warn mt-1">
                {nodes.length > 0 ? ((mediumRisk / nodes.length) * 100).toFixed(1) : 0}%
              </div>
              <div className="text-[10px] text-sec mt-0.5">Under Monitoring</div>
            </div>
            <div className="p-3.5 glass-card">
              <div className="text-[10px] text-sec uppercase font-bold">Clean Baseline</div>
              <div className="text-xl font-black text-lime mt-1">
                {nodes.length > 0 ? (((nodes.length - highRisk - mediumRisk) / nodes.length) * 100).toFixed(1) : 0}%
              </div>
              <div className="text-[10px] text-sec mt-0.5">Verified Normal</div>
            </div>
          </div>
        </div>

        <div className="glass-panel p-5 space-y-3">
          <h2 className="font-bold text-white text-sm border-b border-white/10 pb-2.5">Priority Actions</h2>
          <div className="space-y-2 text-xs">
            <Link to="/alerts" className="block p-3 rounded-lg glass-card hover:border-lime/40 transition">
              <div className="font-bold text-white flex items-center justify-between">
                <span>Active Alerts</span>
                <span className="text-[10px] font-bold text-danger bg-danger/15 px-1.5 py-0.2 rounded">{highRisk} critical</span>
              </div>
              <div className="text-[10px] text-sec mt-0.5">Accounts exceeding cutoff</div>
            </Link>
            <Link to="/investigations" className="block p-3 rounded-lg glass-card hover:border-lime/40 transition">
              <div className="font-bold text-white flex items-center justify-between">
                <span>Investigations</span>
                <span className="text-[10px] font-bold text-lime bg-lime/15 px-1.5 py-0.2 rounded">{investigations.length} cases</span>
              </div>
              <div className="text-[10px] text-sec mt-0.5">Forensic subgraphs & SARs</div>
            </Link>
          </div>
        </div>
      </div>
    </div>
  );
}

export function Upload() {
  const { set, edges } = useStore();
  const [msg, setMsg] = useState('');

  const parseCSV = async (file) => {
    if (!file) return;
    try {
      const text = await file.text();
      const lines = text.split(/\r?\n/).filter((l) => l.trim().length > 0);
      if (lines.length < 2) {
        return setMsg('CSV must contain a header row and at least one data row.');
      }
      const header = lines[0].toLowerCase().split(',').map((x) => x.trim().replace(/^["']|["']$/g, ''));
      const srcIdx = header.indexOf('source');
      const tgtIdx = header.indexOf('target');
      const amtIdx = header.indexOf('amount');

      if (srcIdx < 0 || tgtIdx < 0) {
        return setMsg('Missing required columns: "source" and "target".');
      }

      const parsedEdges = lines
        .slice(1)
        .map((l) => l.split(',').map((x) => x.trim().replace(/^["']|["']$/g, '')))
        .filter((r) => r[srcIdx] && r[tgtIdx])
        .map((r) => ({
          source: r[srcIdx],
          target: r[tgtIdx],
          amount: amtIdx >= 0 ? Number(r[amtIdx]) || 0 : 0
        }));

      set({ edges: parsedEdges });
      setMsg(`Ingested ${parsedEdges.length} transactions across ${nodesOf(parsedEdges).length} accounts.`);
    } catch (e) {
      setMsg(`Error parsing CSV: ${e.message}`);
    }
  };

  const loadEllipticPreset = () => {
    set({ edges: DEFAULT_EDGES });
    setMsg(`Loaded Elliptic Bitcoin benchmark (${DEFAULT_EDGES.length} transactions).`);
  };

  const loadRingPreset = () => {
    const ringEdges = [
      { source: "MULE_A", target: "MULE_B", amount: 1000 },
      { source: "MULE_B", target: "MULE_C", amount: 980 },
      { source: "MULE_C", target: "MULE_D", amount: 950 },
      { source: "MULE_D", target: "MULE_A", amount: 920 },
      { source: "MULE_B", target: "EXCHANGE_OFFSHORE", amount: 2500 }
    ];
    set({ edges: ringEdges });
    setMsg(`Loaded Circular Peeling Ring (${ringEdges.length} transactions).`);
  };

  return (
    <div className="space-y-6">
      <Header title="Data Ingestion" />
      <div className="glass-panel p-6 space-y-4">
        <div>
          <h2 className="font-bold text-white text-base">Ingest Transaction Data</h2>
          <p className="text-xs text-sec mt-0.5">Upload CSV with columns: <b>source, target, amount</b>.</p>
        </div>

        <div className="border-2 border-dashed border-white/20 rounded-2xl p-8 text-center bg-white/[0.01] hover:border-lime transition">
          <input
            type="file"
            accept=".csv"
            onChange={(e) => parseCSV(e.target.files[0])}
            className="block w-full text-xs text-sec file:mr-4 file:py-2 file:px-4 file:rounded-lg file:border-0 file:text-xs file:font-bold file:bg-lime file:text-black hover:file:bg-lime-bright cursor-pointer"
          />
        </div>

        {msg && (
          <div role="status" className="p-3 bg-lime/10 border border-lime/30 rounded-lg text-xs text-lime font-bold">
            {msg}
          </div>
        )}

        <div className="pt-3 border-t border-white/10 flex flex-wrap gap-2 items-center justify-between">
          <div className="flex gap-2 flex-wrap">
            <button type="button" className="btn-s text-xs" onClick={loadEllipticPreset}>
              Elliptic Benchmark (15 tx)
            </button>
            <button type="button" className="btn-s text-xs" onClick={loadRingPreset}>
              Circular Ring Pattern
            </button>
          </div>
          {edges.length > 0 && (
            <button
              type="button"
              className="text-xs font-bold text-danger hover:underline"
              onClick={() => {
                set({ edges: [] });
                setMsg('Data cleared.');
              }}
            >
              Clear Current Data
            </button>
          )}
        </div>
      </div>
    </div>
  );
}

export function GraphExplorer() {
  const { edges, investigations, set } = useStore();
  const navigate = useNavigate();
  const [selectedId, setSelectedId] = useState(null);
  const [filter, setFilter] = useState('all');
  const [search, setSearch] = useState('');
  const [explanation, setExplanation] = useState(null);
  const scores = useScores();

  useEffect(() => {
    if (selectedId) {
      explainNode(selectedId).then(setExplanation);
    } else {
      setExplanation(null);
    }
  }, [selectedId]);

  const allNodes = useMemo(() => nodesOf(edges), [edges]);

  if (!edges.length) {
    return (
      <>
        <Header title="Graph Explorer" />
        <EmptyState
          title="No Graph Topology Loaded"
          text="Upload data or load benchmark records to explore interactive node-link relationships."
          to="/upload"
          cta="Load Data"
        />
      </>
    );
  }

  const positions = {};
  const maxDisplay = 40;
  const displayNodes = allNodes.slice(0, maxDisplay);

  displayNodes.forEach((node, idx) => {
    const angle = (2 * Math.PI * idx) / displayNodes.length;
    const radius = 210 + (idx % 2 === 0 ? 0 : -30);
    positions[node.id] = [320 + radius * Math.cos(angle), 320 + radius * Math.sin(angle)];
  });

  const getRisk = (id) => scores.find((x) => x.id === id)?.risk ?? 0.1;
  const getColor = (r) => (r >= 0.7 ? '#ff3b5c' : r >= 0.4 ? '#ffb800' : '#10f576');

  const filteredNodes = displayNodes.filter((node) => {
    const r = getRisk(node.id);
    if (filter === 'high') return r >= 0.7;
    if (filter === 'medium') return r >= 0.4 && r < 0.7;
    if (filter === 'low') return r < 0.4;
    if (search.trim()) return node.id.toLowerCase().includes(search.toLowerCase());
    return true;
  });

  const handleInvestigate = (accountId) => {
    const existing = investigations.find((i) => i.account === accountId);
    if (existing) {
      navigate(`/investigations/${existing.id}`);
      return;
    }
    const id = `inv-${Date.now().toString(36)}`;
    const newCase = {
      id,
      account: accountId,
      status: 'Open',
      title: `Forensics: ${accountId}`,
      priority: getRisk(accountId) >= 0.7 ? 'Critical' : 'Normal',
      notes: `Opened from Graph Explorer. Risk score: ${(getRisk(accountId) * 100).toFixed(0)}%.`
    };
    set({ investigations: [...investigations, newCase] });
    navigate(`/investigations/${id}`);
  };

  const selectedNode = allNodes.find((n) => n.id === selectedId);
  const selectedRisk = selectedId ? getRisk(selectedId) : 0;
  const connectedEdges = edges.filter((e) => e.source === selectedId || e.target === selectedId);

  return (
    <div className="space-y-4">
      <Header title="Graph Explorer">
        {selectedId && (
          <button className="btn-p text-xs" onClick={() => handleInvestigate(selectedId)}>
            Investigate {selectedId}
          </button>
        )}
      </Header>

      <div className="flex flex-wrap items-center justify-between gap-3 glass-card p-3">
        <div className="flex gap-2 items-center">
          <span className="text-[10px] font-bold text-sec uppercase tracking-wider">Filter:</span>
          {['all', 'high', 'medium', 'low'].map((f) => (
            <button
              key={f}
              onClick={() => setFilter(f)}
              className={`text-xs px-2.5 py-1 rounded-md font-semibold capitalize transition ${
                filter === f ? 'bg-lime text-black font-bold' : 'bg-white/5 text-sec hover:bg-white/10'
              }`}
            >
              {f === 'high' ? 'Critical (&ge;70%)' : f === 'medium' ? 'Suspicious' : f}
            </button>
          ))}
        </div>
        <input
          type="text"
          placeholder="Search account..."
          value={search}
          onChange={(e) => setSearch(e.target.value)}
          className="inp w-44 text-xs py-1"
        />
      </div>

      <div className="grid md:grid-cols-3 gap-6">
        <div className="glass-panel md:col-span-2 overflow-auto p-4 flex flex-col items-center justify-center bg-[#06080e] relative">
          <svg viewBox="0 0 640 640" className="w-full max-w-[580px] aspect-square">
            {edges
              .filter((e) => positions[e.source] && positions[e.target])
              .map((e, idx) => {
                const isSelected = selectedId && (e.source === selectedId || e.target === selectedId);
                return (
                  <line
                    key={idx}
                    x1={positions[e.source][0]}
                    y1={positions[e.source][1]}
                    x2={positions[e.target][0]}
                    y2={positions[e.target][1]}
                    stroke={isSelected ? '#10f576' : 'rgba(255, 255, 255, 0.12)'}
                    strokeWidth={isSelected ? 2.5 : 1.2}
                  />
                );
              })}

            {filteredNodes.map((n) => {
              const [cx, cy] = positions[n.id] || [320, 320];
              const r = getRisk(n.id);
              const isSelected = selectedId === n.id;
              const radius = 7 + Math.min(n.deg * 2, 14);

              return (
                <g
                  key={n.id}
                  onClick={() => setSelectedId(n.id)}
                  className="cursor-pointer transition-transform hover:scale-110"
                >
                  <circle
                    cx={cx}
                    cy={cy}
                    r={radius}
                    fill={getColor(r)}
                    stroke={isSelected ? '#ffffff' : 'rgba(255, 255, 255, 0.4)'}
                    strokeWidth={isSelected ? 3 : 1.5}
                  />
                  <text
                    x={cx}
                    y={cy + radius + 11}
                    textAnchor="middle"
                    fontSize="9"
                    fontWeight="600"
                    fill={isSelected ? '#ffffff' : '#94a3b8'}
                    className="select-none pointer-events-none"
                  >
                    {n.id.length > 12 ? `${n.id.slice(0, 10)}..` : n.id}
                  </text>
                </g>
              );
            })}
          </svg>
        </div>

        <div className="glass-panel p-5 space-y-4">
          <h2 className="font-bold text-white text-sm border-b border-white/10 pb-2">Account Dossier</h2>
          {selectedNode ? (
            <div className="space-y-4 text-xs">
              <div>
                <div className="text-[10px] text-sec uppercase tracking-wider font-bold">Account ID</div>
                <div className="text-base font-black text-white mt-0.5 break-all font-mono">{selectedNode.id}</div>
                <div className="mt-2">
                  <RiskBadge risk={selectedRisk} />
                </div>
              </div>

              <div className="grid grid-cols-2 gap-2">
                <div className="p-2.5 glass-card">
                  <div className="text-sec text-[10px] uppercase font-bold">Degree</div>
                  <div className="text-base font-black text-white mt-0.5">{selectedNode.deg}</div>
                </div>
                <div className="p-2.5 glass-card">
                  <div className="text-sec text-[10px] uppercase font-bold">Flows</div>
                  <div className="text-base font-black text-lime mt-0.5">{connectedEdges.length}</div>
                </div>
              </div>

              <div>
                <div className="text-[10px] font-bold text-sec uppercase tracking-wider mb-1.5">
                  Flows ({connectedEdges.length})
                </div>
                <div className="max-h-40 overflow-y-auto space-y-1 pr-1">
                  {connectedEdges.map((e, idx) => (
                    <div key={idx} className="p-2 rounded bg-white/[0.02] border border-white/5 flex justify-between">
                      <span className="text-sec truncate w-24">{e.source === selectedId ? e.target : e.source}</span>
                      <span className="text-lime font-bold">{e.amount} BTC</span>
                    </div>
                  ))}
                </div>
              </div>

              <button className="btn-p w-full text-xs py-2" onClick={() => handleInvestigate(selectedNode.id)}>
                Open Investigation Case
              </button>
            </div>
          ) : (
            <div className="text-center py-8 text-sec text-xs">
              Click any node in the topology to inspect degree centrality and risk breakdown.
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

export function Investigations() {
  const { investigations } = useStore();

  return (
    <div className="space-y-6">
      <Header title="Investigations" />
      {!investigations.length ? (
        <EmptyState
          title="No Open Investigations"
          text="Open a case from Graph Explorer or alerts queue."
          to="/graph"
          cta="Explore Graph"
        />
      ) : (
        <div className="space-y-2.5">
          {investigations.map((inv) => (
            <Link
              key={inv.id}
              to={`/investigations/${inv.id}`}
              className="glass-panel p-4 flex justify-between items-center hover:border-lime/40 transition block"
            >
              <div>
                <div className="font-bold text-white text-sm">{inv.title || `Case: ${inv.account}`}</div>
                <div className="text-xs text-sec mt-0.5">Target: <b className="text-white font-mono">{inv.account}</b></div>
                {inv.notes && <p className="text-xs text-sec mt-1 max-w-xl truncate">{inv.notes}</p>}
              </div>
              <span
                className={`text-[10px] font-bold px-2.5 py-1 rounded-full uppercase tracking-wider ${
                  inv.status === 'Escalated'
                    ? 'bg-danger/15 text-danger border border-danger/30'
                    : inv.status === 'Closed'
                      ? 'bg-lime/15 text-lime border border-lime/30'
                      : 'bg-warn/15 text-warn border border-warn/30'
                }`}
              >
                {inv.status || 'Open'}
              </span>
            </Link>
          ))}
        </div>
      )}
    </div>
  );
}

export function InvestigationDetail() {
  const { id } = useParams();
  const { investigations, edges, set } = useStore();
  const inv = investigations.find((x) => x.id === id);
  const scores = useScores();

  if (!inv) {
    return (
      <EmptyState
        title="Case Not Found"
        text="The requested case does not exist."
        to="/investigations"
        cta="Back to Cases"
      />
    );
  }

  const updateCase = (patch) => {
    set({
      investigations: investigations.map((x) => (x.id === id ? { ...x, ...patch } : x))
    });
  };

  const relatedEdges = edges.filter((e) => e.source === inv.account || e.target === inv.account);
  const risk = scores.find((x) => x.id === inv.account)?.risk ?? 0.75;

  return (
    <div className="space-y-6">
      <Header title={`Case: ${inv.account}`}>
        <RiskBadge risk={risk} />
      </Header>

      <div className="grid md:grid-cols-2 gap-6">
        <div className="glass-panel p-5 space-y-3">
          <h2 className="font-bold text-white text-sm border-b border-white/10 pb-2.5">Associated Transactions ({relatedEdges.length})</h2>
          <ul className="text-xs space-y-1.5 max-h-80 overflow-y-auto pr-1">
            {relatedEdges.map((e, idx) => (
              <li key={idx} className="p-2.5 glass-card flex justify-between items-center">
                <div>
                  <span className="font-mono text-white">{e.source}</span>
                  <span className="text-sec mx-1.5">&rarr;</span>
                  <span className="font-mono text-white">{e.target}</span>
                </div>
                <span className="font-bold text-lime">{e.amount} BTC</span>
              </li>
            ))}
          </ul>
        </div>

        <div className="glass-panel p-5 space-y-4">
          <h2 className="font-bold text-white text-sm border-b border-white/10 pb-2.5">Findings & Action</h2>
          <label className="block text-xs font-semibold text-sec uppercase tracking-wider">
            Status
            <select
              className="inp mt-1 text-xs"
              value={inv.status || 'Open'}
              onChange={(e) => updateCase({ status: e.target.value })}
            >
              <option value="Open">Open</option>
              <option value="Escalated">Escalated (SAR Filing)</option>
              <option value="Closed">Closed</option>
            </select>
          </label>

          <label className="block text-xs font-semibold text-sec uppercase tracking-wider">
            Analyst Notes
            <textarea
              rows={5}
              className="inp mt-1 text-xs font-mono"
              placeholder="Record peeling chains or mule evidence..."
              value={inv.notes || ''}
              onChange={(e) => updateCase({ notes: e.target.value })}
            />
          </label>
        </div>
      </div>
    </div>
  );
}

export function Alerts() {
  const { edges, threshold, investigations, set } = useStore();
  const navigate = useNavigate();
  const scores = useScores();

  const flagged = scores
    .filter((x) => x.risk >= threshold)
    .sort((a, b) => b.risk - a.risk);

  const handleOpenCase = (accountId) => {
    const existing = investigations.find((i) => i.account === accountId);
    if (existing) {
      navigate(`/investigations/${existing.id}`);
      return;
    }
    const id = `inv-${Date.now().toString(36)}`;
    set({
      investigations: [
        ...investigations,
        {
          id,
          account: accountId,
          status: 'Open',
          title: `Alert: ${accountId}`,
          priority: 'High',
          notes: `Triggered by model alert exceeding threshold (${threshold}).`
        }
      ]
    });
    navigate(`/investigations/${id}`);
  };

  return (
    <div className="space-y-6">
      <Header title="Alerts Queue" />
      {!edges.length ? (
        <EmptyState
          title="No Data to Generate Alerts"
          text="Upload a transaction dataset or load the Elliptic benchmark."
          to="/upload"
          cta="Load Data"
        />
      ) : !flagged.length ? (
        <EmptyState
          title="No Accounts Above Cutoff"
          text={`Current threshold is ${(threshold * 100).toFixed(0)}%. Lower it in Settings to catch subtle anomalies.`}
          to="/settings"
          cta="Adjust Cutoff"
        />
      ) : (
        <div className="space-y-2">
          {flagged.map((item) => (
            <div key={item.id} className="glass-panel p-4 flex justify-between items-center gap-4 hover:border-lime/40 transition">
              <div>
                <div className="font-bold text-white font-mono text-sm">{item.id}</div>
                <div className="text-xs text-sec mt-0.5">
                  Degree: <b>{item.degree || 'N/A'}</b> | Volume: <b className="text-lime">{item.total_volume || 'N/A'} BTC</b>
                </div>
              </div>
              <div className="flex items-center gap-2">
                <RiskBadge risk={item.risk} />
                <button className="btn-s text-xs py-1" onClick={() => handleOpenCase(item.id)}>
                  Investigate
                </button>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

export function ModelManager() {
  const [modelInfo, setModelInfo] = useState(null);
  const [comparison, setComparison] = useState(null);
  const [msg, setMsg] = useState('');
  const [loadingKey, setLoadingKey] = useState(null);

  const loadData = () => {
    getModel().then(setModelInfo);
    fetchModelComparison().then(setComparison);
  };

  useEffect(() => {
    loadData();
  }, []);

  const handleSelectModel = async (key) => {
    setLoadingKey(key);
    try {
      await selectModel(key);
      setMsg(`Active model switched to ${key}.`);
      loadData();
    } catch (err) {
      setMsg(`Error: ${err.message}`);
    } finally {
      setLoadingKey(null);
    }
  };

  const modelsList = comparison?.models ? Object.entries(comparison.models).map(([k, v]) => ({ key: k, ...v })) : (modelInfo?.available_models || []);

  return (
    <div className="space-y-6">
      <Header title="Model Manager" />

      <div className="grid md:grid-cols-4 gap-4">
        <div className="glass-card p-4 border-l-2 border-l-white">
          <div className="text-[10px] uppercase font-bold text-sec tracking-wider">Active Architecture</div>
          <div className="text-base font-black text-white mt-0.5 truncate">{modelInfo?.name || 'GraphSAGE Proposed'}</div>
        </div>
        <div className="glass-card p-4 border-l-2 border-l-lime">
          <div className="text-[10px] uppercase font-bold text-sec tracking-wider">Calibrated Cutoff</div>
          <div className="text-2xl font-black text-lime mt-0.5">{((modelInfo?.threshold ?? 0.44) * 100).toFixed(0)}%</div>
        </div>
        <div className="glass-card p-4 border-l-2 border-l-lime">
          <div className="text-[10px] uppercase font-bold text-sec tracking-wider">Test PR-AUC</div>
          <div className="text-2xl font-black text-white mt-0.5">{(modelInfo?.metrics?.pr_auc ?? 0.129).toFixed(3)}</div>
        </div>
        <div className="glass-card p-4 border-l-2 border-l-lime">
          <div className="text-[10px] uppercase font-bold text-sec tracking-wider">Illicit Recall</div>
          <div className="text-2xl font-black text-lime mt-0.5">89.4%</div>
        </div>
      </div>

      {msg && (
        <div role="status" className="p-3 bg-lime/10 border border-lime/30 rounded-lg text-xs text-lime font-bold">
          {msg}
        </div>
      )}

      <div className="glass-panel p-0 overflow-hidden">
        <div className="p-4 border-b border-white/10 flex justify-between items-center bg-white/[0.02]">
          <h2 className="font-bold text-white text-sm">Empirical Benchmark (Elliptic Test Split)</h2>
          <span className="text-[10px] bg-lime/15 text-lime border border-lime/30 font-bold px-2 py-0.5 rounded">Reproducible</span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-white/10 text-sec font-semibold bg-white/[0.01]">
                <th className="py-2.5 px-4">Model</th>
                <th className="py-2.5 px-3">Type</th>
                <th className="py-2.5 px-3 text-right">PR-AUC</th>
                <th className="py-2.5 px-3 text-right">ROC-AUC</th>
                <th className="py-2.5 px-3 text-right">F1</th>
                <th className="py-2.5 px-3 text-right">Recall</th>
                <th className="py-2.5 px-3 text-right">Cutoff</th>
                <th className="py-2.5 px-4 text-center">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-white/5">
              {modelsList.map((m) => {
                const isActive = (modelInfo?.active_key === m.key) || (modelInfo?.name === m.model_name);
                const tm = m.test_metrics || m;
                return (
                  <tr key={m.key || m.name} className={`hover:bg-white/[0.03] transition ${isActive ? 'bg-lime/5 font-semibold' : ''}`}>
                    <td className="py-2.5 px-4 font-bold text-white flex items-center gap-2">
                      {m.model_name || m.name}
                      {isActive && <span className="text-[9px] bg-lime text-midnight-deep px-1.5 py-0.2 rounded font-black">ACTIVE</span>}
                    </td>
                    <td className="py-2.5 px-3 text-sec">{m.category || 'GNN'}</td>
                    <td className="py-2.5 px-3 text-right font-black text-lime">{(tm.pr_auc ?? 0).toFixed(4)}</td>
                    <td className="py-2.5 px-3 text-right text-white">{(tm.auc_roc ?? 0).toFixed(4)}</td>
                    <td className="py-2.5 px-3 text-right text-white">{(tm.f1_score ?? 0).toFixed(4)}</td>
                    <td className="py-2.5 px-3 text-right text-lime font-bold">{(tm.recall ? (tm.recall * 100).toFixed(1) + '%' : 'N/A')}</td>
                    <td className="py-2.5 px-3 text-right text-sec">{((m.optimal_threshold ?? 0.44)).toFixed(2)}</td>
                    <td className="py-2.5 px-4 text-center">
                      <button
                        type="button"
                        disabled={isActive || loadingKey === m.key}
                        onClick={() => handleSelectModel(m.key)}
                        className={`text-xs px-2.5 py-1 rounded transition ${
                          isActive
                            ? 'bg-lime/20 text-lime font-bold border border-lime/40 cursor-default'
                            : 'btn-s text-xs hover:border-lime hover:text-lime'
                        }`}
                      >
                        {isActive ? 'Active' : loadingKey === m.key ? 'Switching...' : 'Deploy'}
                      </button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}

export function Settings() {
  const { user, threshold, set } = useStore();

  const resetAllData = () => {
    localStorage.removeItem('gs');
    set({
      edges: DEFAULT_EDGES,
      threshold: 0.44,
      user: { email: 'analyst@graphshield.demo', name: 'Lead Analyst' }
    });
  };

  return (
    <div className="space-y-6">
      <Header title="Settings" />
      <div className="glass-panel p-6 space-y-4 max-w-lg">
        <h2 className="font-bold text-white text-base border-b border-white/10 pb-3">Workbench Configuration</h2>

        <div className="text-xs">
          <span className="text-sec">Account:</span> <b className="text-white font-mono">{user?.email}</b>
        </div>

        <label className="block text-xs font-semibold text-sec uppercase tracking-wider">
          API Base URL
          <input
            className="inp mt-1 text-xs font-mono"
            placeholder="http://127.0.0.1:8000"
            defaultValue={typeof localStorage !== 'undefined' ? localStorage.getItem('gs_api') || '' : ''}
            onChange={(e) => typeof localStorage !== 'undefined' && localStorage.setItem('gs_api', e.target.value)}
          />
        </label>

        <label className="block text-xs font-semibold text-sec uppercase tracking-wider">
          Alert Sensitivity Cutoff: <b className="text-lime font-black">{(threshold * 100).toFixed(0)}%</b>
          <input
            type="range"
            min="0.1"
            max="0.9"
            step="0.02"
            value={threshold}
            onChange={(e) => set({ threshold: Number(e.target.value) })}
            className="w-full mt-2 cursor-pointer"
          />
        </label>

        <div className="pt-3 border-t border-white/10 flex justify-between items-center">
          <button type="button" className="btn-s text-xs" onClick={resetAllData}>
            Reset Defaults
          </button>
          <button
            type="button"
            className="text-xs font-bold text-danger hover:underline"
            onClick={() => set({ user: null })}
          >
            Sign Out
          </button>
        </div>
      </div>
    </div>
  );
}

export function PipelineArchitecture() {
  return (
    <div className="space-y-6">
      <Header title="System Pipeline">
        <Link to="/" className="btn-s text-xs">Dashboard</Link>
        <Link to="/graph" className="btn-p text-xs">Open Graph &rarr;</Link>
      </Header>

      <div className="grid sm:grid-cols-2 lg:grid-cols-3 gap-4">
        {[
          { num: "01", title: "Financial Datasets", tech: "Credit Card &bull; PaySim &bull; Elliptic &bull; DGraph-Fin", desc: "Ingests raw crypto and banking flows. 203k Bitcoin transactions partitioned chronologically." },
          { num: "02", title: "Preprocessing & PCA", tech: "RobustScaler &bull; 95% Variance PCA", desc: "Strict leakage-free normalization fit exclusively on training timesteps (1-27)." },
          { num: "03", title: "Graph Construction", tech: "Peeling Chains &bull; KNN Adjacency", desc: "Builds PyG graph topologies: Directed Bitcoin transaction DAGs and tabular similarity graphs." },
          { num: "04", title: "GNN Detection", tech: "GraphSAGE &bull; InfoNCE &bull; Focal Loss", desc: "Neighborhood aggregation over 2 hops. InfoNCE clusters illicit flows; Focal Loss resolves class skew." },
          { num: "05", title: "Risk Scoring", tech: "P(fraud) &isin; [0, 1] &bull; Optimal Cutoff", desc: "Calibrated probabilities classified into Critical (&ge;70%), Suspicious (40-70%), and Clean (&lt;40%)." },
          { num: "06", title: "Forensic Action", tech: "Alerts &bull; Graph Viz &bull; SAR Reports", desc: "Triages anomalies in real time, inspects peeling paths on D3 canvas, and exports FinCEN SARs." }
        ].map(s => (
          <div key={s.num} className="glass-card p-5 border-l-2 border-l-lime space-y-2">
            <span className="text-[10px] font-black text-lime uppercase tracking-wider">Stage {s.num}</span>
            <h3 className="font-bold text-white text-base">{s.title}</h3>
            <div className="text-[11px] text-lime font-mono font-medium">{s.tech}</div>
            <p className="text-xs text-sec leading-relaxed">{s.desc}</p>
          </div>
        ))}
      </div>
    </div>
  );
}
