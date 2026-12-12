import { createContext, useContext, useState, useEffect } from 'react';

const StoreContext = createContext();
export const useStore = () => useContext(StoreContext);

export const DEFAULT_EDGES = [
  { source: "NODE_MIXER_01", target: "ILLICIT_HOP_01", amount: 14.5, illicit: true },
  { source: "NODE_MIXER_01", target: "ILLICIT_HOP_02", amount: 12.8, illicit: true },
  { source: "NODE_MIXER_02", target: "ILLICIT_HOP_03", amount: 18.2, illicit: true },
  { source: "NODE_RANSOM_01", target: "NODE_MIXER_01", amount: 45.0, illicit: true },
  { source: "NODE_RANSOM_01", target: "NODE_MIXER_02", amount: 32.5, illicit: true },
  { source: "ILLICIT_HOP_01", target: "EXCHANGE_BINANCE", amount: 8.5, illicit: true },
  { source: "ILLICIT_HOP_02", target: "EXCHANGE_KRAKEN", amount: 9.1, illicit: true },
  { source: "ILLICIT_HOP_03", target: "EXCHANGE_COINBASE", amount: 11.4, illicit: true },
  { source: "RETAIL_WALLET_01", target: "EXCHANGE_BINANCE", amount: 1.2, illicit: false },
  { source: "RETAIL_WALLET_02", target: "EXCHANGE_COINBASE", amount: 0.8, illicit: false },
  { source: "RETAIL_WALLET_03", target: "RETAIL_WALLET_04", amount: 2.5, illicit: false },
  { source: "RETAIL_WALLET_04", target: "EXCHANGE_KRAKEN", amount: 2.1, illicit: false },
  { source: "RETAIL_WALLET_05", target: "EXCHANGE_BINANCE", amount: 0.5, illicit: false },
  { source: "RETAIL_WALLET_06", target: "RETAIL_WALLET_07", amount: 3.4, illicit: false },
  { source: "RETAIL_WALLET_07", target: "EXCHANGE_COINBASE", amount: 3.1, illicit: false }
];

export const DEFAULT_INVESTIGATIONS = [
  {
    id: "inv-case-01",
    account: "NODE_MIXER_01",
    status: "Escalated",
    title: "High-Volume Darknet Mixer Funnel",
    priority: "Critical",
    notes: "Cross-chain tumbler node receiving funds directly from LockBit Ransom Inflow. Total flagged BTC volume > 85.0. Law enforcement SAR escalation recommended."
  },
  {
    id: "inv-case-02",
    account: "ILLICIT_HOP_03",
    status: "Open",
    title: "Syndicate Cashout Mule via Exchange",
    priority: "High",
    notes: "Attempted rapid deposit to regulated exchange following 2-hop peeling chain from Syndicate Drain Pool."
  }
];

const loadInitialState = () => {
  try {
    const raw = localStorage.getItem('gs');
    if (raw) {
      const parsed = JSON.parse(raw);
      if (parsed && typeof parsed === 'object') {
        return parsed;
      }
    }
  } catch (e) {
    console.warn("Could not load stored state:", e);
  }
  return {};
};

export function Provider({ children }) {
  const [state, setState] = useState(() => {
    const loaded = loadInitialState();
    return {
      user: { email: 'analyst@graphshield.demo', name: 'Lead Analyst' },
      edges: DEFAULT_EDGES,
      investigations: DEFAULT_INVESTIGATIONS,
      threshold: 0.7,
      selectedNodeId: null,
      ...loaded
    };
  });

  useEffect(() => {
    try {
      localStorage.setItem('gs', JSON.stringify(state));
    } catch (e) {
      console.warn("Could not persist state:", e);
    }
  }, [state]);

  const set = (patch) => {
    setState((prev) => ({ ...prev, ...patch }));
  };

  return (
    <StoreContext.Provider value={{ ...state, set }}>
      {children}
    </StoreContext.Provider>
  );
}

export const nodesOf = (edges = []) => {
  const degreeMap = {};
  edges.forEach((e) => {
    if (e.source) degreeMap[e.source] = (degreeMap[e.source] || 0) + 1;
    if (e.target) degreeMap[e.target] = (degreeMap[e.target] || 0) + 1;
  });
  return Object.entries(degreeMap)
    .map(([id, deg]) => ({ id, deg }))
    .sort((a, b) => b.deg - a.deg);
};
