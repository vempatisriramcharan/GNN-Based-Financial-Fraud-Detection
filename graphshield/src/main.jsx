import React from 'react';
import { createRoot } from 'react-dom/client';
import { HashRouter } from 'react-router-dom';
import App from './App';
import { Provider } from './store';
import './index.css';

const container = document.getElementById('root');
if (container) {
  const root = createRoot(container);
  root.render(
    <HashRouter>
      <Provider>
        <App />
      </Provider>
    </HashRouter>
  );
}

if ('serviceWorker' in navigator && typeof import.meta !== 'undefined' && import.meta.env?.PROD) {
  navigator.serviceWorker.register('sw.js').catch(() => {});
}
