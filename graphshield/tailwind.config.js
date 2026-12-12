export default {
  content: ['./index.html', './src/**/*.{js,jsx}'],
  theme: {
    extend: {
      colors: {
        midnight: {
          DEFAULT: '#080b11',
          deep: '#040609',
          card: '#0d131f',
          surface: '#121929',
          border: 'rgba(255, 255, 255, 0.08)'
        },
        lime: {
          DEFAULT: '#10f576',
          bright: '#22ff88',
          glow: 'rgba(16, 245, 118, 0.35)',
          muted: '#0ba34f',
          soft: 'rgba(16, 245, 118, 0.1)',
          border: 'rgba(16, 245, 118, 0.25)'
        },
        ink: '#ffffff',
        sec: '#94a3b8',
        muted: '#64748b',
        line: 'rgba(255, 255, 255, 0.08)',
        danger: { DEFAULT: '#ff3b5c', soft: 'rgba(255, 59, 92, 0.12)', border: 'rgba(255, 59, 92, 0.3)' },
        warn: { DEFAULT: '#ffb800', soft: 'rgba(255, 184, 0, 0.12)', border: 'rgba(255, 184, 0, 0.3)' },
        ok: { DEFAULT: '#10f576', soft: 'rgba(16, 245, 118, 0.12)', border: 'rgba(16, 245, 118, 0.3)' },
        brand: {
          DEFAULT: '#10f576',
          dark: '#0ba34f',
          soft: 'rgba(16, 245, 118, 0.12)',
          border: 'rgba(16, 245, 118, 0.3)'
        }
      },
      fontFamily: {
        sans: ['Inter', 'system-ui', 'sans-serif'],
        mono: ['JetBrains Mono', 'monospace']
      }
    }
  }
};
