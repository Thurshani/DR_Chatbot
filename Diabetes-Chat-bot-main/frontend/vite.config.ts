import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// Dev proxy sends /api to the FastAPI backend, avoiding CORS during local development.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/api': 'http://localhost:8010',
      '/health': 'http://localhost:8010',
    },
  },
})
