import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'
import { defineConfig } from 'vite'

// The OCR API is served by the root compose.yaml file.
const apiTarget =
  process.env.VITE_API_BASE_URL ||
  process.env.API_PROXY_TARGET ||
  (process.env.NODE_ENV === 'production' ? '' : 'http://localhost:8000')

// https://vite.dev/config/
export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    allowedHosts: ['handwriting.34.57.225.191.nip.io', '.dev.34.57.225.191.nip.io'],
    proxy: {
      '/api': { target: apiTarget, changeOrigin: true },
    },
  },
  preview: {
    allowedHosts: ['.dev.34.57.225.191.nip.io'],
  },
})
