/// <reference types="vitest/config" />
import path from 'node:path'

import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// The API (python -m cogmaps.api) listens on :8000; in development Vite serves the
// front end and forwards /api to it, so both share one origin, as in production.
export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: {
    alias: { '@': path.resolve(import.meta.dirname, './src') },
  },
  build: {
    // The graph chunk (vis-network, ~650 kB, 160 kB gzipped) is the largest, and only
    // Explore graphs loads it.
    chunkSizeWarningLimit: 700,
    rolldownOptions: {
      output: {
        // Libraries change far less often than the app: separate chunks stay cached across deployments.
        codeSplitting: {
          groups: [
            { name: 'react', test: /node_modules[\\/](react|react-dom|react-router|scheduler)[\\/]/ },
            // Markdown rendering (Ask): only loaded with the pages that render answers.
            {
              name: 'markdown',
              test: /node_modules[\\/](react-markdown|remark-[^\\/]+|rehype-[^\\/]+|micromark[^\\/]*|mdast-[^\\/]+|hast-[^\\/]+|unist-[^\\/]+|vfile[^\\/]*|unified|property-information|space-separated-tokens|comma-separated-tokens|decode-named-character-reference|character-entities[^\\/]*|ccount|markdown-table|trim-lines|bail|trough|devlop|zwitch|html-url-attributes|style-to-[^\\/]+|inline-style-parser|estree-util-[^\\/]+|longest-streak|is-plain-obj|extend)[\\/]/,
            },
            // Graph drawing (Explore graphs): only loaded with that page.
            {
              name: 'graph',
              test: /node_modules[\\/](vis-network|vis-data|vis-util|@egjs|keycharm|component-emitter|uuid)[\\/]/,
            },
            { name: 'vendor', test: /node_modules[\\/]/ },
          ],
        },
      },
    },
  },
  server: {
    proxy: {
      '/api': { target: 'http://127.0.0.1:8000', changeOrigin: false },
    },
  },
  test: {
    environment: 'jsdom',
    globals: true,
    setupFiles: ['./src/test/setup.ts'],
    css: false,
    // The project lives on a Windows drive under WSL, where a cold run can be slow.
    testTimeout: 15_000,
  },
})
