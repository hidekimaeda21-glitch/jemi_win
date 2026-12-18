import fs from 'node:fs'
import path from 'node:path'
import react from '@vitejs/plugin-react'
import { defineConfig, type Plugin } from 'vite'

function serveDocsDataPlugin(): Plugin {
  const docsDataDir = path.resolve(import.meta.dirname, '../docs/data')
  return {
    name: 'serve-docs-data',
    configureServer(server) {
      server.middlewares.use('/data', (req, res, next) => {
        const cleanUrl = (req.url || '').split('?')[0].replace(/^\/+/, '')
        const filePath = path.resolve(docsDataDir, cleanUrl)
        if (filePath.startsWith(docsDataDir) && fs.existsSync(filePath) && fs.statSync(filePath).isFile()) {
          res.setHeader('Content-Type', 'application/json; charset=utf-8')
          fs.createReadStream(filePath).pipe(res)
          return
        }
        next()
      })
    },
  }
}

export default defineConfig({
  base: './',
  plugins: [react(), serveDocsDataPlugin()],
  build: {
    outDir: '../docs',
    emptyOutDir: false,
    sourcemap: false,
  },
})
