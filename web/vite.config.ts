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
          res.setHeader('Cache-Control', 'no-store, no-cache, must-revalidate')
          fs.createReadStream(filePath).pipe(res)
          return
        }
        next()
      })
    },
  }
}

function cleanDocsAssetsPlugin(): Plugin {
  const docsAssetsDir = path.resolve(import.meta.dirname, '../docs/assets')
  return {
    name: 'clean-docs-assets',
    apply: 'build',
    buildStart() {
      if (fs.existsSync(docsAssetsDir)) {
        for (const entry of fs.readdirSync(docsAssetsDir)) {
          if (entry.endsWith('.js') || entry.endsWith('.css')) {
            fs.rmSync(path.join(docsAssetsDir, entry), { force: true })
          }
        }
      }
    },
  }
}

export default defineConfig({
  base: './',
  plugins: [react(), serveDocsDataPlugin(), cleanDocsAssetsPlugin()],
  build: {
    outDir: '../docs',
    emptyOutDir: false,
    sourcemap: false,
  },
})
