import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;
const HOST = '0.0.0.0';

const ALLOWED_ROOTS = [
  path.resolve(__dirname, 'docs', 'presentation'),
  path.resolve(__dirname, 'docs', 'paper_zh'),
  path.resolve(__dirname, 'docs', 'icme2027'),
];

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.svg': 'image/svg+xml; charset=utf-8',
  '.md': 'text/markdown; charset=utf-8',
  '.tex': 'text/plain; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.pdf': 'application/pdf',
};

function isAllowed(resolvedPath) {
  return ALLOWED_ROOTS.some(
    (root) => resolvedPath === root || resolvedPath.startsWith(root + path.sep)
  );
}

function sendFile(res, filePath, forceDownloadName = null) {
  fs.readFile(filePath, (err, data) => {
    if (err) {
      res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' });
      res.end('Not found');
      return;
    }
    const ext = path.extname(filePath).toLowerCase();
    const headers = {
      'Content-Type': MIME[ext] || 'application/octet-stream',
      'Cache-Control': 'no-cache',
      'X-Content-Type-Options': 'nosniff',
    };
    if (forceDownloadName) {
      headers['Content-Disposition'] = `attachment; filename="${forceDownloadName.replace(/[^a-zA-Z0-9._-]/g, '_')}"`;
    }
    res.writeHead(200, headers);
    res.end(data);
  });
}

const server = http.createServer((req, res) => {
  const url = new URL(req.url || '/', `http://${req.headers.host || 'localhost'}`);
  let pathname = decodeURIComponent(url.pathname);

  if (pathname === '/' || pathname === '/index.html') {
    const portalPath = path.resolve(__dirname, 'docs', 'presentation', 'portal.html');
    sendFile(res, portalPath);
    return;
  }

  if (pathname === '/health') {
    res.writeHead(200, { 'Content-Type': 'application/json; charset=utf-8' });
    res.end(JSON.stringify({ status: 'ok', port: PORT }));
    return;
  }

  // Serve strictly confined files under /docs/{presentation,paper_zh,icme2027}
  const rel = pathname.replace(/^\/+/, '');
  const resolved = path.resolve(__dirname, rel);
  if (!isAllowed(resolved)) {
    res.writeHead(403, { 'Content-Type': 'text/plain; charset=utf-8' });
    res.end('Forbidden');
    return;
  }

  const download = url.searchParams.get('download') === '1' ? path.basename(resolved) : null;
  sendFile(res, resolved, download);
});

server.listen(PORT, HOST, () => {
  console.log(`CLEAVE Research Portal listening on http://${HOST}:${PORT}`);
});
