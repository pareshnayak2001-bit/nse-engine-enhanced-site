// Installable PWA service worker for Live market+ (Enhanced copy).
// Isolated cache key so it never conflicts with the master Live market app.
const C = 'live-market-plus-v9';
const FILES = ['./', './index.html', './analytics.html', './selection.html', './backtest.html', './manifest.webmanifest?v=2', './icons/icon-192.png?v=2', './icons/apple-touch-icon.png?v=2'];
self.addEventListener('install', e => { e.waitUntil(caches.open(C).then(c => c.addAll(FILES)).catch(() => {})); self.skipWaiting(); });
self.addEventListener('activate', e => { e.waitUntil(caches.keys().then(ks => Promise.all(ks.filter(k => k !== C).map(k => caches.delete(k)))).then(() => self.clients.claim())); });
self.addEventListener('fetch', e => {
  const u = new URL(e.request.url);
  if (u.origin !== location.origin || e.request.method !== 'GET') return;
  if (u.pathname.endsWith('.json')) {
    e.respondWith(
      fetch(e.request, { cache: 'no-store' })
        .then(r => { if (r.ok) { const cp = r.clone(); caches.open(C).then(c => c.put(u.pathname, cp)); } return r; })
        .catch(() => caches.match(u.pathname))
    );
    return;
  }
  e.respondWith(
    fetch(e.request)
      .then(r => { if (r.ok) { const cp = r.clone(); caches.open(C).then(c => c.put(e.request, cp)); } return r; })
      .catch(() => caches.match(e.request).then(r => r || caches.match('./index.html')))
  );
});
