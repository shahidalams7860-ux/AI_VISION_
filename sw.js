const CACHE_NAME = 'ai-vision-v4';
const STATIC_ASSETS = [
  '/',
  '/css/style.css',
  '/js/app.js',
  '/static/css/style.css',
  '/static/js/app.js',
  '/manifest.json'
];

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => cache.addAll(STATIC_ASSETS))
  );
  self.skipWaiting();
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches.keys().then((cacheNames) =>
      Promise.all(
        cacheNames
          .filter((name) => name !== CACHE_NAME)
          .map((name) => caches.delete(name))
      )
    )
  );
  self.clients.claim();
});

async function networkFirst(request, isApi) {
  try {
    const networkResponse = await fetch(request, { cache: 'no-cache' });
    if (!isApi && networkResponse && networkResponse.ok) {
      const cache = await caches.open(CACHE_NAME);
      cache.put(request, networkResponse.clone());
    }
    return networkResponse;
  } catch (error) {
    const cachedResponse = await caches.match(request);
    if (cachedResponse) {
      return cachedResponse;
    }
    if (isApi) {
      return new Response(
        JSON.stringify({ error: 'Offline: unable to reach the AI Vision API.' }),
        {
          status: 503,
          statusText: 'Service Unavailable',
          headers: { 'Content-Type': 'application/json' }
        }
      );
    }
    return new Response('Offline', { status: 503 });
  }
}

self.addEventListener('fetch', (event) => {
  const { request } = event;
  const url = new URL(request.url);

  if (request.method !== 'GET' || url.origin !== self.location.origin) {
    return;
  }

  const isApi = url.pathname.startsWith('/api/') || url.pathname === '/health';
  event.respondWith(networkFirst(request, isApi));
});
