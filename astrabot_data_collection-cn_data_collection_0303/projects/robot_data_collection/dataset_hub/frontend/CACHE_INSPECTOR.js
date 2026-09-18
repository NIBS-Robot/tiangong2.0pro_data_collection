// PARQUET CACHE INSPECTOR
// Copy-paste this entire script into the browser console to inspect caches

(async function() {
  console.log('========== PARQUET CACHE INSPECTOR ==========');

  // Helper functions
  function formatSize(bytes) {
    if (bytes === 0) return '0 B';
    const k = 1024;
    const sizes = ['B', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return `${(bytes / Math.pow(k, i)).toFixed(2)} ${sizes[i]}`;
  }

  function formatAge(ms) {
    const seconds = Math.floor(ms / 1000);
    const minutes = Math.floor(seconds / 60);
    const hours = Math.floor(minutes / 60);
    const days = Math.floor(hours / 24);

    if (days > 0) return `${days}d ${hours % 24}h`;
    if (hours > 0) return `${hours}h ${minutes % 60}m`;
    if (minutes > 0) return `${minutes}m ${seconds % 60}s`;
    return `${seconds}s`;
  }

  // Get all cache names
  const allCacheNames = await caches.keys();
  const parquetCaches = allCacheNames.filter(name => name.startsWith('parquet-files'));

  console.log(`\nFound ${parquetCaches.length} parquet cache(s):`);
  parquetCaches.forEach(name => console.log(`  - ${name}`));

  // Inspect each cache
  let totalSize = 0;
  let totalEntries = 0;

  for (const cacheName of parquetCaches) {
    console.log(`\n========== Cache: ${cacheName} ==========`);
    const cache = await caches.open(cacheName);
    const requests = await cache.keys();

    console.log(`Entries: ${requests.length}`);

    for (let i = 0; i < requests.length; i++) {
      const request = requests[i];
      const response = await cache.match(request);
      const blob = await response.blob();
      const size = blob.size;
      totalSize += size;
      totalEntries++;

      const fileName = request.url.split('/').pop() || request.url;
      console.log(`  ${i + 1}. ${fileName}`);
      console.log(`     Size: ${formatSize(size)}`);
      console.log(`     URL: ${request.url}`);
    }
  }

  // Get metadata from localStorage
  console.log('\n========== METADATA (localStorage) ==========');
  const metadataKeys = Object.keys(localStorage).filter(k => k.startsWith('parquet-meta:'));
  console.log(`Found ${metadataKeys.length} metadata entries:`);

  metadataKeys.forEach((key, i) => {
    const path = key.replace('parquet-meta:', '');
    const data = JSON.parse(localStorage.getItem(key));
    const age = Date.now() - data.timestamp;

    console.log(`\n  ${i + 1}. ${path.split('/').pop()}`);
    console.log(`     Path: ${path}`);
    console.log(`     Size: ${formatSize(data.size)}`);
    console.log(`     Age: ${formatAge(age)}`);
    console.log(`     Timestamp: ${new Date(data.timestamp).toLocaleString()}`);
    console.log(`     Hash: ${data.hash?.substring(0, 32)}...`);
  });

  // Cache version
  const cacheVersion = localStorage.getItem('parquet-cache-version');
  console.log(`\n========== CACHE VERSION ==========`);
  console.log(`Version: ${cacheVersion || 'not set'}`);

  // Summary
  console.log('\n========== SUMMARY ==========');
  console.log(`Total caches: ${parquetCaches.length}`);
  console.log(`Total entries: ${totalEntries}`);
  console.log(`Total size: ${formatSize(totalSize)}`);
  console.log(`Metadata entries: ${metadataKeys.length}`);

  // Install global helpers
  window.parquetCacheInspector = {
    async clear() {
      console.log('Clearing all parquet caches...');

      // Clear Cache API
      const cacheNames = await caches.keys();
      const parquetCaches = cacheNames.filter(name => name.startsWith('parquet-files'));

      for (const cacheName of parquetCaches) {
        await caches.delete(cacheName);
        console.log(`✓ Deleted cache: ${cacheName}`);
      }

      // Clear localStorage
      const metadataKeys = Object.keys(localStorage).filter(k => k.startsWith('parquet-meta:'));
      metadataKeys.forEach(key => localStorage.removeItem(key));
      localStorage.removeItem('parquet-cache-version');

      console.log(`✓ Cleared ${parquetCaches.length} caches and ${metadataKeys.length} metadata entries`);
      console.log('✓ Done! Refresh the page to rebuild caches.');
    },

    async deleteCache(version) {
      const cacheName = `parquet-files-v${version}`;
      const deleted = await caches.delete(cacheName);
      if (deleted) {
        console.log(`✓ Deleted ${cacheName}`);
      } else {
        console.log(`✗ Cache ${cacheName} not found`);
      }
    },

    async info() {
      // Re-run the inspection
      await arguments.callee.caller();
    }
  };

  console.log('\n========== COMMANDS ==========');
  console.log('window.parquetCacheInspector.clear()          - Clear all caches');
  console.log('window.parquetCacheInspector.deleteCache(4)   - Delete specific version');
  console.log('========================================\n');

})();
