export const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || '/api';

export async function apiRequest(path, options = {}) {
  const url = `${API_BASE_URL}${path}`;
  const method = (options.method || 'GET').toUpperCase();
  let response;
  try {
    response = await fetch(url, options);
  } catch (error) {
    if (error?.name === 'AbortError') throw error;
    console.error(`[api] ${method} ${url} network failure`, error);
    throw new Error(`Could not reach the DDI API at ${url}. Check that the backend is running and the Vite /api proxy is available.`);
  }

  const raw = await response.text();
  let payload;
  try {
    payload = raw ? JSON.parse(raw) : {};
  } catch (error) {
    console.error(`[api] ${method} ${url} returned non-JSON (${response.status})`, raw.slice(0, 500), error);
    throw new Error(`DDI API returned an unreadable response (HTTP ${response.status}). Check backend logs.`);
  }
  if (!response.ok) {
    const detail = typeof payload?.detail === 'string' ? payload.detail : `HTTP ${response.status}`;
    console.error(`[api] ${method} ${url} failed (${response.status})`, payload);
    throw new Error(`DDI API request failed: ${detail}`);
  }
  return payload;
}
