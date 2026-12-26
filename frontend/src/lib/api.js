/**
 * Lightweight API client with JWT access/refresh handling and zero external dependencies.
 */

const DEFAULT_API_BASE = (import.meta?.env?.VITE_API_URL || "http://localhost:8000").replace(/\/+$/, "");

export function getApiBase() {
  return localStorage.getItem("indicqa_api_url") || DEFAULT_API_BASE;
}

export function setApiBase(url) {
  localStorage.setItem("indicqa_api_url", url.replace(/\/+$/, ""));
}

export function getTokens() {
  return {
    access: localStorage.getItem("indicqa_access_token") || "",
    refresh: localStorage.getItem("indicqa_refresh_token") || "",
  };
}

export function setTokens(access, refresh) {
  if (access) localStorage.setItem("indicqa_access_token", access);
  if (refresh) localStorage.setItem("indicqa_refresh_token", refresh);
}

export function clearTokens() {
  localStorage.removeItem("indicqa_access_token");
  localStorage.removeItem("indicqa_refresh_token");
  localStorage.removeItem("indicqa_user");
}

async function tryRefresh() {
  const { refresh } = getTokens();
  if (!refresh) return false;
  const res = await fetch(`${getApiBase()}/api/v1/auth/refresh`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ refresh_token: refresh }),
  });
  if (!res.ok) {
    clearTokens();
    return false;
  }
  const data = await res.json();
  setTokens(data.access_token, data.refresh_token);
  localStorage.setItem("indicqa_user", JSON.stringify(data.user));
  return true;
}

export async function apiFetch(path, options = {}, retry = true) {
  const { access } = getTokens();
  const headers = new Headers(options.headers || {});
  if (access && !headers.has("Authorization")) {
    headers.set("Authorization", `Bearer ${access}`);
  }
  if (!(options.body instanceof FormData) && options.body && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }

  const res = await fetch(`${getApiBase()}${path}`, {
    ...options,
    headers,
  });

  if (res.status === 401 && retry && !path.includes("/auth/login") && !path.includes("/auth/refresh")) {
    const refreshed = await tryRefresh();
    if (refreshed) {
      return apiFetch(path, options, false);
    }
  }

  const data = await res.json().catch(() => null);
  if (!res.ok) {
    const msg = data?.detail || `Request failed (HTTP ${res.status})`;
    const err = new Error(typeof msg === "string" ? msg : JSON.stringify(msg));
    err.status = res.status;
    throw err;
  }
  return data;
}
