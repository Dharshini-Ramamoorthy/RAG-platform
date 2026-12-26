import React, { createContext, useContext, useEffect, useState } from "react";
import { apiFetch, clearTokens, getTokens, setTokens } from "../lib/api.js";

const AuthContext = createContext(null);

export function AuthProvider({ children }) {
  const [user, setUser] = useState(() => {
    try {
      const raw = localStorage.getItem("indicqa_user");
      return raw ? JSON.parse(raw) : null;
    } catch {
      return null;
    }
  });
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    const { access } = getTokens();
    if (!access) {
      setLoading(false);
      return;
    }
    apiFetch("/api/v1/auth/me")
      .then((u) => {
        setUser(u);
        localStorage.setItem("indicqa_user", JSON.stringify(u));
      })
      .catch(() => {
        clearTokens();
        setUser(null);
      })
      .finally(() => setLoading(false));
  }, []);

  async function login(email, password) {
    const data = await apiFetch("/api/v1/auth/login", {
      method: "POST",
      body: JSON.stringify({ email, password }),
    });
    setTokens(data.access_token, data.refresh_token);
    localStorage.setItem("indicqa_user", JSON.stringify(data.user));
    setUser(data.user);
    return data.user;
  }

  async function register(payload) {
    const data = await apiFetch("/api/v1/auth/register", {
      method: "POST",
      body: JSON.stringify(payload),
    });
    setTokens(data.access_token, data.refresh_token);
    localStorage.setItem("indicqa_user", JSON.stringify(data.user));
    setUser(data.user);
    return data;
  }

  async function logout() {
    const { refresh } = getTokens();
    if (refresh) {
      await apiFetch("/api/v1/auth/logout", {
        method: "POST",
        body: JSON.stringify({ refresh_token: refresh }),
      }).catch(() => {});
    }
    clearTokens();
    setUser(null);
  }

  return (
    <AuthContext.Provider value={{ user, setUser, loading, login, register, logout }}>
      {children}
    </AuthContext.Provider>
  );
}

export function useAuth() {
  return useContext(AuthContext);
}
