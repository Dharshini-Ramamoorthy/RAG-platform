import React from "react";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import AppLayout from "./components/AppLayout.jsx";
import { AuthProvider, useAuth } from "./lib/auth.jsx";
import { LoginPage, RegisterPage } from "./pages/AuthPages.jsx";
import DashboardPage from "./pages/DashboardPage.jsx";
import { KnowledgeBaseDetailPage, KnowledgeBasesPage } from "./pages/KnowledgeBasesPage.jsx";
import LandingPage from "./pages/LandingPage.jsx";
import {
  AdminPage,
  HistoryPage,
  IntelligencePage,
  SettingsPage,
} from "./pages/PlatformPages.jsx";
import QAPage from "./pages/QAPage.jsx";
import { WorkspaceDetailPage, WorkspacesPage } from "./pages/WorkspacesPage.jsx";

function Protected({ children }) {
  const { user, loading } = useAuth();
  if (loading) return <div className="page-container"><p className="muted">Loading...</p></div>;
  if (!user) return <Navigate to="/login" replace />;
  return children;
}

export default function App() {
  return (
    <AuthProvider>
      <BrowserRouter>
        <Routes>
          <Route path="/" element={<LandingPage />} />
          <Route path="/login" element={<LoginPage />} />
          <Route path="/register" element={<RegisterPage />} />
          <Route
            element={
              <Protected>
                <AppLayout />
              </Protected>
            }
          >
            <Route path="/dashboard" element={<DashboardPage />} />
            <Route path="/qa" element={<QAPage />} />
            <Route path="/workspaces" element={<WorkspacesPage />} />
            <Route path="/workspaces/:id" element={<WorkspaceDetailPage />} />
            <Route path="/knowledge-bases" element={<KnowledgeBasesPage />} />
            <Route path="/knowledge-bases/:id" element={<KnowledgeBaseDetailPage />} />
            <Route path="/history" element={<HistoryPage />} />
            <Route path="/intelligence" element={<IntelligencePage />} />
            <Route path="/admin" element={<AdminPage />} />
            <Route path="/settings" element={<SettingsPage />} />
          </Route>
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </BrowserRouter>
    </AuthProvider>
  );
}
