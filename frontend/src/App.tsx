import { BrowserRouter, Navigate, Outlet, Route, Routes } from 'react-router'
import { RequireAuth } from './auth/RequireAuth'
import { AppHeader } from './components/AppHeader'
import { AskPage } from './pages/AskPage'
import { DocumentsPage } from './pages/DocumentsPage'
import { EvaluationPage } from './pages/EvaluationPage'
import { LoginPage } from './pages/LoginPage'

function SignedInLayout() {
  return (
    <RequireAuth>
      <AppHeader />
      <Outlet />
    </RequireAuth>
  )
}

export function AppRoutes() {
  return (
    <Routes>
      <Route path="/login" element={<LoginPage />} />
      <Route element={<SignedInLayout />}>
        <Route path="/ask" element={<AskPage />} />
        <Route
          path="/documents"
          element={
            <RequireAuth roles={['admin']}>
              <DocumentsPage />
            </RequireAuth>
          }
        />
        <Route
          path="/evaluation"
          element={
            <RequireAuth roles={['admin']}>
              <EvaluationPage />
            </RequireAuth>
          }
        />
      </Route>
      <Route path="*" element={<Navigate to="/ask" replace />} />
    </Routes>
  )
}

export default function App() {
  return (
    <BrowserRouter>
      <AppRoutes />
    </BrowserRouter>
  )
}
