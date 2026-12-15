import { useState } from 'react'
import { useNavigate } from 'react-router'
import { login } from '../api/client'
import type { Role } from '../api/types'
import { setSession } from '../auth/session'

const ROLES: { role: Role; label: string; sees: string }[] = [
  { role: 'employee', label: 'Employee', sees: 'Customer-facing refund policy' },
  { role: 'support_agent', label: 'Support agent', sees: 'Customer-facing refund policy' },
  { role: 'finance_manager', label: 'Finance manager', sees: 'Refund policy and finance controls' },
  { role: 'admin', label: 'Admin', sees: 'Everything, and can upload documents' },
]

export function LoginPage() {
  const navigate = useNavigate()
  const [pending, setPending] = useState<Role | null>(null)
  const [error, setError] = useState<string | null>(null)

  async function signIn(role: Role) {
    setPending(role)
    setError(null)
    try {
      const response = await login(role)
      setSession({ token: response.access_token, user: response.user })
      navigate('/ask', { replace: true })
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Login failed. Try again.')
      setPending(null)
    }
  }

  return (
    <main className="mx-auto flex min-h-screen max-w-md flex-col justify-center px-6 py-12">
      <h1 className="font-serif text-4xl font-semibold tracking-tight text-ink">EKOA</h1>
      <p className="mt-2 text-muted">
        Ask refund-policy questions and get answers tied to the exact clause.
      </p>

      <h2 className="mt-10 text-sm font-semibold text-ink">Log in as</h2>
      <ul className="mt-3 divide-y divide-rule rounded-md border border-rule bg-panel">
        {ROLES.map(({ role, label, sees }) => (
          <li key={role}>
            <button
              type="button"
              onClick={() => signIn(role)}
              disabled={pending !== null}
              aria-label={label}
              aria-describedby={`sees-${role}`}
              className="flex w-full items-baseline justify-between gap-4 px-4 py-3 text-left hover:bg-paper focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-accent disabled:opacity-50"
            >
              <span className="font-semibold text-ink">{label}</span>
              <span id={`sees-${role}`} className="text-right text-sm text-muted">
                {sees}
              </span>
            </button>
          </li>
        ))}
      </ul>

      {error && (
        <p role="alert" className="mt-4 rounded-md border border-danger/40 bg-danger/5 px-4 py-3 text-danger">
          {error}
        </p>
      )}

      <p className="mt-6 text-sm text-muted">
        This is a demo login with no password. Each role sees only the documents it is allowed to
        see, so you can compare answers by switching roles in separate tabs.
      </p>
    </main>
  )
}
