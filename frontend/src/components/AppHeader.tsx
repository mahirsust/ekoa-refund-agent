import { NavLink, useNavigate } from 'react-router'
import { clearSession, getSession } from '../auth/session'

const link =
  'rounded-md px-3 py-1.5 text-sm font-medium text-muted hover:text-ink focus-visible:outline-2 focus-visible:outline-accent aria-[current=page]:bg-paper aria-[current=page]:text-ink'

export function AppHeader() {
  const navigate = useNavigate()
  const user = getSession()?.user

  function logOut() {
    clearSession()
    navigate('/login', { replace: true })
  }

  return (
    <header className="border-b border-rule bg-panel">
      <div className="mx-auto flex max-w-6xl flex-wrap items-center gap-x-6 gap-y-2 px-6 py-3">
        <span className="font-serif text-xl font-semibold tracking-tight text-ink">EKOA</span>
        {user && (
          <p className="text-sm text-muted">
            <span className="mr-1.5 inline-block size-2 rounded-full bg-accent align-middle" aria-hidden />
            Searching as {user.display_name}
          </p>
        )}
        <nav aria-label="Main" className="ml-auto flex items-center gap-1">
          <NavLink to="/ask" className={link}>
            Ask
          </NavLink>
          {user?.role === 'admin' && (
            <>
              <NavLink to="/documents" className={link}>
                Documents
              </NavLink>
              <NavLink to="/evaluation" className={link}>
                Evaluation
              </NavLink>
            </>
          )}
          <button type="button" onClick={logOut} className={link}>
            Log out
          </button>
        </nav>
      </div>
    </header>
  )
}
