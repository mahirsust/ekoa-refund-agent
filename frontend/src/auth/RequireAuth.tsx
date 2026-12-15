import type { ReactNode } from 'react'
import { Navigate } from 'react-router'
import type { Role } from '../api/types'
import { getSession } from './session'

interface Props {
  roles?: Role[]
  children: ReactNode
}

/** No session → /login. Logged in without one of `roles` → /ask. The backend enforces
 * the same rules; this only keeps people off pages they cannot use. */
export function RequireAuth({ roles, children }: Props) {
  const session = getSession()
  if (!session) return <Navigate to="/login" replace />
  if (roles && !roles.includes(session.user.role)) return <Navigate to="/ask" replace />
  return children
}
